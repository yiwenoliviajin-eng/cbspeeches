"""
Teacher-label a stratified sample of in-scope central-bank sentences.

Uses the rubric at prompts/hawk_dove_labelling.md with the Anthropic API
(teacher = claude-sonnet-4-6, temperature 0) to assign hawkish / dovish /
neutral / irrelevant labels to sentences not already covered by the TDW seed.

Stratification prevents the Fed from dominating the label budget: each
institution × year × length-bucket cell receives a proportional quota.

Install extras before use::

    pip install -e ".[label]"

Run as a module::

    python -m cbspeech.label --indicator config/indicators/hawk_dove.yaml --dry-run
    python -m cbspeech.label --indicator config/indicators/hawk_dove.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd
import yaml

log = logging.getLogger(__name__)

_VALID_LABELS = frozenset({"hawkish", "dovish", "neutral", "irrelevant"})


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------

def _length_bucket(n_chars: int) -> str:
    if n_chars < 100:
        return "short"
    if n_chars < 220:
        return "medium"
    return "long"


def draw_sample(
    sents: pd.DataFrame,
    *,
    max_sample: int,
    stratify_by: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Draw a stratified sample of up to *max_sample* sentences.

    Stratification cells are formed from the columns in *stratify_by*.
    Supported computed columns (derived automatically when requested but absent):

    - ``group``         — ``institutions.GROUP[institution_code]``; euro-area NCBs
                          pool under ``'ECB'``, standalone banks are their own group.
                          Sampling within each group cell still draws from all NCBs
                          inside it, preserving cross-NCB diversity.
    - ``year``          — calendar year from ``date``.
    - ``length_bucket`` — short / medium / long tercile by character count.

    Each cell gets a proportional quota so no single group / year / length bucket
    dominates the label budget.

    Args:
        sents: In-scope, English sentences already filtered to scope.  This
               function does not re-apply scope.
        max_sample: Hard ceiling on the returned sample size.
        stratify_by: Column names (or computed-column names above) to use.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame of at most *max_sample* rows.  Computed helper columns
        (``group``, ``year``, ``length_bucket``) are retained in the output.
    """
    if sents.empty:
        return sents.copy()

    df = sents.copy()

    # Derived columns — computed on demand when listed in stratify_by.
    if "group" in stratify_by and "group" not in df.columns:
        from cbspeech.institutions import GROUP as _GROUP
        df["group"] = df["institution_code"].map(_GROUP).fillna(df["institution_code"])

    if "year" not in df.columns:
        df["year"] = (
            pd.to_datetime(df.get("date", pd.NaT), errors="coerce")
            .dt.year.fillna(0)
            .astype(int)
        )
    if "length_bucket" not in df.columns:
        df["length_bucket"] = df["sentence_text"].str.len().apply(_length_bucket)

    available = [c for c in stratify_by if c in df.columns]
    if not available:
        return df.sample(n=min(max_sample, len(df)), random_state=seed).copy()

    df["_stratum"] = df[available].astype(str).agg("|".join, axis=1)
    n_strata = df["_stratum"].nunique()
    base_quota = max(1, max_sample // n_strata)

    parts = [
        g.sample(n=min(base_quota, len(g)), random_state=seed)
        for _, g in df.groupby("_stratum")
    ]
    sample = pd.concat(parts, ignore_index=True)

    # Top up to max_sample from the remaining pool if there is headroom.
    if len(sample) < max_sample:
        already = set(sample["sentence_id"])
        remainder = df[~df["sentence_id"].isin(already)]
        extra_n = min(max_sample - len(sample), len(remainder))
        if extra_n > 0:
            sample = pd.concat(
                [sample, remainder.sample(n=extra_n, random_state=seed + 1)],
                ignore_index=True,
            )

    return sample.drop(columns=["_stratum"], errors="ignore").head(max_sample)


# ---------------------------------------------------------------------------
# Token / cost estimation
# ---------------------------------------------------------------------------

def estimate_cost(
    n_sentences: int,
    batch_size: int,
    prompt_chars: int,
    avg_sentence_chars: int = 150,
) -> dict:
    """
    Estimate Anthropic API cost for the labelling run.

    Uses claude-sonnet-4-6 list pricing: $3.00 / 1M input, $15.00 / 1M output.
    One char ≈ 0.25 tokens (conservative for English prose).
    """
    chars_per_tok = 4
    n_batches = math.ceil(n_sentences / batch_size)
    input_toks_per_batch = (
        prompt_chars / chars_per_tok
        + (batch_size * avg_sentence_chars) / chars_per_tok
        + 50  # "Input:\n … Output:" wrapper overhead
    )
    output_toks_per_batch = batch_size * 60 / chars_per_tok  # ~60 chars per label JSON
    total_input = input_toks_per_batch * n_batches
    total_output = output_toks_per_batch * n_batches
    cost_usd = (total_input / 1_000_000 * 3.00) + (total_output / 1_000_000 * 15.00)
    return {
        "n_sentences": n_sentences,
        "n_batches": n_batches,
        "est_input_tokens": int(total_input),
        "est_output_tokens": int(total_output),
        "est_cost_usd": round(cost_usd, 2),
    }


# ---------------------------------------------------------------------------
# Robust JSON parsing
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE).strip()


def parse_label_response(raw: str, batch_size: int) -> tuple[list[dict], list[str]]:
    """
    Parse the JSON array returned by the teacher model.

    Tolerates stray prose before / after the array, partial arrays (fewer rows
    than batch_size), and individually malformed objects.  Invalid rows are
    quarantined rather than raising.

    Args:
        raw: Raw text from the model.
        batch_size: Expected number of objects (used only for logging context).

    Returns:
        ``(good_rows, quarantine_messages)`` where *good_rows* are validated
        dicts with keys ``id``, ``label``, ``confidence``, ``rationale``.
    """
    text = _strip_fences(raw)
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if not match:
        return [], [f"No JSON array found in response (len={len(raw)}): {text[:120]!r}"]

    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return [], [f"JSONDecodeError: {exc}; snippet: {text[:200]!r}"]

    good: list[dict] = []
    quarantine: list[str] = []

    for item in items:
        if not isinstance(item, dict):
            quarantine.append(f"Non-dict item: {item!r}")
            continue
        raw_label = str(item.get("label", "")).lower().strip()
        if raw_label not in _VALID_LABELS:
            quarantine.append(
                f"Invalid label {raw_label!r} for id={item.get('id')}"
            )
            continue
        try:
            good.append({
                "id": int(item["id"]),
                "label": raw_label,
                "confidence": float(item.get("confidence", 0.5)),
                "rationale": str(item.get("rationale", "")),
            })
        except (KeyError, ValueError, TypeError) as exc:
            quarantine.append(f"Malformed item {item!r}: {exc}")

    return good, quarantine


# ---------------------------------------------------------------------------
# API call with exponential backoff
# ---------------------------------------------------------------------------

def _label_batch(
    client,
    system_prompt: str,
    sentences: list[str],
    model: str,
    temperature: float,
    max_retries: int,
) -> tuple[dict[int, dict], list[str]]:
    """
    Call the Anthropic API for one numbered batch of sentences.

    Returns:
        ``({1-based-index: parsed_row}, quarantine_messages)``
    """
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    user_content = f"Input:\n{numbered}\n\nOutput:"

    for attempt in range(max_retries):
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=4096,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_content}],
            )
            raw = "".join(
                block.text for block in msg.content if block.type == "text"
            ).strip()
            good, quarantine = parse_label_response(raw, len(sentences))
            return {row["id"]: row for row in good}, quarantine
        except Exception as exc:  # noqa: BLE001
            wait = 2 ** attempt
            if attempt < max_retries - 1:
                log.warning(
                    "API error (attempt %d/%d): %s — retrying in %ds",
                    attempt + 1,
                    max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
            else:
                log.error("API failure after %d attempts: %s", max_retries, exc)
                return {}, [f"API failure after {max_retries} attempts: {exc}"]

    return {}, []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_labelling(
    cfg: dict,
    *,
    sentences_path: Path = Path("data/sentences.parquet"),
    dry_run: bool = False,
    scope: frozenset[str] | None = None,
    filter_lang: str | None = None,
) -> Path:
    """
    Draw a stratified sample and label it with the teacher model.

    Before any API calls, prints the projected token spend and sample size.
    Pass ``dry_run=True`` to stop after that estimate.

    Args:
        cfg: Parsed YAML indicator config.
        sentences_path: Path to the sentences Parquet table.
        dry_run: Print cost estimate; skip API calls.
        scope: Override V1_SCOPE.
        filter_lang: Override cfg['embed']['filter_lang'].

    Returns:
        Path to the labels output directory.
    """
    import anthropic

    from cbspeech.ingest.normalise import SPEECHES_PARQUET
    from cbspeech.institutions import V1_SCOPE

    labeller_cfg: dict = cfg["labeller"]
    model: str = labeller_cfg["model"]
    temperature: float = float(labeller_cfg.get("temperature", 0))
    batch_size: int = int(labeller_cfg.get("batch_size", 20))
    max_retries: int = int(labeller_cfg.get("max_retries", 5))
    max_sample: int = int(labeller_cfg.get("max_sample", 2000))
    stratify_by: list[str] = labeller_cfg.get(
        "stratify_by", ["institution_code", "year", "length_bucket"]
    )
    prompt_path = Path(labeller_cfg["prompt"])
    out_dir = Path(cfg["paths"]["labels"])
    lang: str = filter_lang or cfg.get("embed", {}).get("filter_lang", "en")
    eff_scope: frozenset[str] = scope if scope is not None else V1_SCOPE

    if not sentences_path.exists():
        raise FileNotFoundError(f"Sentences table not found: {sentences_path}")

    sents = pd.read_parquet(sentences_path)
    if SPEECHES_PARQUET.exists():
        speeches = pd.read_parquet(
            SPEECHES_PARQUET,
            columns=["speech_id", "institution_code", "date"],
        )
        sents = sents.merge(speeches, on="speech_id", how="left")
    else:
        sents["institution_code"] = pd.NA
        sents["date"] = pd.NaT

    # Scope + language filter (applied by caller before draw_sample; explicit here).
    in_scope = sents["institution_code"].isin(eff_scope)
    in_lang = sents["lang"] == lang
    pool = sents[in_scope & in_lang].copy()
    log.info("label: pool of %d in-scope English sentences", len(pool))

    # Skip sentences already labelled in prior runs.
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    existing_files = sorted(out_dir.glob("labels_*.parquet"))
    if existing_files:
        existing_df = pd.concat(
            [pd.read_parquet(f) for f in existing_files], ignore_index=True
        )
        existing_ids = set(existing_df["sentence_id"].tolist())
        log.info("Skipping %d already-labelled sentence_ids.", len(existing_ids))
        pool = pool[~pool["sentence_id"].isin(existing_ids)]

    sample = draw_sample(pool, max_sample=max_sample, stratify_by=stratify_by)
    log.info("Sample: %d sentences (cap=%d)", len(sample), max_sample)

    if not prompt_path.exists():
        raise FileNotFoundError(f"Rubric prompt not found: {prompt_path}")
    system_prompt = prompt_path.read_text(encoding="utf-8")
    prompt_sha = hashlib.sha256(system_prompt.encode()).hexdigest()[:16]

    avg_chars = int(sample["sentence_text"].str.len().mean()) if not sample.empty else 150
    est = estimate_cost(len(sample), batch_size, len(system_prompt), avg_chars)

    print("\n--- Labelling plan ---")
    print(f"  Sample size      : {est['n_sentences']:,}")
    print(f"  Batches          : {est['n_batches']:,}")
    print(f"  Est. input tok   : {est['est_input_tokens']:,}")
    print(f"  Est. output tok  : {est['est_output_tokens']:,}")
    print(f"  Est. cost (USD)  : ${est['est_cost_usd']:.2f}  (claude-sonnet-4-6 rates)")
    print(f"  Prompt sha256    : {prompt_sha}")
    print(f"  Output dir       : {out_dir}")

    # Per-GROUP breakdown — always printed so coverage is visible before each run.
    if "institution_code" in sample.columns and not sample.empty:
        from cbspeech.institutions import GROUP as _GROUP
        _s = sample.copy()
        if "group" not in _s.columns:
            _s["group"] = _s["institution_code"].map(_GROUP).fillna(_s["institution_code"])
        group_counts = _s["group"].value_counts()
        n_total = len(_s)
        print(f"\n  Per-GROUP distribution ({group_counts.shape[0]} groups):")
        for grp, cnt in group_counts.items():
            pct = cnt / n_total * 100
            print(f"    {grp:<15s} {cnt:4d}  ({pct:.1f}%)")

    if dry_run:
        print("\n  [DRY RUN — no API calls made]")
        return out_dir

    client = anthropic.Anthropic()
    rows: list[dict] = []
    quarantine_log: list[str] = []
    timestamp = datetime.now(timezone.utc).isoformat()

    sentences_list = sample["sentence_text"].tolist()
    sentence_ids = sample["sentence_id"].tolist()

    for start in range(0, len(sentences_list), batch_size):
        batch_sents = sentences_list[start : start + batch_size]
        batch_ids = sentence_ids[start : start + batch_size]

        results, quarantine = _label_batch(
            client, system_prompt, batch_sents, model, temperature, max_retries
        )
        quarantine_log.extend(quarantine)

        for i, (sent_id, _) in enumerate(zip(batch_ids, batch_sents)):
            label_obj = results.get(i + 1)
            if label_obj is None:
                quarantine_log.append(f"Missing result for sentence_id={sent_id}")
                continue
            rows.append({
                "sentence_id": sent_id,
                "label": label_obj["label"],
                "confidence": label_obj["confidence"],
                "rationale": label_obj["rationale"],
                "model_id": model,
                "prompt_sha": prompt_sha,
                "timestamp": timestamp,
            })

        done = min(start + batch_size, len(sentences_list))
        log.info("Labelled %d / %d", done, len(sentences_list))

    if rows:
        labels_df = pd.DataFrame(rows)
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        out_path = out_dir / f"labels_{ts_tag}.parquet"
        labels_df.to_parquet(out_path, index=False)
        log.info("Wrote %d labels -> %s", len(labels_df), out_path)
    else:
        log.warning("No labels written (all batches quarantined or sample empty).")

    if quarantine_log:
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        q_path = out_dir / f"quarantine_{ts_tag}.txt"
        q_path.write_text("\n".join(quarantine_log), encoding="utf-8")
        log.warning("%d quarantine entries -> %s", len(quarantine_log), q_path)

    return out_dir


def _load_cfg(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="LLM-label a stratified sample of in-scope sentences."
    )
    parser.add_argument("--indicator", default="config/indicators/hawk_dove.yaml")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print projected token spend and sample size; skip API calls.",
    )
    args = parser.parse_args(argv)
    cfg = _load_cfg(Path(args.indicator))
    run_labelling(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

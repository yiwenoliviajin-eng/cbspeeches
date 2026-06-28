"""
Score the full in-scope corpus with the trained gate + stance models.

Pipeline:
  1. Load in-scope, English sentences (sentences.parquet + speeches.parquet join).
  2. Apply the relevance gate; tag each sentence relevant / irrelevant + P(relevant).
  3. Apply the 3-class stance classifier to sentences that pass the gate.
  4. Write data/scores/hawk_dove.parquet, keyed on sentence_id and carrying
     speech_id + institution_code so aggregate.py can roll up by institutions.GROUP
     without a re-join.

Idempotent: sentence_ids already in scores.parquet are skipped.

Install extras before use::

    pip install -e ".[model]"

Run::

    python -m cbspeech.score --indicator config/indicators/hawk_dove.yaml
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)


def _select_device() -> str:
    """Return 'cuda', 'mps', or 'cpu' — whichever is available first."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_model(model_dir: Path, device: str):
    """Load a fine-tuned sequence classifier and tokenizer."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    if device != "cpu":
        model = model.to(device)
    return tokenizer, model


def _predict_proba(
    texts: list[str],
    tokenizer,
    model,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Return softmax probabilities, shape (n, n_labels)."""
    import torch
    import torch.nn.functional as F

    all_probs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch, truncation=True, max_length=128, padding=True, return_tensors="pt"
        )
        if device != "cpu":
            enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)

    return np.vstack(all_probs)


def score(
    cfg: dict,
    sentences_path: Path = Path("data/sentences.parquet"),
    *,
    scope: frozenset[str] | None = None,
    filter_lang: str | None = None,
) -> Path:
    """
    Apply the gate + stance models to all in-scope sentences and write scores.

    Args:
        cfg: Parsed YAML indicator config.
        sentences_path: Path to the sentences Parquet table.
        scope: Override V1_SCOPE.
        filter_lang: Override cfg['embed']['filter_lang'].

    Returns:
        Path to the scores Parquet file.
    """
    from cbspeech.ingest.normalise import SPEECHES_PARQUET
    from cbspeech.institutions import V1_SCOPE

    models_dir = Path(cfg["paths"]["models"])
    out_path = Path(cfg["paths"]["scores"])
    lang: str = filter_lang or cfg.get("embed", {}).get("filter_lang", "en")
    eff_scope: frozenset[str] = scope if scope is not None else V1_SCOPE
    label_schema: list[str] = cfg["label_schema"]  # [dovish, neutral, hawkish]

    if not sentences_path.exists():
        raise FileNotFoundError(f"Sentences table not found: {sentences_path}")

    sents = pd.read_parquet(sentences_path)
    if SPEECHES_PARQUET.exists():
        speeches = pd.read_parquet(
            SPEECHES_PARQUET, columns=["speech_id", "institution_code"]
        )
        sents = sents.merge(speeches, on="speech_id", how="left")
    else:
        sents["institution_code"] = pd.NA

    in_scope = sents["institution_code"].isin(eff_scope)
    in_lang = sents["lang"] == lang
    filtered = sents[in_scope & in_lang].copy()
    log.info("score: %d in-scope English sentences to process", len(filtered))

    # Idempotency: skip already-scored rows.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    if out_path.exists():
        existing_df = pd.read_parquet(out_path, columns=["sentence_id"])
        existing_ids = set(existing_df["sentence_id"].tolist())
        log.info("Skipping %d already-scored sentence_ids.", len(existing_ids))

    to_score = filtered[~filtered["sentence_id"].isin(existing_ids)].copy()
    if to_score.empty:
        log.info("Scores are up to date — nothing to score.")
        return out_path

    gate_dir = models_dir / "gate"
    stance_dir = models_dir / "stance"
    if not gate_dir.exists() or not stance_dir.exists():
        raise FileNotFoundError(
            f"Trained models not found at {models_dir}. Run train.py first."
        )

    device = _select_device()
    log.info("Device: %s", device)

    log.info("Loading gate model …")
    gate_tok, gate_model = _load_model(gate_dir, device)
    log.info("Loading stance model …")
    stance_tok, stance_model = _load_model(stance_dir, device)

    texts = to_score["sentence_text"].tolist()

    # Gate: label 0 = irrelevant, 1 = relevant.
    log.info("Applying relevance gate to %d sentences …", len(texts))
    gate_probs = _predict_proba(texts, gate_tok, gate_model, device)
    relevance_prob = gate_probs[:, 1].astype(np.float32)
    relevant_mask = relevance_prob >= 0.5
    log.info(
        "Gate: %d relevant / %d irrelevant",
        int(relevant_mask.sum()),
        int((~relevant_mask).sum()),
    )

    # Stance: only on sentences that pass the gate.
    n_labels = len(label_schema)
    stance_scores = np.zeros((len(texts), n_labels), dtype=np.float32)
    rel_indices = np.where(relevant_mask)[0].tolist()
    if rel_indices:
        rel_texts = [texts[i] for i in rel_indices]
        log.info("Applying stance model to %d relevant sentences …", len(rel_texts))
        rel_probs = _predict_proba(rel_texts, stance_tok, stance_model, device)
        for j, i in enumerate(rel_indices):
            stance_scores[i] = rel_probs[j]

    stance_class = [
        label_schema[int(np.argmax(stance_scores[i]))] if relevant_mask[i] else "irrelevant"
        for i in range(len(texts))
    ]

    result = to_score[["sentence_id", "speech_id", "institution_code"]].copy()
    result["relevance_prob"] = relevance_prob
    result["relevant"] = relevant_mask
    result["stance_class"] = stance_class
    for j, lbl in enumerate(label_schema):
        result[f"prob_{lbl}"] = stance_scores[:, j]

    if existing_ids:
        existing_full = pd.read_parquet(out_path)
        result = pd.concat([existing_full, result], ignore_index=True)

    result.to_parquet(out_path, index=False)
    log.info("Wrote %d total rows -> %s", len(result), out_path)
    return out_path


def _load_cfg(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Score in-scope sentences with the trained gate + stance models."
    )
    parser.add_argument("--indicator", default="config/indicators/hawk_dove.yaml")
    args = parser.parse_args(argv)
    cfg = _load_cfg(Path(args.indicator))
    score(cfg)


if __name__ == "__main__":
    main()

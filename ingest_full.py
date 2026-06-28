#!/usr/bin/env python
"""
One-off: full-corpus ingest + 1c-style verification, in a single fresh pass.

Why a script and not the CLI: BIS publishes only the current-year ZIP and the
full archive (speeches.zip), so historical years can only come through
load_bis_extract(years="all"). And normalise() appends+dedupes, so running
"all" on top of the existing 2025 store would make the deduper skip
re-splitting those speeches -- they would then read as zero-sentence rows and
pollute the retention check. So the 1c harness has to run in the SAME pass that
splits the speeches, against an EMPTY store.

Run from the repo root, against a cleared store:

    mv data/speeches.parquet data/sentences.parquet /tmp/        # or a backup dir
    python ingest_full.py 2>&1 | tee ingest_full.log

The script refuses to run if the store is still present, to keep the
diagnostics honest.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from cbspeech.ingest.bis_extract import load_bis_extract
from cbspeech.ingest.normalise import (
    normalise,
    MIN_SENTENCE_CHARS,
    _SPLIT_STATS,
    _AFFILIATION_RE,
)
from cbspeech.institutions import GROUP, V1_SCOPE

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("ingest_full")

# Guard: a fresh store is required for trustworthy retention numbers.
if Path("data/speeches.parquet").exists():
    raise SystemExit(
        "data/speeches.parquet is still present. Move data/speeches.parquet and "
        "data/sentences.parquet aside first, then re-run -- otherwise the deduper "
        "skips re-splitting the stored 2025 speeches and they pollute the retention "
        "check as zero-sentence rows."
    )

# Reset split stats so the dropped-segment counts reflect only this run.
_SPLIT_STATS["dropped"] = 0
_SPLIT_STATS["total"] = 0

log.info("Loading the full BIS archive (speeches.zip, ~120 MB; cached under data/raw/)")
raw = load_bis_extract(years="all")
log.info("Normalising %d raw speeches -> speeches/sentences parquet", len(raw))
speeches, sentences = normalise(raw)

print(f"\nspeeches : {len(speeches):,} rows")
print(f"sentences: {len(sentences):,} rows")

# --- YEAR COVERAGE (the thing this run is verifying) ---
dates = pd.to_datetime(speeches["date"], errors="coerce")
print(f"\nDate range : {dates.min()}  ->  {dates.max()}")
year_counts = (
    dates.dt.year.value_counts(dropna=True)
    .rename_axis("year").reset_index(name="n").sort_values("year")
)
print("Speeches per year:")
print(year_counts.to_string(index=False))

# --- institution_code distribution + uncoded ---
print("\nSpeeches by institution_code:")
counts = (
    speeches["institution_code"].fillna("(uncoded)")
    .value_counts(dropna=False)
    .rename_axis("institution_code").reset_index(name="n")
)
print(counts.to_string(index=False))
uncoded = int(
    speeches["institution_code"].isna().sum()
    + (speeches["institution_code"] == "").sum()
)
print(f"  -> {uncoded:,} uncoded (None or empty)")

# --- GROUP rollup (euro-area NCBs aggregate under "ECB") ---
print("\nSpeeches by group (GROUP rollup):")
group_counts = (
    speeches["institution_code"].map(GROUP).fillna("(uncoded)")
    .value_counts(dropna=False)
    .rename_axis("group").reset_index(name="n")
)
print(group_counts.to_string(index=False))

# --- in-scope total ---
in_scope_n = int(speeches["institution_code"].isin(V1_SCOPE).sum())
print(f"\nIn-scope speeches (V1_SCOPE): {in_scope_n:,} / {len(speeches):,}")

# --- RETENTION check (the older-format canary) ---
print("\nRETENTION check (kept sentence chars / raw_text chars):")
sent_chars = (
    sentences.assign(char_len=sentences["sentence_text"].str.len())
    .groupby("speech_id")["char_len"].sum().rename("kept_chars")
)
ret = speeches[["speech_id", "raw_text"]].copy()
ret["raw_chars"] = ret["raw_text"].str.len().fillna(0).astype(int)
ret = ret.merge(sent_chars, on="speech_id", how="left")
ret["kept_chars"] = ret["kept_chars"].fillna(0).astype(int)
ret["ratio"] = ret["kept_chars"] / ret["raw_chars"].clip(lower=1)
print(f"  5th-percentile retention ratio : {ret['ratio'].quantile(0.05):.3f}")
print(f"  Speeches with ratio < 0.40     : {int((ret['ratio'] < 0.4).sum())}")
print(f"  Speeches with 0 sentences      : {int((ret['kept_chars'] == 0).sum())}  (target: 0)")

# --- segments dropped below the minimum length ---
dropped_n, total_n = _SPLIT_STATS["dropped"], _SPLIT_STATS["total"]
if total_n:
    print(
        f"\nSegments dropped below MIN_SENTENCE_CHARS={MIN_SENTENCE_CHARS}: "
        f"{dropped_n:,}/{total_n:,} ({100 * dropped_n / total_n:.1f}%)"
    )

# --- UNCODED RESIDUAL: top 20 affiliations still missing from the vocabulary ---
print("\nUNCODED RESIDUAL - top 20 affiliation fragments (for vocab expansion):")
uncoded_mask = speeches["institution_code"].isna() | (speeches["institution_code"] == "")


def _affil(raw_text: str | None) -> str | None:
    if not raw_text:
        return None
    m = _AFFILIATION_RE.search(raw_text[:500])
    return m.group(1).strip() if m else None


affil = (
    speeches[uncoded_mask]["raw_text"].apply(_affil)
    .dropna().value_counts().head(20)
)
print("  (none)" if affil.empty else affil.to_string())

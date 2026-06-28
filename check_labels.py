#!/usr/bin/env python
"""
Post-hoc sanity on the labelled teacher sample, before training the student.

Answers two questions:
  1. Is the sample spread across monetary-policy regimes, or weighted to the
     data-dense 2010s?  (The reason we ingested the full 1996-2025 corpus.)
  2. What is the real stance balance behind the headline label counts -- in
     particular, is `hawkish` (the scarce class) thin enough to worry the TDW
     benchmark?

Joins the written labels back to speech dates via the two parquet tables.
Assumes the sentence table's id column is `sentence_id` (the frozen key the
labels reference).

Run from the repo root after a labelling run:
    python check_labels.py
"""
from __future__ import annotations

import glob

import pandas as pd

from cbspeech.institutions import GROUP

LABELS_GLOB = "data/labels/hawk_dove/labels_*.parquet"

# --- load all label files (robust to re-draws) ---
files = sorted(glob.glob(LABELS_GLOB))
if not files:
    raise SystemExit(f"No label files under {LABELS_GLOB}")
labels = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
labels = labels.drop_duplicates("sentence_id", keep="last")
print(f"Labels: {len(labels):,} rows from {len(files)} file(s)")

# --- full label breakdown ---
print("\nLabel distribution:")
for lab, n in labels["label"].value_counts().items():
    print(f"  {lab:<10} {n:5d}  ({100 * n / len(labels):4.1f}%)")
relevant = labels[labels["label"] != "irrelevant"]
print(f"  -> relevant (trains the gate's positive side): {len(relevant):,} "
      f"({100 * len(relevant) / len(labels):.1f}%)")

# --- stance balance among relevant (this is what trains the 3-class head) ---
print("\nStance balance among relevant (the 3-class training signal):")
stance = relevant[relevant["label"].isin(["dovish", "neutral", "hawkish"])]
print(stance["label"].value_counts().to_string())

# --- confidence shape ---
print("\nConfidence (teacher self-reported):")
print(f"  mean {labels['confidence'].mean():.3f}   "
      f"<0.60: {int((labels['confidence'] < 0.60).sum())}   "
      f"<0.50: {int((labels['confidence'] < 0.50).sum())}")

# --- join sentence_id -> speech date + institution_code ---
sents = pd.read_parquet("data/sentences.parquet", columns=["sentence_id", "speech_id"])
sp = pd.read_parquet("data/speeches.parquet",
                     columns=["speech_id", "institution_code", "date"])
j = (labels.merge(sents, on="sentence_id", how="left")
           .merge(sp, on="speech_id", how="left"))
j["year"] = pd.to_datetime(j["date"], errors="coerce").dt.year
j["group"] = j["institution_code"].map(GROUP)

missing = int(j["year"].isna().sum())
if missing:
    print(f"\nWARNING: {missing} labelled sentences did not join to a date "
          "(sentence_id mismatch between labels and the sentence table?)")


def era(y: float) -> str:
    if pd.isna(y):
        return "(unknown)"
    if y < 2008:
        return "pre-2008"
    if y < 2016:
        return "2008-2015"
    return "2016+"


j["era"] = j["year"].apply(era)

# --- YEAR SPREAD (the point of the full-corpus detour) ---
print("\nLabelled sample by year:")
yr = (j["year"].value_counts(dropna=True)
      .rename_axis("year").reset_index(name="n").sort_values("year"))
print(yr.to_string(index=False))

print("\nLabelled sample by era:")
order = ["pre-2008", "2008-2015", "2016+", "(unknown)"]
print(j["era"].value_counts().reindex(order).dropna().astype(int).to_string())

# --- label x era: is stance coverage itself regime-skewed? ---
print("\nLabel x era:")
print(pd.crosstab(j["label"], j["era"]).reindex(columns=order).dropna(axis=1, how="all").to_string())

# --- group sanity (cross-check the dry-run's per-GROUP plan) ---
print("\nLabelled sample by group:")
print(j["group"].value_counts(dropna=False).to_string())

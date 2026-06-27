#!/usr/bin/env python3
"""
Data-spike harness for the CB-speech indicator factory.
stdlib + pandas only. No project imports, no gingado.
Verifies the BIS speech extract's structure, metadata, and sentence
segmentation on ONE year of real data, to decide whether to freeze the SCHEMA.
Uses the CONFIRMED annual-ZIP path (the gingado loader is unverified).
    python scripts/spike_data.py
"""
import io, re, sys, zipfile, urllib.request
from pathlib import Path
import pandas as pd

ZIP_URL          = "https://www.bis.org/speeches/speeches_2025.zip"  # confirmed live
CACHE            = Path("data/raw/speeches_2025.zip")
SAMPLE_SPEECHES  = 3      # speeches to eyeball for segmentation
SENTENCES_SHOWN  = 40     # consecutive sentences printed per sample
MIN_CHARS        = 20     # project's current floor; we measure its bite

# 1. fetch (cached) -------------------------------------------------------
CACHE.parent.mkdir(parents=True, exist_ok=True)
if not CACHE.exists():
    print(f"Downloading {ZIP_URL} ...", flush=True)
    urllib.request.urlretrieve(ZIP_URL, CACHE)
print(f"ZIP: {CACHE} ({CACHE.stat().st_size/1e6:.1f} MB)\n")

# 2. inspect archive ------------------------------------------------------
with zipfile.ZipFile(CACHE) as z:
    names = z.namelist()
    print(f"Archive: {len(names)} entries; first few: {names[:5]}")
    csvs = [n for n in names if n.lower().endswith(".csv")]
    if not csvs:
        exts = sorted({Path(n).suffix.lower() for n in names})
        print(f"No .csv inside. Extensions present: {exts} — tell me and I'll adjust.")
        sys.exit(0)
    print(f"Reading: {csvs[0]}")
    raw = z.read(csvs[0])
try:
    df = pd.read_csv(io.BytesIO(raw))
except UnicodeDecodeError:
    df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")

# 3. structure ------------------------------------------------------------
print(f"\n=== SPEECHES (raw) ===\nrows: {len(df):,}   cols: {df.shape[1]}")
print("\ncolumns / dtypes:\n" + df.dtypes.to_string())
print("\nnull counts:\n" + df.isna().sum().to_string())
with pd.option_context("display.max_colwidth", 120):
    print("\nfirst row (transposed):\n" + df.iloc[0].to_string())

# 4. locate key columns ---------------------------------------------------
def find_col(cands):
    low = {c.lower(): c for c in df.columns}
    return next((low[c] for c in cands if c in low), None)

col_text  = find_col(["text", "raw_text", "speech", "body", "content"])
col_date  = find_col(["date", "speech_date", "published"])
col_inst  = find_col(["institution", "central_bank", "bank", "author_institution"])
col_who   = find_col(["author", "speaker", "name"])
col_title = find_col(["title", "heading"])
print(f"\ndetected -> text:{col_text} date:{col_date} institution:{col_inst} "
      f"speaker:{col_who} title:{col_title}")

# 5. metadata sanity ------------------------------------------------------
if col_date:
    d = pd.to_datetime(df[col_date], errors="coerce")
    print(f"\ndate range: {d.min()} -> {d.max()}  ({d.isna().sum()} unparseable)")
if col_inst:
    print(f"\ndistinct institutions: {df[col_inst].nunique()}  (top 25 by count)")
    print(df[col_inst].value_counts(dropna=False).head(25).to_string())

# 6. sentence segmentation (regex, abbreviation-aware) --------------------
_ABBRS = ["Mr","Mrs","Ms","Dr","Prof","Sr","Jr","St","vs","etc","e.g","i.e","cf",
          "approx","No","Fig","Gov","Govt","U.S","U.K","p.m","a.m","Inc","Ltd",
          "Co","Corp","Jan","Feb","Mar","Apr","Jun","Jul","Aug","Sep","Sept",
          "Oct","Nov","Dec"]
_PH = "\u0001"
def split_sentences(text):
    t = re.sub(r"\s+", " ", str(text)).strip()
    for ab in _ABBRS:
        t = re.sub(rf"\b{re.escape(ab)}\.", ab.replace('.', _PH) + _PH, t)
    t = re.sub(r"\b([A-Z])\.", r"\1" + _PH, t)            # initials  J. Smith
    t = re.sub(r"(\d)\.(\d)", r"\1" + _PH + r"\2", t)      # decimals  3.5
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'“‘(\[]?[A-Z0-9])", t)
    return [p.replace(_PH, ".").strip() for p in parts if p.strip()]

if col_text:
    print("\n=== SEGMENTATION SAMPLE ===")
    for i in range(min(SAMPLE_SPEECHES, len(df))):
        sents = split_sentences(df[col_text].iloc[i])
        head = str(df[col_title].iloc[i] if col_title else f"speech {i}")[:80]
        print(f"\n--- {head} | {len(sents)} sentences ---")
        for j, s in enumerate(sents[:SENTENCES_SHOWN]):
            flag = "  <DROP" if len(s) < MIN_CHARS else ""
            print(f"[{j:>3}] ({len(s):>3}) {s[:140]}{flag}")
    total = dropped = 0
    for t in df[col_text].dropna():
        ss = split_sentences(t)
        total += len(ss); dropped += sum(1 for s in ss if len(s) < MIN_CHARS)
    print(f"\nyear totals: {total:,} sentences; "
          f"{dropped:,} ({dropped/max(total,1):.1%}) below {MIN_CHARS} chars")
else:
    print("\nNo text column detected — paste the column list and I'll fix the detector.")

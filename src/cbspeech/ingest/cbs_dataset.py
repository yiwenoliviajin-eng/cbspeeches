# src/cbspeech/ingest/cbs_dataset.py
"""
Alternative bootstrap: CBS Dataset (Romelli et al.) from cbspeeches.com.

Loads the CSV export and maps its columns onto the same canonical speeches
schema produced by ``bis_extract.py``.

The CBS dataset covers ~35 k speeches from 131 central banks, 1986–2023.
Column names are not pre-assumed: the loader resolves them from a priority
list of known candidates and warns when a column cannot be found.

Download the CSV from https://cbspeeches.com and pass the local path to
``load_cbs_dataset()``.

Usage::

    from cbspeech.ingest.cbs_dataset import load_cbs_dataset

    df = load_cbs_dataset("data/raw/cbspeeches.csv")

Run as a module::

    python -m cbspeech.ingest.cbs_dataset data/raw/cbspeeches.csv
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from cbspeech.institutions import match_institution

log = logging.getLogger(__name__)

_SOURCE = "cbs_dataset"

# ---------------------------------------------------------------------------
# Column resolution
# ---------------------------------------------------------------------------

# Priority-ordered candidate column names for each canonical field.
# TODO: download the CBS codebook from https://cbspeeches.com and verify / extend
# this list against the actual CSV header row before the first production run.
_CANDIDATES: dict[str, list[str]] = {
    "speaker":     ["author", "speaker", "name", "speaker_name", "Author", "Speaker"],
    "institution": ["central_bank", "bank", "institution", "cb_name", "Bank",
                    "Central Bank", "central bank"],
    "role":        ["position", "role", "title", "speaker_role", "Position",
                    "Role", "Title"],
    "date":        ["date", "speech_date", "Date", "DATE", "speechdate"],
    "title":       ["title", "speech_title", "Title", "headline", "Headline"],
    "url":         ["url", "link", "source_url", "URL", "Link"],
    "raw_text":    ["text", "speech_text", "body", "content", "full_text",
                    "fulltext", "Text", "Body"],
}


def _resolve(df: pd.DataFrame, canonical: str) -> str | None:
    """Return the first candidate column present in *df*, or ``None``."""
    for cand in _CANDIDATES.get(canonical, []):
        if cand in df.columns:
            return cand
    return None


# ---------------------------------------------------------------------------
# ID generation (mirrors bis_extract._make_speech_id)
# ---------------------------------------------------------------------------

def _make_speech_id(url: str | None, title: str | None, date: object) -> str:
    """Return a stable 32-char hex SHA-256 ID for one CBS speech."""
    if url and not pd.isna(url):
        key = f"{_SOURCE}|{url}"
    else:
        key = f"{_SOURCE}|{date}|{str(title)[:200]}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_cbs_dataset(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the CBS dataset CSV and return a DataFrame in the canonical speeches schema.

    Args:
        csv_path: Path to the CBS dataset CSV file downloaded from cbspeeches.com.

    Returns:
        DataFrame with columns:
        ``speech_id, institution, speaker, role, date, title, url, source, raw_text``

    Raises:
        FileNotFoundError: if *csv_path* does not exist.
        ValueError: if mandatory columns (``date`` or ``raw_text``) cannot be
                    resolved from the CSV header.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CBS dataset CSV not found: {csv_path}")

    log.info("Loading CBS dataset from %s", csv_path)

    # Try UTF-8 first; fall back to latin-1 for older exports.
    try:
        raw = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        log.warning("UTF-8 decode failed; retrying with latin-1")
        raw = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)

    log.info("Raw CBS CSV: %d rows, columns: %s", len(raw), list(raw.columns))

    out: dict[str, pd.Series] = {}

    for canonical, _ in _CANDIDATES.items():
        matched = _resolve(raw, canonical)
        if matched:
            out[canonical] = raw[matched]
        else:
            log.warning(
                "CBS dataset: no column found for '%s' (tried: %s)",
                canonical,
                _CANDIDATES[canonical],
            )
            out[canonical] = pd.Series(pd.NA, index=raw.index)

    result = pd.DataFrame(out)

    # Mandatory columns: fail loudly rather than silently producing empty data.
    for required in ("date", "raw_text"):
        if result[required].isna().all():
            raise ValueError(
                f"Could not map mandatory column '{required}' from CBS CSV. "
                f"Available columns: {list(raw.columns)}"
            )

    result["date"] = pd.to_datetime(result["date"], errors="coerce").dt.date
    result["source"] = _SOURCE

    result["speech_id"] = result.apply(
        lambda r: _make_speech_id(r.get("url"), r.get("title"), r.get("date")),
        axis=1,
    )

    # Populate institution_code via vocabulary match.
    # CBS CSV has an explicit institution column; use it as the primary signal,
    # then fall back to title and the first 500 chars of text.
    inst_col = result["institution"].fillna("").astype(str)
    title_col = result["title"].fillna("").astype(str) if "title" in result.columns else pd.Series("", index=result.index)
    text_col = result["raw_text"].fillna("").astype(str) if "raw_text" in result.columns else pd.Series("", index=result.index)

    inst_results = [
        match_institution(inst, title, text[:500])
        for inst, title, text in zip(inst_col, title_col, text_col)
    ]
    result["institution_code"] = [r[0] for r in inst_results]

    cols = [
        "speech_id", "institution_code", "institution", "speaker", "role",
        "date", "title", "url", "source", "raw_text",
    ]
    return result[[c for c in cols if c in result.columns]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) < 2:
        print("Usage: python -m cbspeech.ingest.cbs_dataset <path-to-cbspeeches.csv>")
        sys.exit(1)
    df = load_cbs_dataset(sys.argv[1])
    print(f"Loaded {len(df):,} speeches")
    print(df.dtypes.to_string())
    print(df.head(3).to_string())

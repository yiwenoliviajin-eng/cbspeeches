# src/cbspeech/ingest/bis_extract.py
"""
Primary corpus source: BIS pre-compiled full-text extract of central bank speeches.

Downloads the annual or full BIS speeches ZIP directly from bis.org and
extracts the bundled CSV.  ZIP files are cached locally under ``data/raw/``.

The CSV columns are confirmed (2025 extract spike):
    ``url``, ``title``, ``description``, ``date``, ``text``, ``author``

``description`` encodes speaker affiliation and role, e.g.:
    "Speech by Ms Lisa D Cook, Member of the Board of Governors of the
     Federal Reserve System, at the Seventh Conference on Law and
     Macroeconomics, Georgetown University Law Center, Washington DC"

There is NO ``institution`` column in the raw CSV.  Institution is derived
from ``description`` via :func:`cbspeech.institutions.match_institution`.

Note: ``gingado`` is still a project dependency (used for SDMX data via
``gingado.datasets.load_SDMX_data``), but its ``load_CB_speeches`` path is
no longer used here.

Usage::

    from cbspeech.ingest.bis_extract import load_bis_extract

    df = load_bis_extract(years=2025)          # single year
    df = load_bis_extract(years="all")         # full archive (~120 MB)

Run as a module to ingest a single year and print a summary::

    python -m cbspeech.ingest.bis_extract 2025
"""
from __future__ import annotations

import hashlib
import logging
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

from cbspeech.institutions import match_institution

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# TODO: verify URL patterns against https://www.bis.org/cbspeeches/download.htm
# before the first production run.
_BIS_ZIP_YEAR = "https://www.bis.org/speeches/speeches_{year}.zip"
_BIS_ZIP_ALL = "https://www.bis.org/speeches/speeches.zip"

RAW_DIR = Path("data/raw")

_SOURCE = "bis_extract"


# ---------------------------------------------------------------------------
# ZIP download and extraction
# ---------------------------------------------------------------------------

def _zip_download(url: str, dest: Path) -> None:
    """Download *url* to *dest*, streaming to avoid loading into RAM."""
    log.info("Downloading %s -> %s", url, dest)
    with requests.get(url, timeout=300, stream=True) as resp:
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def _extract_zip_to_df(zip_path: Path) -> pd.DataFrame:
    """
    Open a BIS speeches ZIP and return its contents as a DataFrame.

    Assumes the archive contains one CSV file (confirmed for 2025 extract).
    If the structure differs in future extracts, update the extraction logic
    here and document it.

    Args:
        zip_path: Local path to a downloaded BIS ZIP archive.

    Returns:
        DataFrame from the first CSV found in the archive.

    Raises:
        ValueError: if the archive contains no CSV files.
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(
                f"No CSV found in {zip_path}. Archive members (first 20): {names[:20]}"
            )
        csv_name = csv_names[0]
        log.info("Extracting '%s' from %s", csv_name, zip_path)
        with zf.open(csv_name) as fh:
            try:
                df = pd.read_csv(fh, encoding="utf-8", low_memory=False)
            except UnicodeDecodeError:
                log.warning("UTF-8 decode failed; retrying with latin-1")
                with zf.open(csv_name) as fh2:
                    df = pd.read_csv(fh2, encoding="latin-1", low_memory=False)

    log.info("Extracted %d rows from %s", len(df), zip_path)
    return df


def _zip_load_year(year: int, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Download (or use cached) the annual BIS speeches ZIP for *year*."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"bis_speeches_{year}.zip"
    if not dest.exists():
        _zip_download(_BIS_ZIP_YEAR.format(year=year), dest)
    else:
        log.info("Using cached ZIP: %s", dest)
    return _extract_zip_to_df(dest)


def _zip_load_all(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Download (or use cached) the full BIS speeches ZIP (all years)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "bis_speeches_all.zip"
    if not dest.exists():
        _zip_download(_BIS_ZIP_ALL, dest)
    else:
        log.info("Using cached full ZIP: %s", dest)
    return _extract_zip_to_df(dest)


# ---------------------------------------------------------------------------
# Role extraction
# ---------------------------------------------------------------------------

def _extract_role(description: str) -> str | None:
    """
    Best-effort extraction of the role phrase from a BIS description string.

    Expected format: "Speech by [Honorific] Name, Role, at Venue, ..."
    Returns the phrase between the speaker name and the venue preposition,
    or ``None`` when the format is not recognised or there is no explicit role.
    """
    if not description:
        return None
    # Capture everything after "by [Optional-Honorific] Name,"
    m = re.search(
        r"\bby\s+(?:(?:Mr|Ms|Mrs|Dr|Prof)\.?\s+)?[^,]+,\s*(.+)",
        description,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None

    after_name = m.group(1).strip()

    # If immediately followed by a venue preposition, there is no role field.
    if re.match(r"(?:at|during|before|to|for|in)\b", after_name, re.IGNORECASE):
        return None

    # Extract role up to the next ", at/during/before/..." separator.
    role_m = re.match(
        r"(.+?)(?:,\s*(?:at|during|before|to|for|in)\b|$)",
        after_name,
        re.IGNORECASE | re.DOTALL,
    )
    if role_m:
        role = role_m.group(1).strip().rstrip(",")
        return role if role else None

    return None


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def _make_speech_id(source: str, url: str | None, title: str | None, date: object) -> str:
    """
    Return a stable 32-char hex SHA-256 ID for one speech.

    Uses ``source|url`` when a URL is available; falls back to
    ``source|date|title[:200]`` otherwise.
    """
    if url and not pd.isna(url):
        key = f"{source}|{url}"
    else:
        key = f"{source}|{date}|{str(title)[:200]}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Column mapping
# ---------------------------------------------------------------------------

def _map_bis_columns(raw: pd.DataFrame, source_tag: str = _SOURCE) -> pd.DataFrame:
    """
    Rename BIS ZIP CSV columns to the canonical speeches schema.

    Confirmed input columns (2025 extract):
        ``url``, ``title``, ``description``, ``date``, ``text``, ``author``

    Derivation:
    * ``speaker``  — from ``author`` (clean, no processing needed).
    * ``institution_code``, ``institution`` — from
      :func:`~cbspeech.institutions.match_institution` applied to
      ``description`` (authoritative), then ``title``, then the first 500
      characters of ``text``.  No match → both ``None`` (uncoded; corpus
      stays complete for later scope expansion).
    * ``role`` — best-effort phrase between speaker name and venue in
      ``description``; ``None`` when not found.

    Args:
        raw: DataFrame with raw BIS ZIP CSV column names.
        source_tag: Value written into the ``source`` column.

    Returns:
        DataFrame with canonical column order:
        ``speech_id, institution_code, institution, speaker, role,
        date, title, url, source, raw_text``
    """
    col_map = {
        "text": "raw_text",
        "author": "speaker",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})

    # Ensure canonical text columns exist before use.
    for col in ("raw_text", "title", "description"):
        if col not in df.columns:
            log.warning("Column '%s' missing from BIS data; filling with NA", col)
            df[col] = pd.NA

    descriptions = df["description"].fillna("").astype(str)
    titles = df["title"].fillna("").astype(str)
    raw_texts = df["raw_text"].fillna("").astype(str)

    # Institution: scan description first (authoritative), then title, then
    # first 500 chars of text.  Full body scan is intentionally excluded —
    # it would match any bank merely mentioned in the speech.
    inst_results = [
        match_institution(d, t, r[:500])
        for d, t, r in zip(descriptions, titles, raw_texts)
    ]
    df["institution_code"] = [r[0] for r in inst_results]
    df["institution"] = [r[1] for r in inst_results]

    # Role: best-effort from description.
    df["role"] = descriptions.apply(_extract_role)

    df.drop(columns=["description"], errors="ignore", inplace=True)

    # Ensure remaining canonical columns exist.
    for col in ("url", "title", "speaker"):
        if col not in df.columns:
            log.warning("Column '%s' missing from BIS data; filling with NA", col)
            df[col] = pd.NA

    df["date"] = pd.to_datetime(df.get("date", pd.NaT), errors="coerce").dt.date
    df["source"] = source_tag

    df["speech_id"] = df.apply(
        lambda r: _make_speech_id(
            source_tag,
            r.get("url"),
            r.get("title"),
            r.get("date"),
        ),
        axis=1,
    )

    cols = [
        "speech_id", "institution_code", "institution", "speaker", "role",
        "date", "title", "url", "source", "raw_text",
    ]
    return df[[c for c in cols if c in df.columns]]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_bis_extract(
    years: str | int | list[int] = "all",
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """
    Load the BIS central bank speeches corpus from the annual/full ZIP archive.

    Downloads and caches the ZIP from bis.org; subsequent calls use the local
    cache under *raw_dir*.

    Args:
        years: ``"all"`` for the full archive, a single ``int`` year, or a
               list of ``int`` years for a targeted subset.
        raw_dir: Directory for caching raw ZIP downloads (``data/raw/`` by
                 default).

    Returns:
        DataFrame with canonical columns:
        ``speech_id, institution_code, institution, speaker, role,
        date, title, url, source, raw_text``
    """
    if years == "all":
        raw = _zip_load_all(raw_dir)
    elif isinstance(years, int):
        raw = _zip_load_year(years, raw_dir)
    else:
        frames = [_zip_load_year(int(y), raw_dir) for y in years]
        raw = pd.concat(frames, ignore_index=True)

    return _map_bis_columns(raw)


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    year_arg: str | int = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    df = load_bis_extract(years=year_arg)
    print(f"Loaded {len(df):,} speeches")
    print(df.dtypes.to_string())
    print(df.head(3).to_string())

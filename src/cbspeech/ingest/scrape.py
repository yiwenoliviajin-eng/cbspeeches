# src/cbspeech/ingest/scrape.py
"""
Freshness top-up: incremental scraping of new BIS central bank speeches.

This module fetches speeches from bis.org/cbspeeches that are newer than the
most recent date already held in the corpus.  It is a *secondary* source;
the BIS pre-compiled extract (``bis_extract.py``) is preferred for bulk loads.

**Important — all HTML selectors need verification.**
Every CSS selector, URL pattern, and date format below is marked with a TODO
comment.  The live HTML structure of bis.org/cbspeeches is NOT inspected
during code authoring and MUST be validated against the page before running
this module in production.  The selectors reflect common BIS site conventions
but may be out of date.

Approach:
  - Paginate the speeches listing (``/cbspeeches/index.htm``).
  - For each speech, try to extract text from the HTML detail page first;
    fall back to the linked PDF via PyMuPDF if the HTML body is absent or
    very short.
  - Stop paginating once a speech's date is on or before *since*.
  - Be polite: 1.5-second delay between requests; identify as a research bot.

Usage::

    from datetime import date
    from cbspeech.ingest.scrape import scrape_new_speeches

    df = scrape_new_speeches(since=date(2024, 1, 1), max_pages=5)

Run as a module (scrapes the two most-recent listing pages)::

    python -m cbspeech.ingest.scrape 2024-01-01
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from datetime import date, datetime
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
import requests
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — all URLs/selectors need verification against the live page
# ---------------------------------------------------------------------------

# TODO: verify this is the correct listing page URL; there may be a query
# parameter for language/date filtering, e.g. ?bisurl=cbspeeches&from=...
_LISTING_URL = "https://www.bis.org/cbspeeches/index.htm"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; cbspeech-research-bot/1.0; "
        "non-commercial academic research)"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_CRAWL_DELAY_S = 1.5  # seconds between requests; keep polite

RAW_DIR = Path("data/raw/scrape")

_SOURCE = "scrape"


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _get(url: str, session: requests.Session, timeout: int = 30) -> BeautifulSoup:
    """Fetch *url* and return a BeautifulSoup parse tree (html.parser)."""
    resp = session.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    time.sleep(_CRAWL_DELAY_S)
    return BeautifulSoup(resp.content, "html.parser")


# ---------------------------------------------------------------------------
# Listing page parser
# ---------------------------------------------------------------------------

def _parse_listing(soup: BeautifulSoup) -> list[dict[str, str]]:
    """
    Extract speech metadata from one BIS speeches listing page.

    TODO: verify **every** selector below against the live page at
    https://www.bis.org/cbspeeches/index.htm.  The selectors are based on
    BIS site conventions observed in 2023-2024 but the page may have changed.

    Returns:
        List of dicts with keys: ``url``, ``title``, ``date_str``,
        ``description``.
    """
    results: list[dict[str, str]] = []

    # TODO: confirm the container element; the listing may be a <table> with
    # class 'documentList', a <div class="list_leftnav">, or a <ul>.
    # Try several candidates and pick the first that yields rows.
    container = (
        soup.find("table", class_="documentList")
        or soup.find("div", class_="list_leftnav")
        or soup.find("ul", class_="cbspeeches")
    )

    if container is None:
        # Last resort: search for any table on the page.
        container = soup.find("table")

    if container is None:
        log.warning(
            "No listing container found on BIS page. "
            "TODO: inspect the live HTML and update the selector."
        )
        return results

    # TODO: confirm whether rows are <tr>, <li>, or <div> elements with class
    # 'item', 'row', or similar.
    rows = container.find_all(["tr", "li"], recursive=False) or container.find_all(
        "div", class_=re.compile(r"item|row|speech", re.I)
    )

    for row in rows:
        # TODO: verify column selectors for date, title, and description cells.
        # Common BIS column class names observed historically:
        #   date cell:  class="item_date" or class="date"
        #   title cell: class="item_title" or class="title"
        #   desc cell:  class="item_desc" or class="description"
        date_cell = row.find(class_=re.compile(r"date", re.I))
        title_cell = row.find(class_=re.compile(r"title", re.I))
        desc_cell = row.find(class_=re.compile(r"desc|author|speaker", re.I))

        if title_cell is None:
            continue

        link = title_cell.find("a")
        if link is None:
            continue

        href = link.get("href", "")
        # TODO: verify whether BIS uses absolute or relative URLs in href.
        # Relative paths starting with '/' are common; handle both.
        if href.startswith("/"):
            full_url = f"https://www.bis.org{href}"
        elif href.startswith("http"):
            full_url = href
        else:
            log.debug("Skipping unrecognised href: %r", href)
            continue

        results.append(
            {
                "url": full_url,
                "title": link.get_text(strip=True),
                "date_str": date_cell.get_text(strip=True) if date_cell else "",
                "description": desc_cell.get_text(strip=True) if desc_cell else "",
            }
        )

    return results


# ---------------------------------------------------------------------------
# Date parsing
# ---------------------------------------------------------------------------

_DATE_FORMATS = [
    "%d %b %Y",   # "15 Jan 2024"  — most common BIS format
    "%d/%m/%Y",   # "15/01/2024"
    "%Y-%m-%d",   # "2024-01-15"   — ISO
    "%B %d, %Y",  # "January 15, 2024"
    "%d.%m.%Y",   # "15.01.2024"
]


def _parse_date(date_str: str) -> date | None:
    """
    Parse a date string from the BIS listing page.

    TODO: confirm the exact date format used on the live page.  The formats
    listed above cover common BIS conventions; add more if needed.

    Args:
        date_str: Raw text from the date cell.

    Returns:
        ``datetime.date`` or ``None`` if parsing fails.
    """
    date_str = date_str.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    log.warning("Could not parse date string: %r", date_str)
    return None


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------

def _next_page_url(soup: BeautifulSoup) -> str | None:
    """
    Find the URL of the next listing page.

    TODO: verify the pagination structure on bis.org/cbspeeches.  Common
    patterns observed on BIS pages:
      - An <a> tag with class 'arrow_next' or text containing 'next'
      - A query parameter ``?from=N`` or ``?offset=N`` appended to the URL
      - A rel="next" link in the <head>

    Returns:
        Absolute URL of the next page, or ``None`` if this is the last page.
    """
    # Try rel="next" first (cleanest signal).
    rel_next = soup.find("link", rel="next")
    if rel_next and rel_next.get("href"):
        href = rel_next["href"]
        return f"https://www.bis.org{href}" if href.startswith("/") else href

    # TODO: adjust this selector to match the actual pagination HTML.
    next_link = soup.find(
        "a",
        class_=re.compile(r"arrow.?next|next.?page", re.I),
    ) or soup.find("a", string=re.compile(r"\bnext\b", re.I))

    if next_link:
        href = next_link.get("href", "")
        if href:
            return f"https://www.bis.org{href}" if href.startswith("/") else href

    return None


# ---------------------------------------------------------------------------
# Speech text extraction
# ---------------------------------------------------------------------------

def _extract_html_text(soup: BeautifulSoup) -> str:
    """
    Extract speech body text from a BIS detail page.

    TODO: verify the CSS selector for the speech body container.  Candidates
    observed on BIS pages:
      - <div class="wordsWrap">    — used on some BIS pages as of 2024
      - <div class="content">
      - <article>
      - <div id="main-content">

    Returns:
        Extracted text, or empty string if no body container is found.
    """
    # TODO: update these selectors after inspecting the live detail page.
    body = (
        soup.find("div", class_="wordsWrap")
        or soup.find("div", class_=re.compile(r"^content$", re.I))
        or soup.find("article")
        or soup.find("div", id=re.compile(r"main.content", re.I))
    )
    if body is None:
        return ""
    return body.get_text(separator=" ", strip=True)


def _extract_pdf_text(
    pdf_url: str,
    session: requests.Session,
    raw_dir: Path,
) -> str:
    """
    Download *pdf_url* and extract text with PyMuPDF (``fitz``).

    Caches the PDF under *raw_dir* using a hash of the URL as the filename.

    Args:
        pdf_url: Absolute URL to the PDF file.
        session: Active ``requests.Session``.
        raw_dir: Directory for caching PDFs.

    Returns:
        Extracted plain text, or empty string on failure.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    pdf_name = hashlib.sha256(pdf_url.encode()).hexdigest()[:20] + ".pdf"
    pdf_path = raw_dir / pdf_name

    try:
        if not pdf_path.exists():
            log.info("Downloading PDF: %s", pdf_url)
            resp = session.get(pdf_url, headers=_HEADERS, timeout=60)
            resp.raise_for_status()
            pdf_path.write_bytes(resp.content)
            time.sleep(_CRAWL_DELAY_S)

        doc = fitz.open(str(pdf_path))
        pages = [page.get_text() for page in doc]
        doc.close()
        return " ".join(pages)

    except Exception as exc:
        log.warning("PDF extraction failed for %s: %s", pdf_url, exc)
        return ""


def _fetch_speech_text(
    url: str,
    session: requests.Session,
    raw_dir: Path,
) -> str:
    """
    Fetch the full text of one speech: try HTML first, fall back to PDF.

    Args:
        url: Speech detail page URL.
        session: Active ``requests.Session``.
        raw_dir: Cache directory for PDFs.

    Returns:
        Full text, or empty string on complete failure.
    """
    try:
        soup = _get(url, session)
    except requests.RequestException as exc:
        log.warning("Failed to fetch %s: %s", url, exc)
        return ""

    text = _extract_html_text(soup)
    if len(text) >= 300:  # reasonable minimum for a speech body
        return text

    # TODO: verify the PDF link selector on BIS detail pages.
    # Common pattern: a direct link to the PDF version of the speech.
    pdf_link = soup.find("a", href=re.compile(r"\.pdf$", re.I))
    if pdf_link:
        pdf_href = pdf_link.get("href", "")
        if pdf_href.startswith("/"):
            pdf_href = f"https://www.bis.org{pdf_href}"
        if pdf_href:
            return _extract_pdf_text(pdf_href, session, raw_dir)

    if text:
        # Return whatever HTML text was found even if short
        return text

    log.warning("No text extracted from %s (HTML: %d chars, no PDF link)", url, len(text))
    return ""


# ---------------------------------------------------------------------------
# Description parsing
# ---------------------------------------------------------------------------

def _parse_description(description: str) -> tuple[str, str, str]:
    """
    Attempt to extract speaker, role, and institution from the byline.

    TODO: verify the actual byline format on bis.org/cbspeeches listings.
    Typical observed format: ``"John Doe, Governor, Bank of England"``.
    Some entries may only have role + institution without a speaker name
    (since the name also appears in the ``title`` or a separate column).

    Returns:
        Tuple of (speaker, role, institution), any of which may be empty.
    """
    if not description:
        return "", "", ""

    # Split on comma, dash, or em-dash; strip surrounding whitespace.
    parts = [p.strip() for p in re.split(r"[,\-–—]", description, maxsplit=2)]

    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        # Could be "Role, Institution" or "Name, Institution"
        return "", parts[0], parts[1]
    return "", "", parts[0] if parts else ""


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def _make_speech_id(url: str) -> str:
    """Return a stable 32-char hex SHA-256 ID for a scraped speech."""
    return hashlib.sha256(f"{_SOURCE}|{url}".encode()).hexdigest()[:32]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrape_new_speeches(
    since: date | None = None,
    max_pages: int = 20,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """
    Incrementally fetch speeches from bis.org/cbspeeches newer than *since*.

    Paginates the BIS listing until it reaches a speech dated on or before
    *since*, or until *max_pages* listing pages have been processed.

    Args:
        since: Only return speeches with ``date > since``.  Pass ``None`` to
               scrape all pages up to *max_pages* (use sparingly — the full
               archive is large; prefer ``bis_extract.py`` for bulk loads).
        max_pages: Safety cap on the number of listing pages visited per call.
        raw_dir: Cache directory for PDFs.

    Returns:
        DataFrame with canonical speeches schema columns:
        ``speech_id, institution, speaker, role, date, title, url, source, raw_text``
        Empty DataFrame (correct schema, zero rows) if nothing new is found.
    """
    _EMPTY_COLS = [
        "speech_id", "institution", "speaker", "role", "date",
        "title", "url", "source", "raw_text",
    ]

    session = requests.Session()
    records: list[dict] = []
    page_url: str | None = _LISTING_URL
    pages_visited = 0
    stop = False

    while page_url and pages_visited < max_pages and not stop:
        log.info("Fetching listing page %d: %s", pages_visited + 1, page_url)
        try:
            soup = _get(page_url, session)
        except requests.RequestException as exc:
            log.error("Failed to fetch listing page %s: %s", page_url, exc)
            break

        items = _parse_listing(soup)
        if not items:
            log.warning("No items found on page %s; check selectors", page_url)
            break

        for item in items:
            speech_date = _parse_date(item["date_str"])
            if speech_date is None:
                log.debug("Skipping item with unparseable date: %r", item["date_str"])
                continue

            if since is not None and speech_date <= since:
                log.info("Reached cutoff date %s at speech dated %s; stopping", since, speech_date)
                stop = True
                break

            speaker, role, institution = _parse_description(item.get("description", ""))
            raw_text = _fetch_speech_text(item["url"], session, raw_dir)

            records.append(
                {
                    "speech_id": _make_speech_id(item["url"]),
                    "institution": institution or pd.NA,
                    "speaker": speaker or pd.NA,
                    "role": role or pd.NA,
                    "date": speech_date,
                    "title": item.get("title") or pd.NA,
                    "url": item["url"],
                    "source": _SOURCE,
                    "raw_text": raw_text or pd.NA,
                }
            )

        if not stop:
            page_url = _next_page_url(soup)
        pages_visited += 1

    if not records:
        log.warning("No speeches scraped — check selectors and network connectivity")
        return pd.DataFrame(columns=_EMPTY_COLS)

    return pd.DataFrame(records)[_EMPTY_COLS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Module entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    since_arg: date | None = None
    if len(sys.argv) > 1:
        try:
            since_arg = date.fromisoformat(sys.argv[1])
        except ValueError:
            print(f"Invalid date format: {sys.argv[1]!r} — expected YYYY-MM-DD")
            sys.exit(1)
    df = scrape_new_speeches(since=since_arg, max_pages=2)
    print(f"Scraped {len(df):,} speeches")
    if not df.empty:
        print(df[["date", "institution", "title"]].to_string())

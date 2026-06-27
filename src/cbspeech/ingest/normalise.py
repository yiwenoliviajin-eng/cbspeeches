# src/cbspeech/ingest/normalise.py
"""
Normalise raw speech DataFrames into two Parquet tables queryable via DuckDB.

Any source (``bis_extract``, ``cbs_dataset``, ``scrape``) produces a DataFrame
matching the *raw speeches schema* (columns: ``speech_id``, ``institution_code``,
``institution``, ``speaker``, ``role``, ``date``, ``title``, ``url``,
``source``, ``raw_text``).
This module enriches, deduplicates, and stores that data in two stable tables:

* ``data/speeches.parquet`` — one row per speech with computed metadata.
* ``data/sentences.parquet`` — one row per sentence with a stable ID and
  language tag.

The tables are designed to be queried with DuckDB; the helper ``query()``
registers them as SQL views automatically.

Usage::

    from cbspeech.ingest.bis_extract import load_bis_extract
    from cbspeech.ingest.normalise import normalise

    df = load_bis_extract(years=2025)
    speeches, sentences = normalise(df)

Run as a module to ingest a year and print a verification summary::

    python -m cbspeech.ingest.normalise 2025
"""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

DATA_DIR = Path("data")
SPEECHES_PARQUET = DATA_DIR / "speeches.parquet"
SENTENCES_PARQUET = DATA_DIR / "sentences.parquet"

# Minimum character length for an emitted sentence.
MIN_SENTENCE_CHARS = 20

# ---------------------------------------------------------------------------
# PyArrow schemas — downstream modules import and conform to these
# ---------------------------------------------------------------------------

SPEECHES_SCHEMA = pa.schema(
    [
        pa.field("speech_id", pa.string()),
        pa.field("institution_code", pa.string()),
        pa.field("institution", pa.string()),
        pa.field("speaker", pa.string()),
        pa.field("role", pa.string()),
        pa.field("date", pa.date32()),
        pa.field("title", pa.string()),
        pa.field("url", pa.string()),
        pa.field("source", pa.string()),
        pa.field("raw_text", pa.string()),
        pa.field("word_count", pa.int32()),
        pa.field("language", pa.string()),
    ]
)

SENTENCES_SCHEMA = pa.schema(
    [
        pa.field("sentence_id", pa.string()),
        pa.field("speech_id", pa.string()),
        pa.field("sentence_idx", pa.int32()),
        pa.field("sentence_text", pa.string()),
        pa.field("lang", pa.string()),
    ]
)

# ---------------------------------------------------------------------------
# Sentence splitter — regex constants
# ---------------------------------------------------------------------------

# Two negative lookbehinds guard against abbreviation false-positives:
#   (?<!\w\.\w.) — prevents splitting on 'e.g.', 'U.S.', 'p.m.' etc.
#   (?<![A-Z][a-z]\.) — prevents splitting on 'Mr.', 'Dr.', 'Jan.' etc.
# The positive lookbehind (?<=\.|\?|!) ensures we're after a terminal mark.
# The lookahead (?=[A-Z"']) requires the next sentence to start with a
# capital letter or opening quote.
_SENT_BOUNDARY = re.compile(
    r"(?<!\w\.\w.)"
    r"(?<![A-Z][a-z]\.)"
    r"(?<=\.|\?|!)"
    r"\s+"
    r"(?=[A-Z\"'])"
)

# Skip splits triggered by numbered-list markers.
_ENDS_WITH_LIST_MARKER = re.compile(r"\b\d+\.\s*$")

# "## Section" header lines — skip wherever they appear.
_SECTION_HEADER_PAT = re.compile(r"^##\s")

# Leading front-matter blocks: press-release dateline and bylines.
# Optional qualifier word(s) before the speech type handle compound forms such
# as "Keynote speech by…", "Opening remarks by…", "Annual keynote address by…".
_FRONT_MATTER_PAT = re.compile(
    r"^(?:"
    r"for\s+(?:immediate\s+)?release"
    r"|##\s"
    r"|(?:(?:keynote|opening|closing|welcoming?|introductory|prepared|annual)\s+)?"
    r"(?:remarks?|speech|address|statement|keynote|lecture)"
    r"\s+(?:by|of|to|at|for)\b"
    r")",
    re.IGNORECASE,
)

# In front-matter position, a block that does NOT end with terminal punctuation
# is almost certainly a header, title, institution, or venue line — not a sentence.
_ENDS_WITH_TERMINAL_PUNCT = re.compile(r"[.!?]\s*$")

# Footnote-reference blocks that open with "[n]" — skip the whole block.
_FOOTNOTE_BLOCK_PAT = re.compile(r"^\[\d+\]")

# Bare outline markers (the entire segment is just a marker).
_OUTLINE_MARKER_PAT = re.compile(r"^\s*(?:\d+\.|[ivxlcIVXLC]+\.|[a-zA-Z]\.|-)\s*$")

# Inline footnote numbers: digit(s) immediately after terminal punctuation,
# before a capital letter.  E.g. "…true.1 The footnote text…"
_INLINE_FOOTNOTE_PAT = re.compile(r"([.!?])\d{1,3}(\s+[A-Z])")

# Disclaimer sentence filter (more specific than a plain "views expressed" search
# to avoid false positives like "The views expressed by Professor X were compelling").
# Applied per-sentence AFTER splitting; never used to truncate the document.
_DISCLAIMER_SENT_PAT = re.compile(
    r"\bthe\s+views?\s+expressed\b.{0,80}\b(?:my\s+own|those\s+of)\b",
    re.IGNORECASE | re.DOTALL,
)

# Debris patterns applied at the sentence level after splitting.
# "[ ]" is a common rendering artifact from BIS HTML extraction.
_BRACKET_PLACEHOLDER = re.compile(r"\[\s*\]")
# Trailing footnote reference: ". [ ] 2" or ". 2" at the very end of a sentence.
_TRAILING_FOOTNOTE_REF = re.compile(r"([.!?])\s*(?:\[\s*\]\s*)?\d+\s*$")

# Module-level segment statistics — accumulated across split_sentences() calls,
# reset by callers (e.g. __main__) before a run to get per-run totals.
_SPLIT_STATS: dict[str, int] = {"dropped": 0, "total": 0}


# ---------------------------------------------------------------------------
# Sentence splitter — helpers and public function
# ---------------------------------------------------------------------------

def _split_block(block: str) -> list[str]:
    """Apply the sentence-boundary regex to a single normalised content block."""
    boundaries: list[int] = []
    for match in _SENT_BOUNDARY.finditer(block):
        punc_end = match.start() + 1
        if _ENDS_WITH_LIST_MARKER.search(block[:punc_end]):
            continue
        boundaries.append(match.end())

    if not boundaries:
        stripped = block.strip()
        return [stripped] if stripped else []

    starts = [0] + boundaries
    ends = boundaries + [len(block)]
    return [block[s:e].strip() for s, e in zip(starts, ends) if block[s:e].strip()]


def split_sentences(text: str) -> list[str]:
    """
    Split *text* into sentences in a structure-aware manner.

    Unlike the previous implementation, this does NOT flatten all whitespace
    upfront.  Preserving real newlines is essential: blank lines delimit
    paragraphs, and ``##`` markers delimit sections.

    Algorithm:
      1. Split on blank lines (``\\n\\n+``) to get paragraph blocks.
      2. Within each block, collect content lines and skip ``## Header`` lines.
      3. Drop leading *front-matter* blocks: press-release dateline
         (``For release…``), ``## Title`` header, and byline
         (``Remarks/Speech/Address by…``).  The first emitted sentence is
         always genuine body content.
      4. Strip inline footnote markers (digit immediately after terminal
         punctuation, e.g. ``.1 ``) before further processing.
      5. Skip ``[n] …`` footnote-reference blocks.
      6. Within each content block, apply ``_SENT_BOUNDARY`` to split sentences.
      7. Clean per-sentence inline debris: ``[ ]`` placeholders and trailing
         footnote-number tails (``" [ ] 2"`` or ``" 2"`` after terminal punct).
      8. Drop disclaimer sentences (``_DISCLAIMER_SENT_PAT``), bare outline
         markers, and segments shorter than ``MIN_SENTENCE_CHARS``.

    The disclaimer (``The views expressed…``) is NOT a document terminator —
    it is dropped only as an individual sentence.  All body text that follows
    it (footnotes may appear early via linearisation) is retained.

    Known residual limitation: when a footnote number appears between a body
    word and footnote text WITHOUT preceding terminal punctuation
    (e.g. ``…growth3 The footnote text…``), the inline-footnote heuristic
    will not fire and footnote text may bleed into the preceding sentence.
    Post-processing against a known disclaimer word-list is the recommended
    production remedy.

    Args:
        text: Full speech text (``raw_text``), with real newlines preserved.
              ``raw_text`` is never mutated; cleaning happens only during
              sentence construction.

    Returns:
        List of sentence strings, each at least ``MIN_SENTENCE_CHARS``
        characters long.
    """
    global _SPLIT_STATS  # noqa: PLW0603

    if not text or not text.strip():
        return []

    # 1. Split into paragraph blocks on one or more blank lines.
    raw_blocks = re.split(r"\n{2,}", text)

    in_front_matter = True
    content_blocks: list[str] = []

    for block in raw_blocks:
        stripped = block.strip()
        if not stripped:
            continue

        # 2. Collect non-header lines; skip "## " lines wherever they appear.
        content_lines: list[str] = []
        for line in stripped.splitlines():
            line = line.strip()
            if _SECTION_HEADER_PAT.match(line):
                continue
            content_lines.append(line)

        if not content_lines:
            continue

        block_text = " ".join(content_lines).strip()
        if not block_text:
            continue

        # 4. Strip inline footnote markers (digit after terminal punct, before capital).
        block_text = _INLINE_FOOTNOTE_PAT.sub(r"\1\2", block_text)

        # 3. Skip leading front-matter blocks.
        if in_front_matter and _FRONT_MATTER_PAT.match(block_text):
            continue
        # In front-matter position, a block with no terminal punctuation is a
        # header / title / institution / venue line, not a sentence.
        if in_front_matter and not _ENDS_WITH_TERMINAL_PUNCT.search(block_text):
            continue

        # 5. Skip footnote-reference blocks ("[n] ...").
        if _FOOTNOTE_BLOCK_PAT.match(block_text):
            continue

        in_front_matter = False
        content_blocks.append(block_text)

    # 6–8. Sentence-split each content block; clean and filter.
    sentences: list[str] = []
    dropped = 0

    for block in content_blocks:
        for sent in _split_block(block):
            # 7. Clean inline footnote debris at the sentence level.
            sent = _BRACKET_PLACEHOLDER.sub(" ", sent)
            sent = re.sub(r"\s+", " ", sent).strip()
            sent = _TRAILING_FOOTNOTE_REF.sub(r"\1", sent).strip()

            # 8. Drop disclaimer sentences, outline markers, and short fragments.
            if _DISCLAIMER_SENT_PAT.search(sent):
                dropped += 1
                continue
            if _OUTLINE_MARKER_PAT.match(sent):
                dropped += 1
                continue
            if len(sent) < MIN_SENTENCE_CHARS:
                dropped += 1
                continue
            sentences.append(sent)

    _SPLIT_STATS["dropped"] += dropped
    _SPLIT_STATS["total"] += dropped + len(sentences)

    if dropped:
        log.debug(
            "split_sentences: dropped %d short/marker segments (of %d candidates)",
            dropped,
            dropped + len(sentences),
        )

    return sentences


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

_EN_STOPS = frozenset(
    "the a an is are was were be been have has had do does did will would "
    "could should may might shall to of in for on with at by from as and "
    "or but not this that it we our they their its all also more which who "
    "about than when where how what".split()
)

_LANG_STOPS: dict[str, frozenset[str]] = {
    "de": frozenset("der die das und ist für ich sie mit von dem den ein eine zu auch"),
    "fr": frozenset("le la les de du des un une est et en au aux ce qui que"),
    "es": frozenset("el la los de un es en y que por con se su sus al del"),
    "it": frozenset("il la i le un una di da in e con per che si"),
    "pt": frozenset("o a os as um uma de da do em e com por que se"),
    "nl": frozenset("de het een in is van en dat voor met"),
}
_LANG_THRESHOLD = 0.04


def detect_language(text: str) -> str:
    """
    Heuristically detect the dominant language of *text*.

    Returns an ISO 639-1 code (``'en'``, ``'de'``, ``'fr'``, ``'es'``, …) or
    ``'und'`` (undetermined).

    Strategy:
      1. Script detection: CJK → ``'zh'``, Cyrillic → ``'ru'``, Arabic → ``'ar'``.
      2. English stop-word density ≥ 0.08 → ``'en'``.
      3. Language-specific stop-word density ≥ 0.04 → best match.
      4. ``'und'`` if undetermined.

    Args:
        text: Text to analyse.

    Returns:
        ISO 639-1 language code or ``'und'``.
    """
    if not text or len(text.strip()) < 10:
        return "und"

    sample = text[:2000]

    cjk = cyrillic = arabic = 0
    for ch in sample:
        try:
            name = unicodedata.name(ch, "")
        except ValueError:
            continue
        if "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name or "HANGUL" in name:
            cjk += 1
        elif "CYRILLIC" in name:
            cyrillic += 1
        elif "ARABIC" in name or "HEBREW" in name:
            arabic += 1

    n_chars = max(len(sample), 1)
    if cjk / n_chars > 0.08:
        return "zh"
    if cyrillic / n_chars > 0.08:
        return "ru"
    if arabic / n_chars > 0.08:
        return "ar"

    tokens = re.findall(r"\b[a-z]{2,}\b", sample.lower())
    if not tokens:
        return "und"

    n_tok = len(tokens)
    en_ratio = sum(1 for t in tokens if t in _EN_STOPS) / n_tok
    if en_ratio >= 0.08:
        return "en"

    scores = {
        lang: sum(1 for t in tokens if t in stops) / n_tok
        for lang, stops in _LANG_STOPS.items()
    }
    best_lang, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score >= _LANG_THRESHOLD:
        return best_lang

    return "und"


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

_SOURCE_PRIORITY: dict[str, int] = {"bis_extract": 0, "scrape": 1, "cbs_dataset": 2}


def _dedup_speeches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove near-duplicate speeches using a (institution, date, title) key.

    The institution key prefers ``institution_code`` (stable, controlled
    vocabulary) when present; falls back to the raw ``institution`` string.

    When duplicates are found, keep the row from the highest-priority source
    (``bis_extract`` > ``scrape`` > ``cbs_dataset``).

    Args:
        df: Combined speeches DataFrame (may mix sources).

    Returns:
        Deduplicated DataFrame.
    """
    df = df.copy()
    df["_priority"] = df["source"].map(_SOURCE_PRIORITY).fillna(99).astype(int)
    df["_title_key"] = df["title"].fillna("").str.strip().str[:80].str.lower()

    if "institution_code" in df.columns:
        inst_key = df["institution_code"].where(
            df["institution_code"].notna() & (df["institution_code"] != ""),
            other=df["institution"].fillna(""),
        )
    else:
        inst_key = df["institution"].fillna("")

    df["_dedup_key"] = (
        inst_key.fillna("").str.strip().str.lower()
        + "|"
        + df["date"].astype(str)
        + "|"
        + df["_title_key"]
    )

    before = len(df)
    df = (
        df.sort_values("_priority")
        .drop_duplicates(subset="_dedup_key", keep="first")
        .drop(columns=["_priority", "_title_key", "_dedup_key"])
    )
    removed = before - len(df)
    if removed:
        log.info("Deduplication removed %d duplicate speeches", removed)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------

def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add computed columns ``word_count`` and ``language`` to the speeches table."""
    df = df.copy()
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    df["word_count"] = df["raw_text"].str.split().str.len().fillna(0).astype("int32")
    df["language"] = df["raw_text"].apply(detect_language)
    return df


# ---------------------------------------------------------------------------
# Sentence table construction
# ---------------------------------------------------------------------------

def _make_sentence_id(speech_id: str, idx: int) -> str:
    """Stable 32-char hex SHA-256 ID: hash of ``speech_id|idx:08d``."""
    key = f"{speech_id}|{idx:08d}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _build_sentences(speeches: pd.DataFrame) -> pd.DataFrame:
    """
    Segment each speech into sentences and return the sentences table.

    The ``lang`` column is inherited from the parent speech (more reliable
    than per-sentence detection on short strings, and much faster at corpus
    scale).

    Args:
        speeches: Enriched speeches DataFrame (must have ``speech_id``,
                  ``raw_text``, and ``language``).

    Returns:
        DataFrame conforming to ``SENTENCES_SCHEMA``.
    """
    rows: list[dict] = []
    for row in speeches.itertuples(index=False):
        text: str = row.raw_text or ""
        speech_id: str = row.speech_id
        lang: str = getattr(row, "language", "und") or "und"

        for idx, sent in enumerate(split_sentences(text)):
            rows.append(
                {
                    "sentence_id": _make_sentence_id(speech_id, idx),
                    "speech_id": speech_id,
                    "sentence_idx": idx,
                    "sentence_text": sent,
                    "lang": lang,
                }
            )

    if not rows:
        return pd.DataFrame(columns=[f.name for f in SENTENCES_SCHEMA])

    df = pd.DataFrame(rows)
    df["sentence_idx"] = df["sentence_idx"].astype("int32")
    return df


# ---------------------------------------------------------------------------
# Parquet I/O helpers
# ---------------------------------------------------------------------------

def _read_parquet_safe(path: Path, schema: pa.Schema) -> pd.DataFrame:
    """Read *path* if it exists; return an empty DataFrame otherwise."""
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=[f.name for f in schema])


def _write_parquet(df: pd.DataFrame, path: Path, schema: pa.Schema) -> None:
    """Write *df* to *path* as Parquet, casting to *schema* types."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, schema=schema, safe=False, preserve_index=False)
    pq.write_table(table, path, compression="snappy")
    log.info("Wrote %d rows -> %s", len(df), path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def normalise(
    df: pd.DataFrame,
    speeches_out: Path = SPEECHES_PARQUET,
    sentences_out: Path = SENTENCES_PARQUET,
    deduplicate: bool = True,
    append: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Normalise a raw speeches DataFrame and write/merge into Parquet tables.

    When *append* is ``True`` (default), new data is merged with any existing
    Parquet files: the combined set is deduplicated, sentences are generated
    only for *new* speech IDs, and both tables are written back atomically.

    When *append* is ``False``, existing Parquet files are ignored and
    overwritten.

    Args:
        df: Input DataFrame from any ingest source.  Required columns:
            ``speech_id``, ``institution_code``, ``institution``, ``speaker``,
            ``role``, ``date``, ``title``, ``url``, ``source``, ``raw_text``.
            Sources that do not populate ``institution_code`` will have it
            filled with ``NA``.
        speeches_out: Destination Parquet path for the speeches table.
        sentences_out: Destination Parquet path for the sentences table.
        deduplicate: Deduplicate on (institution_code or institution, date,
                     title[:80]).
        append: Merge with existing Parquet data rather than overwriting.

    Returns:
        Tuple of ``(speeches_df, sentences_df)`` — the complete tables as
        written to disk.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing_speeches = (
        _read_parquet_safe(speeches_out, SPEECHES_SCHEMA) if append else
        pd.DataFrame(columns=[f.name for f in SPEECHES_SCHEMA])
    )
    existing_sentences = (
        _read_parquet_safe(sentences_out, SENTENCES_SCHEMA) if append else
        pd.DataFrame(columns=[f.name for f in SENTENCES_SCHEMA])
    )

    # Backfill institution_code if absent in legacy Parquet data.
    if "institution_code" not in existing_speeches.columns:
        existing_speeches["institution_code"] = pd.NA

    log.info(
        "Existing: %d speeches, %d sentences",
        len(existing_speeches),
        len(existing_sentences),
    )

    enriched = _enrich(df)

    # Ensure institution_code column exists even for sources that don't supply it.
    if "institution_code" not in enriched.columns:
        enriched["institution_code"] = pd.NA

    combined_speeches = pd.concat([existing_speeches, enriched], ignore_index=True)
    if deduplicate:
        combined_speeches = _dedup_speeches(combined_speeches)

    existing_ids: set[str] = (
        set(existing_speeches["speech_id"]) if not existing_speeches.empty else set()
    )
    new_speeches = combined_speeches[~combined_speeches["speech_id"].isin(existing_ids)]
    log.info("%d new speeches to sentence-segment", len(new_speeches))

    new_sentences = _build_sentences(new_speeches)

    kept_ids = set(combined_speeches["speech_id"])
    cleaned_existing = (
        existing_sentences[existing_sentences["speech_id"].isin(kept_ids)]
        if not existing_sentences.empty
        else existing_sentences
    )

    combined_sentences = pd.concat([cleaned_existing, new_sentences], ignore_index=True)
    combined_sentences = combined_sentences.drop_duplicates(subset="sentence_id", keep="first")

    _write_parquet(combined_speeches, speeches_out, SPEECHES_SCHEMA)
    _write_parquet(combined_sentences, sentences_out, SENTENCES_SCHEMA)

    return combined_speeches, combined_sentences


def query(sql: str) -> pd.DataFrame:
    """
    Run a DuckDB SQL query over the Parquet tables.

    Registers ``speeches`` and ``sentences`` as views automatically.

    Args:
        sql: SQL query string.

    Returns:
        Query result as a ``pandas.DataFrame``.

    Example::

        from cbspeech.ingest.normalise import query
        query(
            "SELECT institution_code, COUNT(*) AS n "
            "FROM speeches GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
        )
    """
    conn = duckdb.connect()
    if SPEECHES_PARQUET.exists():
        conn.execute(
            f"CREATE VIEW speeches AS SELECT * FROM read_parquet('{SPEECHES_PARQUET}')"
        )
    if SENTENCES_PARQUET.exists():
        conn.execute(
            f"CREATE VIEW sentences AS SELECT * FROM read_parquet('{SENTENCES_PARQUET}')"
        )
    return conn.execute(sql).df()


# ---------------------------------------------------------------------------
# Module entry point — verification harness
# ---------------------------------------------------------------------------

# Regex for extracting affiliation from the byline head of uncoded speeches.
_AFFILIATION_RE = re.compile(
    r"(?:Governor|Deputy Governor|President"
    r"|Chair(?:man|woman|person)?"
    r"|Member of the (?:Executive |Governing )?Board"
    r"|Executive Director|Board member|Director[- ]General)"
    r" of (?:the )?([A-Z][^,.;\n(]{2,55})"
)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from cbspeech.ingest.bis_extract import load_bis_extract
    from cbspeech.institutions import GROUP, V1_SCOPE

    year_arg: int = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    log.info("Ingesting BIS extract for year %d", year_arg)

    # Reset stats so the counts below reflect only this run.
    _SPLIT_STATS["dropped"] = 0
    _SPLIT_STATS["total"] = 0

    raw = load_bis_extract(years=year_arg)
    speeches, sentences = normalise(raw)

    print(f"\nspeeches : {len(speeches):,} rows")
    print(f"sentences: {len(sentences):,} rows")

    # --- institution_code distribution + uncoded count ---
    print("\nSpeeches by institution_code:")
    if "institution_code" in speeches.columns:
        counts = (
            speeches["institution_code"]
            .fillna("(uncoded)")
            .value_counts(dropna=False)
            .rename_axis("institution_code")
            .reset_index(name="n")
        )
        print(counts.to_string(index=False))
        uncoded = int(
            speeches["institution_code"].isna().sum()
            + (speeches["institution_code"] == "").sum()
        )
        print(f"  -> {uncoded:,} uncoded (None or empty)")
    else:
        print("  institution_code column not present")

    # --- GROUP rollup (euro-area NCBs aggregate under "ECB") ---
    print("\nSpeeches by group (GROUP rollup):")
    group_counts = (
        speeches["institution_code"]
        .map(GROUP)
        .fillna("(uncoded)")
        .value_counts(dropna=False)
        .rename_axis("group")
        .reset_index(name="n")
    )
    print(group_counts.to_string(index=False))

    # --- In-scope total ---
    in_scope_n = int(speeches["institution_code"].isin(V1_SCOPE).sum())
    print(f"\nIn-scope speeches (V1_SCOPE): {in_scope_n:,} / {len(speeches):,}")

    # --- RETENTION check ---
    print("\nRETENTION check (kept sentence chars / raw_text chars):")
    sent_chars = (
        sentences.assign(char_len=sentences["sentence_text"].str.len())
        .groupby("speech_id")["char_len"]
        .sum()
        .rename("kept_chars")
    )
    ret = speeches[["speech_id", "raw_text"]].copy()
    ret["raw_chars"] = ret["raw_text"].str.len().fillna(0).astype(int)
    ret = ret.merge(sent_chars, on="speech_id", how="left")
    ret["kept_chars"] = ret["kept_chars"].fillna(0).astype(int)
    ret["ratio"] = ret["kept_chars"] / ret["raw_chars"].clip(lower=1)

    p5 = ret["ratio"].quantile(0.05)
    low_ret = int((ret["ratio"] < 0.4).sum())
    zero_sents = int((ret["kept_chars"] == 0).sum())
    print(f"  5th-percentile retention ratio : {p5:.3f}")
    print(f"  Speeches with ratio < 0.40     : {low_ret}")
    print(f"  Speeches with 0 sentences      : {zero_sents}  (target: 0)")

    # --- First ~30 sentences from each of the first 2 speeches ---
    first_ids = speeches["speech_id"].head(2).tolist()
    for i, sid in enumerate(first_ids, 1):
        row = speeches[speeches["speech_id"] == sid].iloc[0]
        title_str = str(row.get("title", sid) or sid)[:80]
        print(f"\n--- Speech {i}: {title_str} ---")
        subset = sentences[sentences["speech_id"] == sid].head(30)
        if subset.empty:
            print("  (no sentences — speech may have been in existing Parquet)")
        for _, srow in subset.iterrows():
            print(f"  [{srow['sentence_idx']:3d}] {str(srow['sentence_text'])[:120]}")

    # --- Segments dropped below MIN_SENTENCE_CHARS ---
    dropped_n = _SPLIT_STATS["dropped"]
    total_n = _SPLIT_STATS["total"]
    if total_n:
        pct = 100 * dropped_n / total_n
        print(
            f"\nSegments dropped below MIN_SENTENCE_CHARS={MIN_SENTENCE_CHARS}: "
            f"{dropped_n:,}/{total_n:,} ({pct:.1f}%)"
        )
    else:
        print(
            "\nNo segments split this run "
            "(all speeches already existed in Parquet; re-run with append=False to refresh)"
        )

    # --- UNCODED RESIDUAL: top 20 affiliations still missing from vocabulary ---
    print("\nUNCODED RESIDUAL — top 20 affiliation fragments (for vocabulary expansion):")
    uncoded_mask = speeches["institution_code"].isna() | (speeches["institution_code"] == "")
    uncoded_df = speeches[uncoded_mask]

    def _extract_affiliation(raw: str | None) -> str | None:
        if not raw:
            return None
        m = _AFFILIATION_RE.search(raw[:500])
        return m.group(1).strip() if m else None

    affil_counts = (
        uncoded_df["raw_text"]
        .apply(_extract_affiliation)
        .dropna()
        .value_counts()
        .head(20)
    )
    if affil_counts.empty:
        print("  (none found — all uncoded speeches lack a recognised byline pattern)")
    else:
        print(affil_counts.to_string())

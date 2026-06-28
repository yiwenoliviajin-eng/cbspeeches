"""
Sentence embeddings for the cbspeech indicator pipeline.

Loads the sentences table, filters to scope (default: V1_SCOPE, English),
embeds with sentence-transformers, and writes to a LanceDB vector store keyed
on sentence_id. Idempotent: sentence_ids already in the store are skipped.

Install extras before use::

    pip install -e ".[embed]"

Run as a module::

    python -m cbspeech.embed --indicator config/indicators/hawk_dove.yaml
    python -m cbspeech.embed --indicator config/indicators/hawk_dove.yaml --full-corpus
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd
import yaml

log = logging.getLogger(__name__)

_LANG_ALL = "*"  # sentinel: skip language filter entirely


def _select_device() -> str:
    """Return 'cuda', 'mps', or 'cpu' — whichever is available first."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def embed_sentences(
    cfg: dict,
    sentences_path: Path = Path("data/sentences.parquet"),
    *,
    scope: frozenset[str] | None = None,
    filter_lang: str | None = None,
) -> None:
    """
    Embed in-scope sentences and write to the configured LanceDB vector store.

    Args:
        cfg: Parsed YAML indicator config.
        sentences_path: Path to the sentences Parquet table.
        scope: Set of institution_codes to include.  Defaults to V1_SCOPE when None.
        filter_lang: ISO 639-1 language tag to keep, or ``_LANG_ALL`` ('*') to skip
                     the language filter.  Defaults to cfg['embed']['filter_lang'] when None.
    """
    import lancedb
    from sentence_transformers import SentenceTransformer

    from cbspeech.ingest.normalise import SPEECHES_PARQUET
    from cbspeech.institutions import V1_SCOPE

    embed_cfg: dict = cfg["embed"]
    model_name: str = embed_cfg.get("model", "all-MiniLM-L6-v2")
    store_path: str = cfg["paths"]["embeddings"]
    table_name: str = embed_cfg.get("table", "sentences")
    lang: str = filter_lang if filter_lang is not None else embed_cfg.get("filter_lang", "en")
    eff_scope: frozenset[str] = scope if scope is not None else V1_SCOPE

    if not sentences_path.exists():
        raise FileNotFoundError(f"Sentences table not found: {sentences_path}")

    sents = pd.read_parquet(sentences_path)

    # Join institution_code from the speeches table (not in SENTENCES_SCHEMA).
    if SPEECHES_PARQUET.exists():
        speeches = pd.read_parquet(
            SPEECHES_PARQUET, columns=["speech_id", "institution_code"]
        )
        sents = sents.merge(speeches, on="speech_id", how="left")
    else:
        sents["institution_code"] = pd.NA

    in_scope = sents["institution_code"].isin(eff_scope)
    in_lang = sents["lang"] == lang if lang != _LANG_ALL else pd.Series(True, index=sents.index)
    filtered = sents[in_scope & in_lang].copy()

    log.info(
        "embed: %d / %d sentences pass scope + lang filter (%d banks, lang=%s)",
        len(filtered),
        len(sents),
        len(eff_scope),
        lang,
    )

    if filtered.empty:
        log.warning("No sentences to embed after scope / language filter.")
        return

    db = lancedb.connect(store_path)
    existing_ids: set[str] = set()
    if table_name in db.table_names():
        tbl = db.open_table(table_name)
        existing_ids = set(tbl.to_pandas()["sentence_id"].tolist())
        log.info("Vector store: %d rows already embedded; will skip them.", len(existing_ids))

    to_embed = filtered[~filtered["sentence_id"].isin(existing_ids)]
    if to_embed.empty:
        log.info("All %d in-scope sentences are already embedded.", len(filtered))
        return

    log.info("Embedding %d new sentences with %s …", len(to_embed), model_name)
    device = _select_device()
    log.info("Device: %s", device)

    model = SentenceTransformer(model_name, device=device)
    texts = to_embed["sentence_text"].tolist()
    vectors = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )

    records = [
        {
            "sentence_id": row.sentence_id,
            "speech_id": row.speech_id,
            "institution_code": (
                str(row.institution_code) if pd.notna(row.institution_code) else ""
            ),
            "lang": row.lang,
            "vector": vec.tolist(),
        }
        for row, vec in zip(to_embed.itertuples(index=False), vectors)
    ]

    if table_name in db.table_names():
        db.open_table(table_name).add(records)
    else:
        db.create_table(table_name, data=records)

    log.info("Wrote %d embeddings -> %s [table=%s]", len(records), store_path, table_name)


def _load_cfg(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Embed in-scope sentences into a LanceDB vector store."
    )
    parser.add_argument("--indicator", default="config/indicators/hawk_dove.yaml")
    parser.add_argument(
        "--full-corpus",
        action="store_true",
        help=(
            "Embed ALL sentences regardless of scope / language "
            "(enables the full-corpus semantic-search demo). "
            "Default: V1_SCOPE + English only."
        ),
    )
    args = parser.parse_args(argv)
    cfg = _load_cfg(Path(args.indicator))

    if args.full_corpus:
        from cbspeech.ingest.normalise import SPEECHES_PARQUET

        all_scope: frozenset[str] | None = None
        if SPEECHES_PARQUET.exists():
            all_codes = (
                pd.read_parquet(SPEECHES_PARQUET, columns=["institution_code"])
                ["institution_code"].dropna().unique().tolist()
            )
            all_scope = frozenset(all_codes)
        embed_sentences(cfg, scope=all_scope, filter_lang=_LANG_ALL)
    else:
        embed_sentences(cfg)


if __name__ == "__main__":
    main()

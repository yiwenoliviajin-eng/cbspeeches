# Central bank communication indicator factory

A config-driven pipeline that turns the BIS central bank speeches corpus (~20k speeches since 1996) into quantitative, validated time series. Ask the corpus a question, get a time series.

Status: phase 0 complete — ingest run and verified, SCHEMA frozen, both de-risking gates passed \
Scope (v1): G10 central banks + SNB (euro-area NCBs grouped to ECB) \
Capstone: Nexademy (Zürich) — solo, part-time

## Current state

Phase 0 is built and verified end to end on a one-year sample. The ingest layer (`src/cbspeech/ingest/`) runs against the confirmed BIS annual-ZIP path and produces the two-table SCHEMA (`speeches`, `sentences`), now frozen. On the 2025 sample that is 741 speeches and 81,113 sentences, with institution coding via `institutions.py` (47 banks, euro-area NCBs grouped to ECB), structure-aware sentence segmentation, and a logged, configurable sub-20-character floor. Tests pass (`tests/test_ingest.py`). The dead gingado speeches-loader path was removed; the annual ZIP is the route.

Both de-risking gates are cleared. The data spike (`scripts/spike_data.py`) confirmed the ZIP structure and segmentation. The labelling spike (`scripts/spike_label.py`) calibrated the hawk/dove rubric (`prompts/hawk_dove_labelling.md`, frozen) against the Trillion Dollar Words held-out test split: Claude Sonnet reaches ~69% agreement once off-topic sentences the relevance gate would filter are set aside (62% raw), at the published RoBERTa-large benchmark; Haiku ~63% but over-fires the irrelevant label. Teacher labelling will run on Sonnet; the corpus is scored by the fine-tuned student, not the LLM.

## Next up

Build the modelling layer (Claude Code "Prompt 2"): sentence embeddings (`embed.py`), label a stratified training sample with the frozen rubric on Sonnet (`label.py`), fine-tune the DistilRoBERTa student plus a TF-IDF/logreg baseline (`train.py`), and score the corpus (`score.py`). Conform to the frozen SCHEMA (carry `institution_code` through), filter the costly steps to the v1 scope and aggregate by institution group, and let the relevance gate handle irrelevant so the stance scorer stays a clean three-class problem. The indicator config (`config/indicators/hawk_dove.yaml`, specified in DESIGN.md) is not yet instantiated as a file — create it as part of this layer.

Then "Prompt 3": per-bank monthly aggregation (`aggregate.py`), validation against `WS_CBPOL` policy rates by lead–lag (`validate.py`), and the Dash app with provenance drill-down. After the sample pipeline passes: a full-corpus overnight run, the Colab fine-tuning pass, and a Hugging Face Spaces demo.

Presentation content (slide-by-slide narrative with talk track) is drafted in `presentation/talk.md`, to be extended as pipeline results land.

## What this is

The proof of concept is a hawk/dove monetary-policy stance index; indicator #2 is a financial-stability concern index, validated against market stress. The real deliverable is the factory — a shared corpus-plus-embeddings foundation on which new indicators are cheap to mint (a config plus a re-score, no new code); the backlog includes topic-attention shares, hedging and uncertainty language, and forward-guidance strength. The risk discipline — validation harnesses, human-audited gold sets, provenance drill-down, drift monitoring — is what distinguishes this from an economist's version of the same idea.

## Architecture

Five layers, each reused by the next:

- Corpus — the BIS speeches extract, normalised into the `speeches` and `sentences` tables.
- Representation — sentence embeddings, computed once and reused across indicators.
- Indicator framework — a YAML config plus a seed label set defines a relevance filter, a stance scorer, an aggregation, and its validation.
- Validation harness — a human-audited gold slice plus an external correlate.
- Delivery — a Dash app and an API, with provenance drill-down as the trust feature.

## Data sources

- BIS speeches extract (primary) — `speeches.zip` (full corpus, ~120 MB) and `speeches_YYYY.zip` (annual) from bis.org/cbspeeches; the gingado library is an optional convenience loader (currently unverified).
- CBS Dataset (bootstrap) — Romelli et al., cbspeeches.com: ~35k speeches, 131 central banks, 1986–2023, CSV plus codebook.
- Hawk/dove seed and benchmark — Trillion Dollar Words (`gtfintechlab/fomc_communication` on Hugging Face): FOMC sentences labelled hawkish / dovish / neutral. The dataset's label order is 0 = dovish, 1 = hawkish, 2 = neutral, versus the project's [dovish, neutral, hawkish] — remap on load. Related prior art: gtfintechlab's WorldCentralBanks (per-bank stance models including the ECB) — a benchmark to position against and a possible source of non-Fed gold sets; note their per-bank label orderings are inconsistent.
- Validation correlates — BIS policy rates via the SDMX dataflow `WS_CBPOL` (daily `WS_CBPOL_D`), and ECB `CISS` for the financial-stability indicator, both retrievable through gingado's `load_SDMX_data`.

## Layout

```
src/cbspeech/
  institutions.py   institution coding (47 banks; euro-area NCBs -> ECB)
  ingest/           bis_extract.py, cbs_dataset.py, scrape.py, normalise.py
prompts/            hawk_dove_labelling.md   (frozen labelling rubric)
scripts/            spike_data.py, spike_label.py   (de-risking harnesses)
tests/              test_ingest.py
presentation/       talk.md   (slide content + talk track)
data/               speeches.parquet, sentences.parquet   (generated)
```

Configs for individual indicators, the validation harness, and the delivery app follow the five-layer design and are added as each layer is built.

## Getting started

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The de-risking spikes are `scripts/spike_data.py` (ingest) and `scripts/spike_label.py` (labelling); both gates have passed. The next build step is the modelling layer — see Next up.

## Compute

Work that scales with the corpus (embeddings, full-corpus scoring) runs locally; the GPU step — fine-tuning a DistilRoBERTa-class classifier — goes to free Colab; LLM labelling is API-based on a small sample only. Development is laptop-first on a 1–5% sample; the full corpus runs overnight on a dedicated CPU-only box, or potentially on the laptop if its MPS backend proves faster for the heavy batches.

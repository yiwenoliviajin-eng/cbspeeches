# Repo skeleton: cb-speech-indicators

Date: 11 June 2026\
Status: kickstart scaffold — stubs plus fixed contracts\
Purpose: hand the tree + schema + prompt to a cheaper model (Haiku/Sonnet) to flesh out the `.py` stubs; written files below are ready to use as-is.

## Directory layout

```
cb-speech-indicators/
├── README.md                      # re-onboarding aid: Current state / Next up at top
├── requirements.txt
├── Makefile                       # setup / ingest / embed / label / train / score / aggregate / validate / serve
├── .gitignore                     # ignores data/ and models/
├── config/
│   └── indicators/
│       ├── _schema.md             # the indicator contract (what a YAML must define)
│       ├── hawk_dove.yaml         # indicator #1 (TDW-seeded)
│       └── fin_stability.yaml     # indicator #2 (stub)
├── prompts/
│   └── hawk_dove_labelling.md     # LLM labelling prompt for cross-bank extension
├── data/                          # gitignored — parquet/duckdb land here
│   └── .gitkeep
├── models/                        # gitignored — fine-tuned classifier weights
│   └── .gitkeep
├── src/
│   └── cbspeech/
│       ├── __init__.py
│       ├── ingest/
│       │   ├── bis_extract.py     # primary: official BIS full-text extract via gingado
│       │   ├── cbs_dataset.py     # alt bootstrap: CBS dataset CSV (Romelli et al.)
│       │   ├── scrape.py          # freshness top-up: incremental scrape of new speeches
│       │   └── normalise.py       # -> speeches table + sentences table (lang-tagged)
│       ├── embed.py               # sentence embeddings (MiniLM/bge-small, CPU) -> vector store
│       ├── label.py               # LLM-label a stratified sample of paragraphs
│       ├── train.py               # fine-tune DistilRoBERTa (+ TF-IDF/logreg baseline)
│       ├── score.py               # score full corpus with the trained classifier
│       ├── aggregate.py           # -> per-bank monthly series
│       ├── validate.py            # gold-slice metrics + external correlate
│       └── indicators.py          # load a YAML, run the pipeline end-to-end
├── app/
│   └── dashboard.py               # Dash app + provenance drill-down
├── notebooks/
│   └── 01_data_spike.ipynb        # compare BIS extract vs CBS dataset; inspect metadata
└── tests/
    └── test_smoke.py
```

## README.md

```markdown
# cb-speech-indicators

An indicator factory for central bank communication: ingest the BIS central
bank speeches corpus, then mint validated time series from it. Hawk/dove stance
is the proof of concept; the framework makes further indicators cheap.

## Current state

Scaffold only. No pipeline stages implemented yet.

## Next up

Data spike — run `notebooks/01_data_spike.ipynb` to compare the official BIS
full-text extract against the CBS dataset, choose the bootstrap, and confirm the
metadata fields (institution, speaker, role, date).

## Quickstart

    make setup        # venv + install
    make ingest       # bootstrap corpus -> data/speeches.parquet + data/sentences.parquet
    make embed        # sentence embeddings -> data/vectors/
    make label        # LLM-label a sample -> data/labels/
    make train        # fine-tune classifier (Colab for the GPU step) -> models/
    make score        # score full corpus -> data/scores.parquet
    make aggregate    # per-bank monthly series -> data/indicators/
    make validate     # metrics + external correlate -> reports/
    make serve        # Dash app on :8050

## Data sources

- Official: BIS pre-compiled full-text extract, 1996–present (annual ZIPs or the
  gingado library). See https://www.bis.org/cbspeeches/download.htm for the exact
  programmatic call. Non-commercial use.
- Alternative bootstrap: CBS Dataset (Romelli et al.), ~35k speeches, 131 banks,
  1986–2023, CSV + codebook. https://cbspeeches.com
- Freshness: incremental scrape of new speeches from bis.org/cbspeeches.
- Hawk/dove seed + benchmark: Trillion Dollar Words (Shah et al., ACL 2023),
  FOMC sentences labelled hawkish/dovish/neutral. HF: gtfintechlab/fomc_communication

## Scope (v1)

G10 + SNB. Expansion to smaller central banks is config + re-score, no new code.

## Indicators

- `hawk_dove` — monetary-policy stance, per bank, monthly. Validated lead–lag
  against BIS policy rates; benchmarked against the TDW test split.
- `fin_stability` — macroprudential concern in communication. Validated against
  market stress measures (credit spreads, CISS/VIX) and known episodes.
```

## requirements.txt

```
# data
duckdb
pandas
pyarrow
gingado            # BIS official speeches extract
# scraping (freshness path)
requests
beautifulsoup4
pymupdf
# embeddings + vector store
sentence-transformers
torch              # CPU build on the server; Colab GPU for training only
lancedb            # file-based vector store (or faiss-cpu)
# modelling
scikit-learn       # baseline + metrics
transformers
datasets
accelerate
# labelling
anthropic
# config + app
pyyaml
dash
plotly
# dev
pytest
ruff
```

## Makefile

```makefile
PY := .venv/bin/python

setup:
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -r requirements.txt

ingest:
	$(PY) -m cbspeech.ingest.bis_extract && $(PY) -m cbspeech.ingest.normalise

embed:
	$(PY) -m cbspeech.embed

label:
	$(PY) -m cbspeech.label --indicator config/indicators/hawk_dove.yaml

train:
	$(PY) -m cbspeech.train --indicator config/indicators/hawk_dove.yaml

score:
	$(PY) -m cbspeech.score --indicator config/indicators/hawk_dove.yaml

aggregate:
	$(PY) -m cbspeech.aggregate --indicator config/indicators/hawk_dove.yaml

validate:
	$(PY) -m cbspeech.validate --indicator config/indicators/hawk_dove.yaml

serve:
	$(PY) app/dashboard.py

test:
	$(PY) -m pytest -q

.PHONY: setup ingest embed label train score aggregate validate serve test
```

## config/indicators/_schema.md

```markdown
# Indicator contract

An indicator is one YAML file plus a seed label set. The framework reads this and
runs filter -> score -> aggregate -> validate. Adding an indicator means adding a
file here, not writing pipeline code.

Required keys:

- `name` — short identifier, used for output paths.
- `description` — one line.
- `relevance` — how to select relevant sentences before scoring.
  - `method`: `keywords` | `embedding_query` | `classifier`
  - `params`: method-specific (keyword list, query text, or model ref).
- `label_schema` — ordered list of class names (e.g. dovish, neutral, hawkish).
- `seed` — path or HF id of labelled seed data; may be null for LLM-only.
- `scorer` — how the full corpus is scored.
  - `backend`: `finetuned` | `llm`
  - `model`: model id (HF checkpoint, or Anthropic model for `llm`)
  - `fallback`: optional secondary backend
- `aggregation` — `unit` (e.g. bank-month) and `method` (e.g. net_stance).
- `validation` — `correlate` (external series) and `method` (e.g. lead_lag),
  plus optional `benchmark` (held-out labelled split).
```

## config/indicators/hawk_dove.yaml

```yaml
name: hawk_dove
description: Monetary-policy stance (hawkish/dovish) per central bank, monthly.

relevance:
  method: classifier          # a relevant/irrelevant gate; keyword filter is the cheap fallback
  params:
    fallback_keywords: [inflation, rate, policy, tightening, accommodation, employment, outlook]

label_schema: [dovish, neutral, hawkish]   # order matches TDW: 0=dovish, 1=hawkish, 2=neutral -> remap on load

seed:
  source: hf
  id: gtfintechlab/fomc_communication       # Trillion Dollar Words; Fed-only anchor
  note: extend cross-bank via LLM labelling using prompts/hawk_dove_labelling.md (label on claude-sonnet-4-6 — the spike showed Haiku over-fires 'irrelevant'; the sample is bounded, ~10s of $ at most)

scorer:
  backend: finetuned
  model: distilroberta-base                  # fine-tuned on seed + LLM-labelled cross-bank sample
  fallback:
    backend: llm
    model: claude-sonnet-4-6                  # quality over Haiku; the LLM path is the bounded labelling step + contingency-scale scoring only — the fine-tuned student scores the full corpus

aggregation:
  unit: bank_month
  method: net_stance                          # (hawkish - dovish) / relevant_sentences

validation:
  correlate:
    series: bis_policy_rates                  # data.bis.org SDMX
    method: lead_lag                          # does rising hawkishness precede hikes?
  benchmark:
    split: tdw_test                           # match/beat published TDW numbers on the Fed slice
```

## config/indicators/fin_stability.yaml

```yaml
name: fin_stability
description: Macroprudential / financial-stability concern in communication. (STUB)

# TODO: relevance filter for stability language (systemic risk, leverage, buffers,
# property prices, NBFI); LLM-label a seed; validate against credit spreads / CISS
# and known episodes (e.g. March 2023). Built through the same framework as hawk_dove.
```

## prompts/hawk_dove_labelling.md

```markdown
# Hawk/dove sentence-labelling prompt

Used to label a sampled set of sentences for cross-bank extension beyond the Fed
seed. Output is consumed by `cbspeech.label`. Keep deterministic (temperature 0).

## System

You are an expert in monetary-policy communication. You classify single sentences
from central bank speeches by the policy stance they express. You judge stance on
its own terms, not as positive/negative sentiment: "rising" is hawkish with
inflation but dovish with unemployment.

Labels:

- `hawkish` — expresses or implies a preference for tighter policy: concern about
  inflation/overheating, leaning toward hikes, restraint, or removing accommodation.
- `dovish` — expresses or implies a preference for looser policy: concern about
  growth/employment/downside risk, leaning toward cuts or added accommodation.
- `neutral` — on-topic monetary-policy or economic assessment with no directional
  lean: balanced, explicitly data-dependent, or purely descriptive of current policy.
- `irrelevant` — not about monetary-policy stance at all: pleasantries, biography,
  institutional history, payments/supervision topics that do not bear on rates.

Rules:

- Judge each sentence in isolation; do not infer from surrounding text.
- Conditional or forward-guidance statements take the lean of their condition
  ("if inflation persists, further tightening may be warranted" -> hawkish).
- Historical or descriptive statements are usually `neutral` or `irrelevant`.
- When genuinely balanced or unclear between hawkish and dovish, use `neutral`.

Output: a JSON array, one object per input sentence, and nothing else — no prose,
no markdown fences. Each object:

    {"id": <int>, "label": "<hawkish|dovish|neutral|irrelevant>", "confidence": <0-1>, "rationale": "<=15 words"}

## Few-shot

Input:
1. We judge that further withdrawal of monetary accommodation will be needed to return inflation to target.
2. The committee stands ready to ease policy should the labour market weaken materially.
3. Our current assessment is that the present stance remains appropriate, and decisions will follow the data.
4. I want to thank the university for hosting us in this historic hall this evening.

Output:
[{"id": 1, "label": "hawkish", "confidence": 0.95, "rationale": "signals further tightening to lower inflation"},
 {"id": 2, "label": "dovish", "confidence": 0.93, "rationale": "readiness to ease on labour weakness"},
 {"id": 3, "label": "neutral", "confidence": 0.88, "rationale": "appropriate stance, explicitly data-dependent"},
 {"id": 4, "label": "irrelevant", "confidence": 0.99, "rationale": "pleasantry, no policy content"}]
```

## src/cbspeech/indicators.py (representative stub — fixes the contract)

```python
"""Load an indicator YAML and run filter -> score -> aggregate -> validate.

This is the orchestration contract every indicator flows through. The individual
stages live in sibling modules and are called here. Flesh out the stage modules;
this file should stay thin.
"""
from __future__ import annotations
import yaml
from pathlib import Path


def load_indicator(path: str | Path) -> dict:
    """Read and lightly validate an indicator config against config/indicators/_schema.md."""
    raise NotImplementedError


def run(indicator_path: str | Path) -> None:
    """End-to-end: relevance filter -> score -> aggregate -> validate, writing to data/."""
    # cfg = load_indicator(indicator_path)
    # from . import score, aggregate, validate
    # ...
    raise NotImplementedError
```

The remaining `src/cbspeech/*.py` files are one-line stubs matching the layout
above — `ingest/bis_extract.py`, `embed.py`, `label.py`, `train.py`, `score.py`,
`aggregate.py`, `validate.py`, plus `app/dashboard.py`. Hand this whole document
to Haiku with "implement these stubs against the contracts shown" to scaffold them.

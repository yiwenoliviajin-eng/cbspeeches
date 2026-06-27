# Implementation guide: cb-speech-indicators (laptop, sample-first)

Date: 11 June 2026\
Driver: Claude Code (model set to Sonnet; escalate to Opus only when stuck)\
Companions: `DESIGN.md` (spec), `cb-speech-indicators-handoff-prompts.md` (staged tasks)

## How to drive it

Keep `DESIGN.md` in the repo as `DESIGN.md` — it is Claude Code's specification. Work one phase at a time; the three handoff chunks map onto phases 1, 3 and 4 and keep the agent's context bounded. The `make` commands below are identical whether Claude Code runs them or you run them by hand from chat.

The two spikes (phases 1 and 2) are decision gates: each is cheap, and each retires a risk that could otherwise sink weeks of work. Do not build past a failed gate — fix it first.

## Phase 0 — Scaffold and environment (~15 min)

1. Create an empty directory; copy `DESIGN.md` into it as `DESIGN.md`.
2. Have Claude Code materialise the tree and the written files from `DESIGN.md` (README, Makefile, requirements.txt, the two config YAMLs, the labelling prompt, `.gitignore`, and the `.py` stubs).
3. `git init`, commit, create a private GitHub/GitLab repo, push. The README already carries the Current state / Next up sections.
4. `make setup` to build the venv and install dependencies; confirm `make test` runs the smoke test.

Gate: repo builds, environment installs cleanly.

## Phase 1 — Data spike on a small slice (a few hours) — de-risk #1

1. Implement `ingest/bis_extract.py`. Verify the gingado call against https://www.bis.org/cbspeeches/download.htm; if the API is unclear, use the annual-ZIP path instead. Pull a *small* slice only — e.g. one recent year — not the whole archive yet.
2. Implement `ingest/normalise.py` to produce the speeches and sentence tables (Parquet/DuckDB).
3. Eyeball the sample: are the metadata fields right, is sentence segmentation sane, is language tagging correct, is the extracted text clean?
4. Freeze the SCHEMA (column names and types). Everything downstream conforms to it. Commit.

Gate: clean data on the sample. If it is messy here, fix it before building further.

## Phase 2 — Labelling spike against TDW (an afternoon) — de-risk #2

1. Pull Trillion Dollar Words from Hugging Face (`gtfintechlab/fomc_communication`). Skim its labelled sentences to calibrate the rubric in `prompts/hawk_dove_labelling.md`.
2. Implement `label.py`. Run the prompt over ~50–100 sentences: a mix of TDW (to check agreement against expert labels) and your own corpus sample (to check behaviour on non-Fed text).
3. Read every result yourself. Does the model track the expert labels on TDW? Does it behave sensibly cross-bank?

Gate: stance labelling is reliable enough. If not, iterate the rubric and prompt before scaling.

## Phase 3 — Modelling pipeline on the sample

1. `embed.py` over the sample sentences → vector store (CPU, small model).
2. `train.py`: fine-tune DistilRoBERTa on the TDW seed plus your LLM-labelled sample. Watch the label remap (HF order 0=dovish / 1=hawkish / 2=neutral vs the YAML's [dovish, neutral, hawkish]). Train on a Colab GPU, or on the laptop if it is Apple Silicon and MPS handles this small set; export to `models/`. Keep the TF-IDF + logistic-regression baseline and compare.
3. `score.py`: relevance gate, then stance scoring over the sample → `data/scores.parquet`.

Gate: the pipeline runs end-to-end on the sample; metrics look sane against the baseline and the TDW split.

## Phase 4 — Aggregate, validate, dashboard (sample)

1. `aggregate.py` → per-bank monthly series. It will be sparse on a sample — that is fine, you are testing the wiring.
2. `validate.py`: lead–lag against BIS policy rates (SDMX — verify the series ids against data.bis.org) plus the TDW test-split benchmark → report and figures.
3. `dashboard.py`: `make serve`, open `:8050`, click a point, confirm the provenance drill-down surfaces the underlying sentences.

Milestone: a complete vertical slice, end-to-end on a sample — the "ugly but it works" target from the four-week plan.

## Phase 5 — Scale to the full corpus (move the heavy batches off the laptop)

1. Full `ingest` across all years.
2. Full `embed` and `score` — the overnight batches. Run them on the Ubuntu box (relevance-filter-first shrinks the score pass), or laptop-overnight / MPS. Checkpoint so an interrupted run resumes.
3. Re-run `aggregate` and `validate` on the full corpus; the series now become real.

Transfer mechanics: push code via git and clone on the box; `make setup` to rebuild the env (do not copy the venv); rsync `data/` and `models/` across, or regenerate them on the box.

## Phase 6 — Indicator #2 and deploy (weeks 3–4)

1. Extract the framework from the working code; add `fin_stability.yaml`; build it through the same pipeline — this is the "three weeks vs four days" demonstration.
2. Deploy the dashboard to Hugging Face Spaces; put a QR code on the final slide; keep `docker compose up` locally and a screen recording as fallbacks.

## Throughout

Commit at every green gate. Update the README's Current state / Next up sections at the end of each session — with four weeks of evening work, that is your re-onboarding aid every time you sit back down.

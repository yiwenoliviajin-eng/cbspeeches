# Capstone proposal: an indicator factory for central bank communication

Date: 11 June 2026\
Status: draft for discussion\
Course: Nexademy Data Science, part-time (Zürich) — capstone, weeks 19–22

## The idea in one paragraph

Build a reusable pipeline that turns the BIS central bank speeches archive (bis.org/cbspeeches — roughly 20,000 speeches from 1996 to the present) into quantitative, validated time series. The first indicator, a hawk/dove monetary-policy stance index per central bank, is the proof of concept. A second, risk-flavoured indicator (a financial-stability concern index) then demonstrates the real product: once the foundation exists, new indicators are cheap to mint. The one-line pitch: *ask a question of the corpus, get a time series.*

## Why this data, and why machine learning at all

Candidate projects drawn from daily risk work (pricing-source selection, tolerance checks on vendor prices) failed a basic test: those decisions are already well served by simple rules, so any ML would be decorative. Free text is the opposite case. No script can read 20,000 speeches and score their stance — the input itself is beyond deterministic code, which makes the ML load-bearing rather than ornamental.

Why this corpus specifically:

- **Public and presentable.** The capstone ends in a public meetup, so nothing from inside the bank could ever be shown. This corpus is published by the BIS itself; there is no confidentiality question to manage.
- **Ground truth exists.** The BIS also publishes the central bank policy rates dataset, so the hawk/dove index can be validated against subsequent policy decisions (lead–lag analysis) rather than eyeballed.
- **Rich and right-sized.** 25+ years, every major central bank, clean speaker/institution/date metadata; roughly 60–80M words — large enough to be a real corpus, small enough for desktop hardware.
- **Legible across the bank.** An interactive tool built on the bank's own published corpus is understandable to anyone at the BIS in thirty seconds, which is what gives the project reach beyond the meetup itself.
- **Full syllabus coverage.** The design naturally exercises APIs and data wrangling (scraper, SDMX), statistics (validation, lead–lag), visualisation (Dash), classical ML (baselines), deep learning (transformer fine-tuning), NLP and generative AI (LLM-assisted labelling, embeddings), and ML engineering (Docker, API, cloud deployment) — which de-risks grading.

## The "MED tourism" concern

The honest objection: speeches and monetary-policy stance are the natural territory of the Monetary and Economic Department, not risk. Reasons this is a feature rather than a problem:

- **Communication is a market risk factor.** Policy surprises move curves and FX; event risk around central bank communication is a risk topic that happens to live in MED's data.
- **Indicator #2 is squarely risk.** A financial-stability concern index measures macroprudential worry in communication and validates against observable stress — credit spreads, VIX/CISS, known episodes such as March 2023.
- **The differentiator is risk discipline.** Validation harnesses, human-audited gold sets, provenance drill-down, drift monitoring: a risk manager's standards applied to NLP. That is precisely what would distinguish this from an economist's version of the same idea.
- **The capability transfers home.** The same factory can later be repointed at risk-relevant corpora — FOMC minutes, rating agency commentary, prospectuses — without rebuilding anything.
- **Cross-departmental visibility is the point.** A risk person shipping a tool MED people would actually use is a stronger outcome than another artefact that never leaves the department.

## What gets built

Five layers, each concrete and none exotic:

1. **Corpus layer.** A polite scraper for bis.org/cbspeeches (HTML text preferred, PDF fallback), producing a speeches table and a sentence-level table in DuckDB/Parquet, with incremental updates via the BIS RSS feed. Policy rates joined in from the data.bis.org SDMX API.
2. **Representation layer.** Sentence-level embeddings from a small open model, computed once on local hardware and stored in a file-based vector index. This is the shared asset that makes every subsequent indicator cheap.
3. **Indicator framework.** An indicator is a config file plus a small labelled seed set: relevance filter → stance scorer → aggregation to a per-bank monthly series. An LLM labels a few thousand sample paragraphs; a small fine-tuned transformer (DistilRoBERTa-class) then scores the entire corpus cheaply and reproducibly.
4. **Validation harness.** Every indicator ships with a human-audited gold slice plus an external correlate — policy rates for hawk/dove, market stress measures for the financial-stability index. No validation suite, no indicator.
5. **Delivery.** A Dash dashboard with an API behind it. One non-negotiable feature: provenance drill-down — click any point on an index and see the sentences that drove it. This is what makes non-NLP audiences trust the number.

## Proof-of-concept indicators

- **Hawk/dove stance** — per central bank, monthly; validated by lead–lag against subsequent policy rate decisions, benchmarked against a dictionary method to demonstrate (not assert) the ML lift.
- **Financial-stability concern** — macroprudential worry in communication; validated against market stress measures and known stress episodes.
- **Backlog** (to show breadth on a slide, not to build): topic attention shares (climate, CBDC, AI), uncertainty/hedging language, forward-guidance strength, cross-bank agenda similarity.

## Compute and cost

One organising principle: work that scales with the corpus runs locally; work that scales with the labelled sample is bought via API.

- **Local (Mac mini):** scraping, embeddings, classifier fine-tuning, full-corpus scoring.
- **API:** LLM labelling of ~3–5k paragraphs, with a 300–500 paragraph human audit slice — total cost in the single-digit to low-double-digit CHF range.
- No confidential data is involved at any stage.

## Packaging and demo

- One repository; indicators defined by config files so the "factory" claim is literal; Makefile targets for ingest / label / train / score / serve; Docker Compose wrapping the API and dashboard.
- Dashboard deployed to a small cloud target so the demo is a URL. The final slide is a QR code, and the project keeps demonstrating itself to anyone curious after the meetup — that, not the talk, is the visibility mechanism.
- Live-demo fallback chain: deployed URL → local container on the presenting laptop → embedded screen recording.

## Four-week plan

1. **Week 1:** corpus + embeddings + policy-rate join, end-to-end and ugly.
2. **Week 2:** hawk/dove vertical slice — label, train, score, validate, minimal dashboard.
3. **Week 3:** extract the indicator framework from the working code; build the financial-stability index through it. Target slide: "indicator #1 took three weeks; indicator #2 took four days."
4. **Week 4:** deploy, polish the provenance drill-down, rehearse with fallbacks.

Pre-work during the NLP module (course weeks 15–17): prototype the labelling prompt and seed set, so capstone week 1 starts with momentum.

## Risks and mitigations

- **Platform-itis** — building the framework before anything works. Mitigation: vertical slice first; the framework is extracted from working code in week 3, not designed up front.
- **Label quality** — LLM labels can carry silent bias into everything downstream. Mitigation: stratified human audit slice with agreement metrics reported alongside the index.
- **Weak validation signal** — stance indices are noisy. Mitigation: the published literature finds signal in exactly this design, and the dictionary baseline means even a modest lift is demonstrable.

## Open questions for discussion

- Scope of central banks for v1: the full archive or a curated set (G10 + SNB)?
- Indicator #2: financial-stability concern as proposed, or an alternative with a tighter risk hook?
- Course constraints: is a particular cloud/deployment stack prescribed, and how is a solo capstone weighted between modelling and engineering?
- Garnish: semantic search over the corpus is nearly free once embeddings exist — worth ten minutes of demo time, or scope creep?

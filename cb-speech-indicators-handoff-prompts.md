# Handoff prompts: cb-speech-indicators

Companion: `DESIGN.md`.

The build prompts below are the ones actually run, via Claude Code, directly against the repo, in order. Each reads `DESIGN.md` and the frozen schema first, edits files in place, and runs its own tests/verification. Superseded drafts are kept in git history, not here.

## Prompt 1 — Data foundation (ingest + normalise)

```
You are implementing part of a Python project. Its full skeleton — directory layout, README, requirements.txt, Makefile, indicator YAML configs, the labelling prompt, and the contract each module must satisfy — is in the already in this repository (DESIGN.md). Read it first.

Implement these four files, the data-acquisition and normalisation layer:

- src/cbspeech/ingest/bis_extract.py
- src/cbspeech/ingest/cbs_dataset.py
- src/cbspeech/ingest/scrape.py
- src/cbspeech/ingest/normalise.py

Requirements:

- bis_extract.py is the PRIMARY corpus source: the official BIS pre-compiled full-text extract of central bank speeches since 1996. Consult https://www.bis.org/cbspeeches/download.htm and the gingado library docs for the exact programmatic call. The precise gingado API is NOT assumed known: implement against the documented interface, isolate it behind one small well-documented function, and ALSO implement the annual-ZIP download-and-extract path as a fallback. Mark anything uncertain with a clear TODO; do not invent confident API details. Cache raw downloads under data/raw/.
- cbs_dataset.py loads the CBS dataset CSV (Romelli et al., from cbspeeches.com) as an alternative bootstrap and maps its columns onto the same schema as the BIS source.
- scrape.py is a SECONDARY freshness path: incrementally fetch speeches newer than what we already hold from bis.org/cbspeeches, using requests + BeautifulSoup, with PyMuPDF as the PDF-text fallback. The live HTML structure is NOT assumed known: write the parser defensively and clearly mark every CSS selector and URL pattern as "verify against live page".
- normalise.py consolidates any source into two tables stored as Parquet (queryable via DuckDB): a speeches table (one row per speech: institution, speaker, role, date, source, raw text) and a sentence-level table (one row per sentence: a stable sentence id, the parent speech id, sentence text, detected-language tag). Sentence-segment with a robust splitter; language-detect and tag (English is filtered downstream); dedupe near-identical speeches.

Constraints: Python 3.11+, PEP 8, type hints, docstrings, defensive file I/O. Use only packages in the skeleton's requirements.txt. Do not implement the other pipeline stages.

Output: each file in its own fenced code block, the first line a comment giving its path. BEFORE the files, emit a fenced block titled SCHEMA giving the final column names and types of both tables — later prompts depend on this, so make it explicit and stable.
```

## Prompt 1b — Ingest fixes (institution extraction + structure-aware segmentation)

Run after Prompt 1, directly on the repo, to fix what the 2025 data spike surfaced: institution was mis-extracted (the venue landing in `institution`, the bank buried in `role`) and the sentence splitter flattened the document structure. Also removes the dead gingado *speeches* loader — gingado stays as the SDMX dependency for Prompt 3's validation correlates.

```
You are modifying an existing Python project (the cbspeech indicator factory). Work directly on the repo files; read them first. This fixes the data-ingest layer after a data spike on the 2025 BIS speeches extract found two problems: institution is mis-extracted, and the sentence splitter destroys document structure. Make the changes below; keep diffs surgical except where a rewrite is called for. Python 3.10+, PEP 8, type hints, docstrings, defensive I/O.

GROUND TRUTH FROM THE SPIKE (the ZIP CSV columns are: url, title, description, date, text, author):
- There is NO institution column. Affiliation lives in `description`, e.g.:
  "Speech by Ms Lisa D Cook, Member of the Board of Governors of the Federal Reserve System, at the Seventh Conference on Law and Macroeconomics, ..."
  The current comma/dash split puts the VENUE in `institution` and buries the bank inside `role`. Some speakers are not central bankers (e.g. a Deputy Prime Minister speaking at a stock exchange), so we need a scope-aware extractor, not a parser.
- `text` retains structure: blank-line paragraph breaks (real newlines) and "## " section headers. The splitter's first step, re.sub(r"\s+", " ", text), flattens this — which is why a front-matter blob (release line + title + byline) becomes "sentence 0", "## Header" merges into neighbouring sentences, outline markers (1., i., a., -) fragment, and footnote text bleeds into body sentences (a body word, then a footnote number, then "The views expressed here are my own…").

CHANGE 1 — new file src/cbspeech/institutions.py
- INSTITUTIONS: a mapping code -> {"name": canonical display name, "patterns": [case-insensitive substrings]}. Cover at least G10 + SNB:
  FED -> Federal Reserve  : "Federal Reserve"
  ECB -> European Central Bank : "European Central Bank"
  BOE -> Bank of England : "Bank of England"
  BOJ -> Bank of Japan : "Bank of Japan"
  BOC -> Bank of Canada : "Bank of Canada"
  RIKSBANK -> Sveriges Riksbank : "Riksbank"
  SNB -> Swiss National Bank : "Swiss National Bank", "Schweizerische Nationalbank", "Banque nationale suisse"
  Comment that this is the v1 scope and is meant to be extended (adding a bank = adding a row). Flag two decisions for the human: (a) exact G10 membership; (b) whether Eurosystem national central banks (Bundesbank, Banque de France, …) fold into ECB or stay separate — default: do NOT fold, they stay unmatched until added.
- def match_institution(*texts: str) -> tuple[str | None, str | None]: scan texts in order, return (code, canonical_name) for the first vocabulary hit, else (None, None).

CHANGE 2 — src/cbspeech/ingest/bis_extract.py
- Remove the gingado SPEECHES path entirely: delete _gingado_load, the use_gingado parameter, and the gingado try/except in load_bis_extract. The annual-ZIP / full-ZIP download is the sole corpus source. Do NOT remove gingado from project dependencies — it is still used for SDMX elsewhere. Keep the ZIP download + CSV extraction; it is confirmed working.
- Rewrite description handling in _map_bis_columns:
  - speaker = author (already clean; keep).
  - institution_code, institution = match_institution(description, title, text[:500]) — description is authoritative (the speaker's affiliation); fall back to title then the first ~500 chars of text (the byline); do NOT scan the full body (it would match any bank merely mentioned). No match -> both None (leave uncoded; corpus stays complete for later scope expansion).
  - role: best-effort only (the phrase between speaker name and venue), else None. Don't over-engineer.
  - Drop the comma/dash split heuristic.
- Add institution_code to output. Column order: speech_id, institution_code, institution, speaker, role, date, title, url, source, raw_text.

CHANGE 3 — src/cbspeech/ingest/normalise.py
- Add institution_code (pa.string()) to SPEECHES_SCHEMA, after institution.
- Dedup key uses institution_code when present, else institution string: (institution_code or institution, date, title[:80]).
- Rewrite split_sentences to be structure-aware. Do NOT flatten all whitespace up front:
  1. Split text into blocks on blank lines / newlines.
  2. Drop front-matter — leading blocks that are the release line ("For release..."), the top "## ..." title header, and the byline ("Remarks by...", "Speech by...", "...address by..."). The first emitted sentence must be the first real content sentence.
  3. Treat "## " lines as section breaks; do not emit them as sentences.
  4. Within each remaining block, collapse intra-block whitespace and sentence-split with the existing abbreviation/decimal/list-aware regex.
  5. Strip footnotes: remove the disclaimer ("The views expressed...") and trailing reference lines ("[n] See ...", "[n] ... (year)..."); best-effort on a body word immediately followed by a footnote number + footnote text. Document the residual limitation.
  6. Drop bare outline markers (1., i., a., "-") instead of emitting them as fragments.
- Make the floor a module constant MIN_SENTENCE_CHARS = 20 (replace both hardcoded 20s), and log the count and % of segments dropped below it.
- Keep raw_text faithful — clean ONLY during sentence construction; never mutate stored raw_text.
- Extend __main__ so `python -m cbspeech.ingest.normalise 2025` also prints: (a) speeches by institution_code with an explicit uncoded count; (b) the first ~30 sentences from each of the first 2 speeches; (c) the count and % dropped below MIN_SENTENCE_CHARS. This is the verification harness.

CHANGE 4 — src/cbspeech/ingest/cbs_dataset.py (low priority)
- Populate institution_code via match_institution on the same schema. If not quick, leave a TODO.

CHANGE 5 — tests/test_ingest.py
- match_institution: a Federal Reserve System description -> FED; a Bank of Korea description -> (None, None) (out of v1 scope); a "Deputy Prime Minister … at the SGX" description -> (None, None).
- split_sentences on a synthetic raw_text with a release line, a "## " title header, a body paragraph, a "## Section" mid-header, and a trailing "1 The views expressed..." footnote: assert sentence 0 is the first body sentence, no emitted sentence contains "## ", and the disclaimer is not concatenated to a body sentence.

Output: edit files in place, give a concise per-file summary of changes, then run tests/test_ingest.py and `python -m cbspeech.ingest.normalise 2025` and report both outputs.
```

## Prompt 1c — Splitter truncation bugfix + scope-aware verification

Run after Prompt 1b. A per-speech retention check found the disclaimer handling was truncating ~5% of speeches at footnote 1 (all containing the "views expressed" disclaimer; Fed hit hardest, one reduced to 0 sentences). This fixes it to drop only the disclaimer sentence, not the document tail, and adds GROUP / scope / retention / uncoded-residual diagnostics. The institution vocabulary in `src/cbspeech/institutions.py` was curated separately and is referenced, not rewritten, here.

```
Two changes to the ingest layer. A comprehensive institution vocabulary has ALREADY been written to src/cbspeech/institutions.py — do NOT rewrite it. It codes ~47 central banks granularly, folds euro-area NCBs into aggregation group "ECB", and exposes NAME, GROUP, V1_SCOPE, and match_institution(*texts)->(code, name). bis_extract.py already calls match_institution(description, title, raw_text[:500]) and needs no change. Python 3.10+, surgical diffs.

CHANGE A — bugfix in src/cbspeech/ingest/normalise.py, split_sentences.
A retention check on the 2025 run found ~5% of speeches (35/741) lose most of their body, all of them containing the "The views expressed..." disclaimer — including a 1,883-word Fed speech reduced to 0 sentences. Cause: the footnote/disclaimer handling truncates the document at the first "views expressed" match, but footnote 1 linearises early (~char 2,000), discarding everything after. Fed speeches are hit hardest, which is our anchor bank.
- Remove any logic that truncates or stops processing the document at the disclaimer or a footnote marker. The disclaimer is a footnote, NOT a terminator — all body text after it must be retained.
- Drop the disclaimer only as an individual segment (match roughly /the views expressed.{0,40}(my own|those of)/i and exclude just that one segment); never discard subsequent segments.
- Also strip inline footnote debris bleeding into sentence ends: "[ ]" placeholders, and a trailing " [ ] <digits>" or lone " <digits>" tail left after a sentence's terminal punctuation (e.g. "...how we pay. [ ] 2").
- Leave front-matter drop, ## handling, and MIN_SENTENCE_CHARS unchanged.

CHANGE B — verification in normalise.py __main__ (python -m cbspeech.ingest.normalise 2025). Import GROUP and V1_SCOPE from cbspeech.institutions and additionally print:
- institution_code distribution including an explicit uncoded count;
- a GROUP rollup (speech counts per institutions.GROUP value) so the euro-area "ECB" group total is visible;
- in-scope total: count of speeches whose institution_code is in institutions.V1_SCOPE;
- a RETENTION check across ALL speeches: per speech, kept_chars (sum of its sentence_text lengths) / len(raw_text); print the 5th-percentile ratio, the count of speeches with ratio < 0.4, and the count with 0 sentences. Target after fix: 0 speeches with 0 sentences, 5th percentile well above 0.3;
- the UNCODED RESIDUAL: for still-uncoded speeches, extract the affiliation from the byline head and print the top 20 by count, so any frequent bank still missing from the vocabulary is visible. Use:
  (?:Governor|Deputy Governor|President|Chair(?:man|woman|person)?|Member of the (?:Executive |Governing )?Board|Executive Director|Board member|Director[- ]General) of (?:the )?([A-Z][^,.;\n(]{2,55})

CHANGE C — tests in tests/test_ingest.py.
- Truncation regression: a raw_text where the "views expressed" disclaimer appears EARLY (right after the first body paragraph) followed by several more body paragraphs — assert (a) a sentence from the post-disclaimer body is present, and (b) the disclaimer sentence is absent.
- Institution coding via the new vocab: a Deutsche Bundesbank affiliation -> code BUNDESBANK, GROUP "ECB", in V1_SCOPE; a "Bank of France" affiliation -> BDF (English variant), GROUP "ECB"; a Reserve Bank of India affiliation -> RBI, GROUP "RBI", NOT in V1_SCOPE; an affiliation with no known bank -> (None, None).
- IMPORTANT: update any existing match_institution test that assumed an out-of-scope bank returns None — those banks are now coded (e.g. Bank of Korea -> BOK, which is simply not in V1_SCOPE). Assert the code and its scope membership instead of None.

Output: edit in place, summarise per file, run the tests and the python -m cbspeech.ingest.normalise 2025 verification, and report both.
```

## Prompt 2 — Representation + modelling (embed + label + train + score)

Run after Prompt 1c, directly on the repo (Claude Code idiom). Supersedes the original Prompt 2 above, which predates institution_code, modelling-step scope filtering, the frozen rubric/schema, and the Sonnet-teacher decision.

```
You are modifying an existing Python project (the cbspeech indicator factory). Work directly on the repo files. Read DESIGN.md FIRST (the per-module contracts, the YAML template, and the frozen two-table SCHEMA — also in src/cbspeech/ingest/normalise.py), then src/cbspeech/institutions.py and prompts/hawk_dove_labelling.md. This implements the representation + modelling layer on top of the completed, verified ingest layer. Conform to the frozen schema exactly — same column names; do not invent or re-derive it. Python 3.10+, PEP 8, type hints, docstrings, defensive I/O. Use only packages already in requirements.txt; if a new dependency is genuinely required, add it there and call it out.

FROZEN CONTEXT (do not contradict or re-litigate):
- The two-table Parquet schema (speeches + sentences) is frozen. Speeches carry institution_code and institution; sentences carry sentence_id, speech_id (parent), sentence_text, and a detected-language tag. institution_code is populated at ingest for ~47 central banks. Euro-area NCBs aggregate to group "ECB" via institutions.GROUP. institutions exposes NAME, GROUP, V1_SCOPE, and match_institution; V1_SCOPE is the v1 scope set.
- Scope filtering happens HERE, at the modelling boundary — NOT at ingest (the corpus stays complete). The costly steps (teacher labelling, scoring, and v1 embedding) operate on V1_SCOPE, English-tagged sentences only.
- Teacher = claude-sonnet-4-6 (labels the training sample). Haiku is ruled out: it over-fires the 'irrelevant' label. Student = a fine-tuned distilroberta-base that scores the FULL in-scope corpus. Total LLM spend stays in the low tens of dollars — the LLM labels a sample, the student does the bulk scoring.
- The hawk/dove rubric is frozen (sha 9d28fced). prompts/hawk_dove_labelling.md is the labelling prompt — DO NOT edit it. Label at temperature 0.
- The TDW test split is SEALED. Never train, tune, or select on it — it is reserved for benchmarking in the validation layer (Prompt 3). Only the TDW train split may be used here.
- TDW (gtfintechlab/fomc_communication) HF label order is 0=dovish, 1=hawkish, 2=neutral; the YAML label_schema is [dovish, neutral, hawkish]. Remap explicitly and assert it with a test.
- Be device-agnostic everywhere: select cuda -> mps -> cpu, so the same code trains on Colab GPU and runs on the CPU box or laptop MPS.

IMPLEMENT (read all configuration from config/indicators/hawk_dove.yaml; hard-code nothing the YAML specifies):

1) config/indicators/hawk_dove.yaml — instantiate from the YAML contract/template in DESIGN.md. Conform to DESIGN.md's field names; do not invent a parallel shape. Where DESIGN.md already specifies a value, conform; only fill gaps. Populate at least: label_schema [dovish, neutral, hawkish]; the teacher/labeller model = claude-sonnet-4-6 at temperature 0 (if DESIGN.md has a dedicated teacher/labeller field, use it; if the skeleton only has scorer.fallback.model, set that to claude-sonnet-4-6 and add a comment that the LLM is now the teacher labeller, not a scoring fallback — do not silently rename it if other code references it); embed model + vector store; student backbone distilroberta-base; the label-sample cap and stratification keys; scope = V1_SCOPE (reference institutions.V1_SCOPE — do not duplicate the bank list); aggregation.method net_stance = (hawkish - dovish) / relevant sentences per bank-month with group_by = institutions.GROUP (consumed in Prompt 3, but it belongs in config now); and paths for embeddings/labels/models/scores.

2) src/cbspeech/embed.py — sentence embeddings via sentence-transformers, default all-MiniLM-L6-v2 (bge-small-en-v1.5 as the documented alternative), batched, device-agnostic. Write to a file-based vector store keyed to sentence_id — prefer LanceDB (clean provenance/search joins later); faiss-cpu acceptable. Scope from YAML, default V1_SCOPE English sentences only (bounds compute for v1); make scope a parameter so the full corpus can be embedded later for the semantic-search demo with no code change. Idempotent: skip sentence_ids already embedded.

3) src/cbspeech/label.py — draw a STRATIFIED sample of in-scope, English sentences for teacher labelling, stratified across the YAML's keys (default institution_code or GROUP x year, plus a length bucket) so the cross-bank signal is not Fed-dominated; cap sample size from the YAML. Call the Anthropic API with prompts/hawk_dove_labelling.md at temperature 0, model = the teacher model from the YAML, using the current Anthropic Python SDK. Batch with retry/backoff; parse the returned JSON array robustly (tolerate stray prose and partial batches; quarantine malformed rows rather than crashing). Write to data/labels/ with full provenance per row (sentence_id, label, model id, prompt/rubric sha, timestamp). Before any real call, estimate and print the projected token spend and final sample size, and respect the max-sample cap — this run is launched deliberately by the human.

4) src/cbspeech/train.py — combine two labelled sources: (a) the TDW train split (gtfintechlab/fomc_communication), labels remapped to label_schema; (b) the Sonnet cross-bank sample from label.py. Recommended design (note the alternative, let the human pick, default to this): TWO STAGES — (i) a learned binary relevance gate (relevant vs irrelevant) trained on the Sonnet-labelled data, which carries the irrelevant determination (TDW is all-relevant FOMC text and contributes positives only); (ii) a 3-class stance classifier {dovish, neutral, hawkish} trained on TDW-train + the relevant Sonnet sentences. Both on distilroberta-base. Rationale: Sonnet was chosen precisely for relevance-labelling quality, so the gate should be learned, not a keyword filter. (Alternative: a single 4-class head — flag it, do not build it by default.) Hold out a dev split (never the sealed TDW test) for model selection; report accuracy, macro-F1, and confusion matrices per stage. ALSO train and report a TF-IDF + logistic-regression stance baseline on the same splits as the contrast. Write to models/: the gate, the stance model, the baseline, the explicit label maps, and a metrics.json. Device-agnostic; use GPU when present (the Colab step), fall back to CPU/MPS.

5) src/cbspeech/score.py — load the gate and stance models. Over the in-scope, English sentence table, apply the relevance gate, then stance on the sentences that pass. Write data/scores.parquet keyed to sentence_id and carrying speech_id and institution_code (so Prompt 3 can roll up by institutions.GROUP without a re-join), plus per-sentence relevance probability and stance class probabilities (for provenance drill-down and threshold tuning). Batched, device-agnostic, idempotent. Scope from YAML (default V1_SCOPE), leaving the full-corpus path open.

TESTS (tests/test_modelling.py, or split per module):
- TDW remap: assert the HF -> label_schema mapping is exactly 0->dovish, 1->hawkish, 2->neutral.
- Scope filter: a sentence whose institution_code is not in V1_SCOPE is excluded from both the label sample and scoring.
- Robust parse: a teacher response with prose wrapped around the JSON array still parses; a malformed row is quarantined, not fatal.
- Device select: returns a valid device on a CPU-only box without error.

OUTPUT: edit/create files in place; instantiate the YAML; give a concise per-file summary of what you did and any dependency you added. Then RUN the new tests and report. Run a tiny smoke only — embed a handful of sentences, and a label.py DRY-RUN that prints the projected token spend and sample size — and report. DO NOT execute the full teacher-labelling run or the full-corpus scoring; those are cost/compute-gated steps the human launches deliberately. Finally, echo a short DECISIONS-FOR-THE-HUMAN list: (a) embed scope — in-scope only for v1 vs full corpus now for the search demo; (b) relevance — two-stage learned gate (default) vs single 4-class head; (c) the chosen stratification keys; (d) WorldCentralBanks (gtfintechlab) as a non-Fed source — currently OUT of v1 training (TDW + Sonnet only) per the frozen decision, flagged as a future gold/validation source — confirm or pull it in.
```



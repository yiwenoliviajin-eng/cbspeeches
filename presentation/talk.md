# Talk content — an indicator factory for central bank communication

Audience: Nexademy capstone meetup (public), mixed technical / non-technical, risk-management lens \
Target: ~18–20 minutes \
Through-line: central bank words are a public, market-moving signal; I built reusable, validated infrastructure to turn that text into trustworthy time series — and the engineering discipline, not any single number, is the point \
Format: content-first. Each `## Slide` is one slide; bullets are candidate on-slide content (kept sparse); the **Talk** block is the spoken track. Theme/layout come later via the markdown pipeline.

---

## Slide 1 — Title

- An indicator factory for central bank communication
- Turning 25 years of central bank speeches into validated time series
- [Name] · Nexademy Data Science capstone · 2026

**Talk.** Central banks move markets with words as much as with rates, and those words are public — but they're unstructured text, which makes them easy to ignore. This project turns that text into quantitative, validated indicators. The one-line version: ask a question of the corpus, get a time series.

## Slide 2 — Why this problem, why machine learning

- ~20,000 speeches, 1996–present, ~60–80M words — published by the BIS
- No script can read 20,000 speeches and score their stance
- Free text is where ML is load-bearing, not decorative

**Talk.** I deliberately picked a problem where machine learning earns its place. A lot of day-to-day risk work — tolerance checks, picking a pricing source — is already solved well by simple rules, so ML there would be ornamental. Free text is the opposite: no deterministic code can read twenty thousand speeches and judge whether a central bank is leaning hawkish or dovish. The input itself is beyond rules, which is exactly where this kind of modelling belongs.

## Slide 3 — Why this corpus

- Public and presentable — no confidential data, ever
- Ground truth exists — the BIS also publishes policy rates to validate against
- Right-sized — a real corpus that still fits on a laptop
- Legible — anyone at the BIS understands it in thirty seconds

**Talk.** The BIS speeches archive ticks every box. It's published by the BIS itself, so there's nothing confidential to manage in a public talk. There's ground truth: the BIS also publishes central bank policy rates, so I can validate a stance index against what banks actually did next rather than eyeballing it. It's large enough to be a genuine corpus but small enough for desktop hardware. And it's immediately legible to the audience this is ultimately for.

## Slide 4 — The product is a factory, not an indicator

- An indicator = one config file + a small labelled seed set
- A shared corpus + embeddings foundation makes new indicators cheap
- Proof of concept: hawk/dove stance. Indicator #2: financial-stability concern
- Target: "indicator #1 took weeks; indicator #2 takes days"

**Talk.** The thing I'm building isn't a single number — it's the machinery that mints numbers. Once the corpus is ingested and embedded once, a new indicator is just a config file plus a small labelled seed set: a relevance filter, a scorer, an aggregation, a validation. The hawk/dove index is the proof of concept; a financial-stability concern index is the second, to show the payoff — the first indicator takes weeks of plumbing, the second should take days.

## Slide 5 — Why a risk analyst built a monetary-policy tool

- I work in risk; stance analysis is traditionally the economists' turf
- Communication is a market-risk factor — policy surprises move curves and FX
- Indicator #2 is squarely risk — macroprudential worry vs. observable stress
- The differentiator is risk discipline applied to NLP

**Talk.** The honest objection is that monetary-policy stance belongs to the economists, not to risk. I think that's a feature. Central bank communication is itself a market-risk factor — surprises move yield curves and currencies. The second indicator is unambiguously a risk measure. And the thing that separates this from an economist's version of the same idea is risk discipline: validation harnesses, audited gold sets, provenance, drift monitoring. The same factory can later be pointed at risk-native text — policy minutes, rating commentary — without rebuilding anything. *(Depth here depends on audience; trim for a general crowd.)*

## Slide 6 — Architecture: five layers

- Corpus → Representation → Indicator framework → Validation → Delivery
- Each layer is reused by the next
- Nothing exotic; the discipline is in how they connect

**Talk.** Five layers, each feeding the next. A corpus layer normalises the speeches into tables. A representation layer embeds every sentence once — the shared asset that makes every later indicator cheap. The indicator framework turns a config into a scored, aggregated series. A validation harness checks every indicator against external ground truth. A delivery layer puts it behind a dashboard. None of the pieces is exotic; the value is in connecting them with discipline.

## Slide 7 — How I work: sample-first, spike-gated

- Validate each layer on a small sample before scaling
- Don't build past a failed gate
- Cheap to run a check; expensive to find the problem after the full corpus

**Talk.** The method matters as much as the architecture. At every layer I run a small spike first — a deliberately minimal end-to-end test — and read the output before building further. If a gate fails, I stop and fix it rather than pressing on. This has already paid off twice, which I'll show. It's the same instinct as not shipping a risk model you haven't checked on a sample.

## Slide 8 — Layer 1: the corpus

- The BIS publishes a pre-compiled full-text extract — start there, not with a scraper
- Scope v1: G10 + SNB; euro-area national banks grouped under the ECB
- Output: a speeches table and a sentence-level table
- One year's sample: 741 speeches → ~81,000 sentences

**Talk.** Rather than scrape, I use the pre-compiled full-text extract the BIS already publishes — cleaner, and kinder to their servers; scraping becomes a later freshness top-up. Scope for version one is the G10 central banks plus the Swiss National Bank, with the euro-area national banks rolled up under the ECB. The output is two tables — one row per speech, one per sentence — and on a single year's sample that's 741 speeches and about eighty-one thousand sentences.

## Slide 9 — Two unglamorous problems worth solving

- Institution: the source has no "central bank" field — naive splitting grabs the venue, not the bank
  - Fix: a controlled vocabulary; tag the bank at ingest, defer the scope filter to the costly step
- Sentences: naive splitting mangles front-matter, headers, footnotes
  - Fix: structure-aware segmentation, with a logged, configurable length floor

**Talk.** Two boring-sounding problems that would have quietly poisoned everything downstream. First, the source has no clean "which central bank" field, and the obvious string-splitting approach pulls out the venue, not the institution — so I built a controlled vocabulary and tag every speech at ingest, then defer the scope filter to the expensive modelling step. Completeness now, free expansion later. Second, naively splitting text into sentences shreds the headers and footnotes that pad these documents, so I made the segmentation structure-aware, with the minimum sentence length a logged, tunable parameter rather than a magic number.

## Slide 10 — Verification caught silent data loss

- An independent check of the *output* found ~5% of speeches being truncated
- Worst case: a full Fed speech reduced to zero sentences
- The fix recovered ~5,600 sentences — then, and only then, the schema was frozen

**Talk.** Here's the discipline doing its job. I checked the ingest output independently — reading the actual stored data, not trusting the code — and found a disclaimer-handling step silently truncating about five percent of speeches; in the worst case an entire Fed speech collapsed to zero sentences. Fixing it recovered around five and a half thousand sentences. Only then did I freeze the schema. A silent five-percent data loss is exactly the kind of thing that never shows up in a demo and quietly corrupts a result.

## Slide 11 — The hardest part: labelling, and how to trust it

- Hawk/dove needs labels; hand-labelling thousands of sentences doesn't scale
- Plan: an LLM labels a sample → fine-tune a small model to score the whole corpus
- Anchor: Trillion Dollar Words — FOMC sentences with expert hawk/dove labels
- The risk: LLM labels can carry silent bias into everything downstream

**Talk.** The core modelling challenge is labels. Hand-labelling thousands of sentences doesn't scale, so the plan is to have a large language model label a sample against a written rubric, then fine-tune a small, cheap classifier on those labels to score the whole corpus reproducibly. To keep that honest I anchor on an academic dataset — Trillion Dollar Words — which has FOMC sentences with expert hawk/dove labels and serves as both seed and benchmark. The danger is obvious: if the model's labels are biased, that bias propagates into everything.

## Slide 12 — The labelling spike: audit before you scale

- Ran the rubric over 90 held-out, expert-labelled sentences — read every one
- First pass: ~56% agreement — alarming at face value
- But the errors weren't random; they were systematic and legible

**Talk.** So before labelling anything at scale, I ran the rubric over ninety held-out sentences that already had expert labels, and read every single result. The first pass agreed with the experts only about fifty-six percent of the time, which looks like a failure. But the point of reading every case is that the disagreements weren't random noise — they followed one clear, explainable pattern.

## Slide 13 — The discovery: a definitional gap, not a broken model

- The benchmark labels economic *descriptions* directionally:
  - strong growth / rising prices / tight labour → hawkish
  - weak activity / low inflation / slack → dovish
- My rubric told the model to call descriptions "neutral"
- The model was obeying the rubric — the rubric was the problem

**Talk.** The expert dataset labels descriptions of the economy directionally: a sentence noting strong growth or rising prices is hawkish, because it builds the case for tightening; weak data is dovish. My first rubric told the model to treat purely descriptive sentences as neutral. So the model was faithfully following my instructions and systematically under-calling hawkish. It wasn't a broken model or a hopeless task — it was a definition mismatch I could see and fix.

## Slide 14 — The fix, and the result

- Rewrote the rubric to read economic conditions directionally (the benchmark's own convention)
- Agreement: ~56% → ~69% (setting aside off-topic sentences the relevance gate removes)
- That matches the published academic benchmark — with no fine-tuning yet
- Hawkish reliability rose from 0.55 to 0.71

**Talk.** I rewrote the rubric to read economic conditions directionally, matching the benchmark's own convention, and re-ran the identical sentences. Agreement rose to roughly sixty-nine percent once you set aside the off-topic sentences my relevance filter would remove anyway — already at the level of the published, fine-tuned academic benchmark, using just a rubric and no training. The hawkish category, which was the broken one, went from barely better than a coin-flip to genuinely reliable.

## Slide 15 — A discipline I had to impose on myself

- One principled change is calibration; endless tweaking against the test set is cheating
- So: one theory-driven fix, then seal the test split
- Any further tuning happens on separate data
- This is what makes "benchmarked against the test set" mean something

**Talk.** There's a subtle trap here. Adopting the benchmark's definition was a legitimate one-time calibration. But if I'd kept tweaking the rubric sentence-by-sentence to push the number up, I'd just be fitting the test set, and the benchmark would mean nothing. So I made the one principled change and then sealed that test split — any further tuning has to happen on separate data. Holding that line is the difference between a real benchmark and a vanity metric.

## Slide 16 — Choosing the model by evidence

- Same audit, run on a cheaper model
- It reads direction nearly as well — but over-flags sentences as "irrelevant"
- Decision: label the bounded sample with the stronger model; score the whole corpus with the cheap fine-tuned one
- Principle: work that scales with the corpus runs cheap; work that scales with the sample is bought

**Talk.** I ran the same audit on a cheaper model to see if I could use it for bulk labelling. It read stance direction almost as well, but it was trigger-happy about marking sentences irrelevant, which would quietly shrink the corpus. So the decision is evidence-based: the stronger model for the bounded labelling sample, the cheap fine-tuned classifier for the full corpus. That follows the project's organising principle — anything that scales with the corpus runs cheaply and locally; anything that scales only with the small labelled sample is worth paying for.

## Slide 17 — Where it stands, and what's next

- Done: corpus + ingest built and verified; schema frozen; both gates passed; rubric frozen
- Next: embed → label → train the scorer → score the corpus
- Then: validate hawk/dove by lead–lag against policy rates; dashboard with provenance drill-down
- Then: indicator #2 — the factory's real payoff

**Talk.** Where things stand: the corpus and ingest layers are built and independently verified, the schema is frozen, both spike gates have passed, and the labelling rubric is locked. Next is the modelling layer — embed, label the sample, train the scorer, score the corpus. After that, the validation I care about most: does rising hawkishness actually lead rate hikes? And a dashboard where you can click any point and read the sentences behind it. Then the second indicator, where the factory framing finally pays off.

## Slide 18 — The trust feature, and the close

- Provenance drill-down: click any point on an index, see the sentences that drove it
- The deliverable is a validated bridge from central bank language to risk-relevant series
- New indicators are cheap; the discipline is the moat
- [Final slide: QR code to the live demo]

**Talk.** The one feature I won't cut is provenance: click any point on any index and see the exact sentences that produced it — that's what makes a non-NLP audience trust the number. The real deliverable isn't the hawk/dove line; it's a validated, reusable bridge from central bank language to risk-relevant time series, where the next indicator is cheap and the engineering discipline is the thing that's hard to copy. The final slide is a QR code, so the project keeps demonstrating itself long after I've stopped talking.

---

## Trimming notes

Slides 12–14 are the technical heart — keep all three. If short on time, the first to compress are 5 (fold into 4) and 6 (the architecture diagram can carry it with less talk). Slides 9–10 can merge if the data-quality story needs to be one beat instead of two. Results numbers are placeholders to refresh once the full pipeline runs.

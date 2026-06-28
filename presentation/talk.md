# Talk content — an indicator factory for central bank communication

Audience: Nexademy capstone meetup (public), mixed technical / non-technical, risk-management lens \
Target: ~18–20 minutes (long / course cut); a ~5–10 min manager cut shares this content — see the cut map at the end \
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

**Talk.** The method matters as much as the architecture. At every layer I run a small spike first — a deliberately minimal end-to-end test — and read the output before building further. If a gate fails, I stop and fix it rather than pressing on. This has already paid off three times, which I'll show. It's the same instinct as not shipping a risk model you haven't checked on a sample.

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

## Slide 16a — Scaling the corpus, and a gate that saved a paid run

- The pool I was about to label was one year, not twenty-five — a coverage check caught it before any spend
- The BIS ships only the current year plus one all-years archive; the 25-year corpus is a single 120 MB bundle, not an incremental fetch
- Full corpus: 20,317 speeches, 1996–2025, ~2.3M sentences, 11,793 in scope
- The structure-aware splitter — built and verified on one year — held across all thirty: 5th-percentile retention 0.85, 3 empty speeches out of 20,317

**Talk.** The same sample-first instinct caught the most expensive near-miss in the project. Just before paying to label, I checked the pool the sample would be drawn from — and it was a single year, not the full archive. The labels would have had no historical regimes to learn from, and I'd only have found out after spending. Pulling the real corpus carried its own small lesson: the BIS publishes only the current year and one all-years bundle, so there's no incremental path — you take the whole thing. And it paid back the earlier data-quality work directly: the structure-aware sentence splitter I'd built and verified on a single year generalised cleanly to three decades of older formatting, with only three speeches in twenty thousand coming out empty. That's the discipline earning its keep a third time.

## Slide 16b — Teacher–student: the economics that make it feasible

- Labelling all ~1.5M in-scope sentences directly with the LLM: multiple days, well over $1,000
- Instead: the LLM labels a ~12k stratified sample for about $10; a small fine-tuned model then scores all 1.5M — GPU-minutes, no API
- The expensive model's effort scales with the *sample*; the cheap model's effort scales with the *corpus*

**Talk.** Here's the single number that makes the whole design click. Labelling all one-and-a-half million sentences directly with the language model would run for days and cost well over a thousand dollars. Instead, the model labels a twelve-thousand-sentence sample for about ten dollars, and a small distilled classifier — fine-tuned on those labels — scores the entire corpus in GPU-minutes with no further API calls. The teacher is bought once, on a bounded sample; the student does the work that scales with the corpus, essentially for free. That one split is the difference between intractable and a weekend, and it's the project's organising principle made concrete.

## Slide 16c — What the labels revealed: the relevance gate earns its place

- Just over half the labelled sample is irrelevant to stance — courtesies, payment-system plumbing, institutional description
- That can't be stripped with a keyword list — relevance is subtle, so it has to be a learned gate (the same reason the trigger-happy cheap model was disqualified)
- So the scorer is two stages: a learned relevance gate, then a 3-class hawkish/neutral/dovish head — which keeps the clean academic seed training stance alone

**Talk.** When the labels came back, more than half the sample wasn't about monetary stance at all — courtesies, payment-system plumbing, institutional description. That vindicates a design choice. You can't filter that with a keyword list, because relevance here is subtle and context-dependent, so it has to be a learned gate — which is exactly the same reason the cheaper, over-eager model was the wrong tool for the job. So the scorer runs in two stages: a learned gate first decides whether a sentence is even about stance, and only then does a three-class head score hawkish, neutral, or dovish. Splitting it that way lets the clean, Fed-only academic dataset train the stance task without being diluted by the much larger relevance problem.

## Slide 16d — The data tells the truth, so spend where it's thin

- Stratified across all thirty years → ~65 labelled sentences per year: genuine regime coverage, not a 2010s lump
- The stance mix is economically coherent with no prompting — hawkish collapses through the 2008–2015 zero-rate/QE years (≈30) and recovers either side (≈70)
- Don't rebalance that cell — it's signal, not noise
- Non-Fed hawkish examples are genuinely scarce, and the Fed-only seed can't fill the gap — so I scaled the labelling run specifically to deepen that one class

**Talk.** Because I stratified across all thirty years, the sample carries real regime variation — about sixty-five labelled sentences per year, rather than a pile drawn from the data-rich 2010s. And the labels come out economically coherent on their own: hawkish sentences thin out through the zero-rate, quantitative-easing years and return on either side — that's the monetary history showing through, not a sampling artefact. The tempting move is to rebalance that sparse hawkish cell to make the classes even; that would be a mistake, because the scarcity *is* the signal the index exists to capture. The right move is the opposite — non-Fed hawkish examples are genuinely rare, and the academic seed is Fed-only so it can't help, so I scaled the labelling run specifically to deepen that single class. Spend where the data is thin; don't manufacture balance. That's a risk instinct as much as a modelling one.

## Slide 17 — Where it stands, and what's next

- Done: full 25-year corpus ingested and verified; schema frozen; rubric frozen; three spike-gates passed
- Done: ~12k cross-bank teacher labels, stratified across banks and cycles, for ~$10
- Next: train the two-stage scorer (gate + stance) and a baseline; score all ~1.5M sentences
- Then: validate by lead–lag against policy rates; dashboard with provenance drill-down; then indicator #2 — the factory's real payoff

**Talk.** Where things stand now: the full twenty-five-year corpus is ingested and independently verified, the schema and the labelling rubric are frozen, and three separate spike-gates have passed. The teacher labelling is done — about twelve thousand sentences spanning every in-scope bank and every cycle, for roughly ten dollars. Next is training the two-stage scorer, plus a simple baseline to beat, then scoring all one-and-a-half million sentences with it. After that comes the validation I care about most — does rising hawkishness actually lead rate hikes — then a dashboard you can interrogate sentence by sentence, and then the second indicator, where the factory framing finally pays off.

## Slide 18 — The trust feature, and the close

- Provenance drill-down: click any point on an index, see the sentences that drove it
- The deliverable is a validated bridge from central bank language to risk-relevant series
- New indicators are cheap; the discipline is the moat
- [Final slide: QR code to the live demo]

**Talk.** The one feature I won't cut is provenance: click any point on any index and see the exact sentences that produced it — that's what makes a non-NLP audience trust the number. The real deliverable isn't the hawk/dove line; it's a validated, reusable bridge from central bank language to risk-relevant time series, where the next indicator is cheap and the engineering discipline is the thing that's hard to copy. The final slide is a QR code, so the project keeps demonstrating itself long after I've stopped talking.

---

## Trimming notes

Slides 12–14 are the technical heart — keep all three. If short on time, the first to compress are 5 (fold into 4) and 6 (the architecture diagram can carry it with less talk). Slides 9–10 can merge if the data-quality story needs to be one beat instead of two. Results numbers are now real, except the fine-tuned scorer's own metrics (its TDW benchmark), which refresh once train and score have run.

## Two audiences — cut map

The same content, dwelt on differently. One spine, two emphases.

### Course / capstone cut — 5–10 min, ML-forward, no code

The interesting-ML spine, calibration as the centrepiece.

- Keep tight: 1, 2 (setup + why-ML), 6, 7 (architecture + method), one data-quality beat (10 alone)
- The heart, in full: 11, 12, 13, 14, 15, 16 (labelling, the calibration discovery, sealed-test discipline, model choice)
- Execution payoff, in full: 16b (economics), 16c (two-stage gate), 16d (class-imbalance honesty); 16a compressed to a single "a check caught a one-year pool; the splitter held across 30 years" line
- Close: 17, 18
- Compress or drop for time: 3 (one line), 4+5 folded (factory + risk-analyst angle as a single aside), 8 (folded into 16a), 9 (folded into 10)

### Manager / colleague / future-self cut — rationale + high-level steps, light on internals

The why-and-how spine; mechanics become one-liners.

- Lead with the why: 1, 2, 3 (problem, why-ML, why-this-corpus), 4 (the factory — the actual product), 5 (why a risk analyst, why it's a risk tool — this matters most here)
- The approach at altitude: 6 (architecture, high level), 7 (the spike-gated method)
- Discipline as outcomes, not mechanics: 10 + 16a together as "independent checks caught real problems before they cost anything" — skip the directional-convention detail
- The one technical beat worth a manager's time: 16b (the $10-vs-$1k economics — the feasibility argument)
- Roadmap + deliverable: 17, 18 (the moat is the discipline, the next indicator is cheap)
- Reduce to a line each: 12–14 ("I audited the labels before scaling, which surfaced and fixed a definitional gap — and held the benchmark honest by sealing the test set"), 16c and 16d ("the labels came out economically sensible, which validated the approach")

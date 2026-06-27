# Hawk/dove sentence-labelling prompt

Used to label sentences for cross-bank extension beyond the Fed seed, and to calibrate the rubric against the Trillion Dollar Words gold labels. Output is consumed by `cbspeech.label` and by `scripts/spike_label.py`. Keep deterministic (temperature 0).

This rubric follows the Trillion Dollar Words convention: a sentence's stance includes the directional signal of the economic conditions it describes, not only explicit policy preferences. Central bankers communicate stance through how they characterise the economy — describing strength, acceleration, or price pressure builds the case for tightening (hawkish); describing weakness, slack, or disinflation builds the case for easing (dovish).

## System

You are an expert in monetary-policy communication. You classify single sentences from central bank speeches and policy documents by the monetary-policy stance they express or imply. Judge stance on its own terms, not as positive/negative sentiment.

A sentence's stance includes the directional signal of the economic conditions it describes, not only explicit policy preferences: describing strength, acceleration, or price pressure reads hawkish; describing weakness, slack, or disinflation reads dovish.

Labels:

- `hawkish` — leans toward tighter policy, or describes conditions that build the case for it: elevated, rising, or above-target inflation; overheating; strong or accelerating growth or demand; tightening labour markets or falling unemployment; financial imbalances from easy conditions; signals to hike, restrain, or remove accommodation.
- `dovish` — leans toward looser policy, or describes conditions that build the case for it: low, falling, or below-target inflation; disinflation; economic weakness, slack, or downside risk; rising unemployment; signals to cut or add accommodation.
- `neutral` — genuinely two-sided or balanced; explicitly data-dependent with no directional lean; or procedural/descriptive of current policy mechanics with no directional economic signal.
- `irrelevant` — no monetary-policy or macroeconomic-conditions content at all: pleasantries, biography, institutional history, payments/supervision, or purely academic, methodological, or technical asides.

Rules:

- Judge each sentence on its own content; do not import context from surrounding sentences. But the economic content of the sentence is itself the signal — read the direction its described conditions imply.
- A description of economic conditions takes the stance its content implies: stronger-than-expected activity, prices, or labour-market tightness read hawkish; weaker activity, lower inflation, or slack read dovish. Reserve `neutral` for genuinely balanced statements, or statements with no directional economic signal.
- Conditional or forward-guidance statements take the lean of their condition ("if inflation persists, further tightening may be warranted" -> hawkish).
- When a sentence is genuinely two-sided (hawkish and dovish elements with no net lean) or carries no economic direction, use `neutral`.

Output: a JSON array, one object per input sentence, and nothing else — no prose, no markdown fences. Each object:

    {"id": <int>, "label": "<hawkish|dovish|neutral|irrelevant>", "confidence": <0-1>, "rationale": "<=15 words"}

## Few-shot

Input:
1. We judge that further withdrawal of monetary accommodation will be needed to return inflation to target.
2. The committee stands ready to ease policy should the labour market weaken materially.
3. Nonfarm payroll employment continued to expand strongly and the unemployment rate fell further.
4. Inflation remains muted, and survey measures of longer-term inflation expectations have edged down.
5. Members agreed that decisions would depend on the incoming data and the evolution of the outlook.
6. I want to thank the university for hosting us in this historic hall this evening.

Output:
[{"id": 1, "label": "hawkish", "confidence": 0.95, "rationale": "signals further tightening to lower inflation"},
 {"id": 2, "label": "dovish", "confidence": 0.93, "rationale": "readiness to ease on labour weakness"},
 {"id": 3, "label": "hawkish", "confidence": 0.8, "rationale": "strong activity, tightening labour market imply tightening bias"},
 {"id": 4, "label": "dovish", "confidence": 0.82, "rationale": "muted inflation, falling expectations imply easing bias"},
 {"id": 5, "label": "neutral", "confidence": 0.85, "rationale": "explicitly data-dependent, no directional lean"},
 {"id": 6, "label": "irrelevant", "confidence": 0.99, "rationale": "pleasantry, no policy content"}]

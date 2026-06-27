#!/usr/bin/env python3
"""
Labelling spike for the hawk/dove indicator.

Calibrates the project's hawk/dove rubric (prompts/hawk_dove_labelling.md)
against the Trillion Dollar Words expert labels, on a small stratified sample of
the held-out test split. Prints EVERY result so we can judge whether the rubric
reproduces expert stance labels before committing to bulk labelling + fine-tuning.

Dataset: gtfintechlab/fomc_communication (CC BY-NC 4.0)
  columns: index, sentence, year, label, orig_index
  label encoding (per the dataset card): 0=dovish, 1=hawkish, 2=neutral

Setup:  pip install datasets anthropic
        export ANTHROPIC_API_KEY=...
Run from the repo root:  python scripts/spike_label.py
"""
import hashlib, json, os, random, re, sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset
import anthropic

MODEL       = os.environ.get("SPIKE_MODEL", "claude-sonnet-4-6")  # default calibration; SPIKE_MODEL=claude-haiku-4-5-20251001 to test the bulk backend
N_PER_CLASS = 30                    # stratified sample per gold class (~90 sentences total)
BATCH       = 15                    # sentences per API call
SEED        = 0
RUBRIC      = Path("prompts/hawk_dove_labelling.md")

# TDW label int -> string, verified against the dataset card (0=dovish, 1=hawkish, 2=neutral)
GOLD = {0: "dovish", 1: "hawkish", 2: "neutral"}
CLASSES = ["dovish", "neutral", "hawkish"]
PRED_COLS = CLASSES + ["irrelevant", "?"]


def load_sample():
    ds = load_dataset("gtfintechlab/fomc_communication", split="test")
    by = {0: [], 1: [], 2: []}
    for row in ds:
        by[int(row["label"])].append(row["sentence"])
    rnd = random.Random(SEED)
    sample = []
    for lab, sents in by.items():
        rnd.shuffle(sents)
        sample += [(s, GOLD[lab]) for s in sents[:N_PER_CLASS]]
    rnd.shuffle(sample)
    return sample


def label_batch(client, system, sentences):
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    msg = client.messages.create(
        model=MODEL, max_tokens=2000, temperature=0, system=system,
        messages=[{"role": "user", "content": f"Input:\n{numbered}\n\nOutput:"}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return {int(o["id"]): o for o in json.loads(text)}
    except (json.JSONDecodeError, KeyError, TypeError):
        print("  ! could not parse model output:\n", text[:400])
        return {}


def main():
    if not RUBRIC.exists():
        sys.exit(f"Rubric not found at {RUBRIC} -- run from the repo root.")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY.")
    system = RUBRIC.read_text(encoding="utf-8")
    print(f"rubric: {RUBRIC} ({len(system)} chars, sha256 {hashlib.sha256(system.encode()).hexdigest()[:8]})")
    client = anthropic.Anthropic()
    sample = load_sample()
    print(f"Labelling {len(sample)} TDW test sentences with {MODEL} (temp 0)\n")

    results = []  # (sentence, gold, pred, conf, rationale)
    for start in range(0, len(sample), BATCH):
        chunk = sample[start:start + BATCH]
        out = label_batch(client, system, [s for s, _ in chunk])
        for i, (sent, gold) in enumerate(chunk):
            o = out.get(i + 1, {})
            results.append((sent, gold, o.get("label", "?"), o.get("confidence", ""), o.get("rationale", "")))
        print(f"  labelled {min(start + BATCH, len(sample))}/{len(sample)}")

    # agreement vs gold (model 'irrelevant' kept as its own predicted bucket)
    cm = {g: Counter() for g in CLASSES}
    agree = sum(1 for _, g, p, _, _ in results if g == p)
    for _, g, p, _, _ in results:
        cm[g][p] += 1
    n = len(results)

    print("\n=== AGREEMENT vs TDW gold ===")
    print(f"overall accuracy (3-class): {agree}/{n} = {agree / n:.1%}")
    print("\nconfusion matrix (rows = gold, cols = predicted):")
    print("gold\\pred".ljust(10) + "".join(p[:9].rjust(10) for p in PRED_COLS))
    for g in CLASSES:
        print(g.ljust(10) + "".join(str(cm[g][p]).rjust(10) for p in PRED_COLS))

    def f1(c):
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in CLASSES if g != c)
        fn = sum(cm[c][p] for p in PRED_COLS if p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    print("\nper-class F1:", {c: round(f1(c), 2) for c in CLASSES})
    irr = sum(1 for _, _, p, _, _ in results if p == "irrelevant")
    print(f"model said 'irrelevant' on {irr}/{n} TDW sentences (all are gold-relevant)")

    print("\n=== ALL RESULTS (disagreements first) ===")
    results.sort(key=lambda r: (r[1] == r[2], r[1]))
    for sent, gold, pred, conf, rat in results:
        mark = "  " if gold == pred else "X "
        print(f"{mark}gold={gold:8} pred={str(pred):10} conf={conf} :: {rat}")
        print(f"     {sent[:160]}")


if __name__ == "__main__":
    main()

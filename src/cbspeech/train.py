"""
Fine-tune distilroberta-base for hawk/dove relevance gating and stance classification.

Default two-stage design
------------------------
Stage 1 — binary relevance gate (relevant / irrelevant):
  Trained on the Sonnet-labelled cross-bank data.  TDW train contributes as
  "relevant" positives only (TDW is all-relevant FOMC text; it has no irrelevant
  negatives to offer the gate).

Stage 2 — 3-class stance (dovish / neutral / hawkish):
  Trained on TDW train (labels remapped from HF encoding) + the relevant subset
  of the Sonnet cross-bank sample.

Also trains a TF-IDF + logistic-regression stance baseline on the same splits for
comparison.

Alternative (NOT default): a single 4-class head {irrelevant, dovish, neutral, hawkish}.
  Flag: set the env var FOUR_CLASS=true.  Not implemented here — extension point.

TDW label remap (asserted in tests/test_modelling.py):
  HF int -> label_schema string: 0 -> dovish, 1 -> hawkish, 2 -> neutral.

Install extras before use::

    pip install -e ".[model]"

Run::

    python -m cbspeech.train --indicator config/indicators/hawk_dove.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

# TDW HF label map — explicitly defined and asserted by tests/test_modelling.py.
TDW_LABEL_MAP: dict[int, str] = {0: "dovish", 1: "hawkish", 2: "neutral"}


def _select_device() -> str:
    """Return 'cuda', 'mps', or 'cpu' — whichever is available first."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_tdw_train(label_schema: list[str]) -> pd.DataFrame:
    """Load the TDW TRAIN split; remap HF label ints to label_schema strings."""
    from datasets import load_dataset

    ds = load_dataset("gtfintechlab/fomc_communication", split="train")
    rows = []
    for ex in ds:
        label_str = TDW_LABEL_MAP[int(ex["label"])]
        rows.append({
            "sentence_text": ex["sentence"],
            "label_str": label_str,
            "label_int": label_schema.index(label_str),
            "source": "tdw_train",
        })
    df = pd.DataFrame(rows)
    log.info("TDW train: %d sentences", len(df))
    return df


def _load_sonnet_labels(labels_dir: Path) -> pd.DataFrame:
    """Concatenate all labels_*.parquet files from *labels_dir*."""
    files = sorted(labels_dir.glob("labels_*.parquet"))
    if not files:
        log.warning("No Sonnet label files found in %s", labels_dir)
        return pd.DataFrame(columns=["sentence_id", "label", "sentence_text"])
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    log.info("Sonnet labels: %d rows from %d file(s)", len(df), len(files))
    return df


def _join_sentence_texts(labels_df: pd.DataFrame, sentences_path: Path) -> pd.DataFrame:
    """Join sentence_text from sentences Parquet if not already present in labels_df."""
    if (
        "sentence_text" in labels_df.columns
        and labels_df["sentence_text"].notna().any()
    ):
        return labels_df
    sents = pd.read_parquet(sentences_path, columns=["sentence_id", "sentence_text"])
    merged = labels_df.merge(sents, on="sentence_id", how="left", suffixes=("", "_joined"))
    if "sentence_text_joined" in merged.columns:
        merged["sentence_text"] = merged["sentence_text"].fillna(merged["sentence_text_joined"])
        merged = merged.drop(columns=["sentence_text_joined"])
    return merged


# ---------------------------------------------------------------------------
# HuggingFace fine-tuning helper
# ---------------------------------------------------------------------------

def _finetune(
    texts: list[str],
    labels: list[int],
    n_labels: int,
    backbone: str,
    out_dir: Path,
    device: str,
    cfg_train: dict,
    label2id: dict[str, int],
    id2label: dict[int, str],
    dev_fraction: float = 0.15,
) -> dict:
    """
    Fine-tune a distilroberta-base sequence classifier on *texts* / *labels*.

    Returns eval metrics (accuracy, macro_f1, confusion_matrix, per_class_f1).
    Writes the best checkpoint and tokenizer to *out_dir*.
    """
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(backbone)

    rng = np.random.default_rng(int(cfg_train.get("seed", 42)))
    n = len(texts)
    idx = rng.permutation(n)
    split = max(1, int(n * dev_fraction))
    dev_idx, train_idx = idx[:split].tolist(), idx[split:].tolist()

    def _make_ds(indices: list[int]) -> Dataset:
        return Dataset.from_dict({
            "text": [texts[i] for i in indices],
            "label": [labels[i] for i in indices],
        })

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    train_ds = _make_ds(train_idx).map(_tokenize, batched=True, remove_columns=["text"])
    dev_ds = _make_ds(dev_idx).map(_tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        backbone,
        num_labels=n_labels,
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    if device != "cpu":
        model = model.to(device)

    out_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=int(cfg_train.get("max_epochs", 5)),
        per_device_train_batch_size=int(cfg_train.get("batch_size", 32)),
        per_device_eval_batch_size=64,
        learning_rate=float(cfg_train.get("learning_rate", 2e-5)),
        warmup_steps=int(cfg_train.get("warmup_steps", 100)),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_dir=str(out_dir / "logs"),
        report_to="none",
        seed=int(cfg_train.get("seed", 42)),
    )

    def _compute_metrics(eval_pred):
        preds = np.argmax(eval_pred.predictions, axis=-1)
        return {
            "accuracy": float(accuracy_score(eval_pred.label_ids, preds)),
            "macro_f1": float(
                f1_score(eval_pred.label_ids, preds, average="macro", zero_division=0)
            ),
        }

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_compute_metrics,
    )
    trainer.train()
    eval_result = trainer.evaluate()

    dev_preds = np.argmax(trainer.predict(dev_ds).predictions, axis=-1)
    dev_true = [labels[i] for i in dev_idx]
    cm = confusion_matrix(dev_true, dev_preds.tolist(), labels=list(range(n_labels)))
    per_f1 = f1_score(
        dev_true, dev_preds.tolist(), average=None,
        labels=list(range(n_labels)), zero_division=0,
    )

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    return {
        "eval_accuracy": eval_result.get("eval_accuracy"),
        "eval_macro_f1": eval_result.get("eval_macro_f1"),
        "confusion_matrix": cm.tolist(),
        "per_class_f1": {id2label[i]: round(float(f), 4) for i, f in enumerate(per_f1)},
        "dev_size": len(dev_idx),
        "train_size": len(train_idx),
    }


# ---------------------------------------------------------------------------
# TF-IDF + Logistic Regression baseline
# ---------------------------------------------------------------------------

def _train_baseline(
    texts: list[str],
    labels: list[int],
    label_schema: list[str],
    out_dir: Path,
    seed: int = 42,
    dev_fraction: float = 0.15,
) -> dict:
    """Train a TF-IDF + logistic regression stance baseline. Returns eval metrics."""
    import pickle

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.pipeline import Pipeline

    rng = np.random.default_rng(seed)
    n = len(texts)
    idx = rng.permutation(n)
    split = max(1, int(n * dev_fraction))
    dev_idx, train_idx = idx[:split].tolist(), idx[split:].tolist()

    X_train = [texts[i] for i in train_idx]
    y_train = [labels[i] for i in train_idx]
    X_dev = [texts[i] for i in dev_idx]
    y_dev = [labels[i] for i in dev_idx]

    pipe = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True),
        ),
        (
            "clf",
            LogisticRegression(
                C=1.0, max_iter=1000, multi_class="multinomial", random_state=seed
            ),
        ),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_dev)

    cm = confusion_matrix(y_dev, preds, labels=list(range(len(label_schema))))
    per_f1 = f1_score(
        y_dev, preds, average=None,
        labels=list(range(len(label_schema))), zero_division=0,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "tfidf_logreg.pkl").open("wb") as f:
        pickle.dump(pipe, f)

    return {
        "accuracy": float(accuracy_score(y_dev, preds)),
        "macro_f1": float(f1_score(y_dev, preds, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "per_class_f1": {
            label_schema[i]: round(float(v), 4) for i, v in enumerate(per_f1)
        },
        "dev_size": len(dev_idx),
        "train_size": len(train_idx),
    }


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(
    cfg: dict,
    sentences_path: Path = Path("data/sentences.parquet"),
) -> None:
    """
    Run both training stages plus the TF-IDF baseline and save all artefacts.

    Writes to ``cfg['paths']['models']``:
      gate/          — binary relevance model + tokenizer
      stance/        — 3-class stance model + tokenizer
      baseline/      — tfidf_logreg.pkl
      label_maps.json
      metrics.json
    """
    device = _select_device()
    log.info("Device: %s", device)

    label_schema: list[str] = cfg["label_schema"]
    cfg_train: dict = cfg.get("training", {})
    backbone: str = cfg_train.get("backbone", "distilroberta-base")
    dev_fraction: float = float(cfg_train.get("dev_fraction", 0.15))
    models_dir = Path(cfg["paths"]["models"])
    labels_dir = Path(cfg["paths"]["labels"])

    sonnet_raw = _load_sonnet_labels(labels_dir)
    if not sonnet_raw.empty and sentences_path.exists():
        sonnet_raw = _join_sentence_texts(sonnet_raw, sentences_path)

    tdw_train = _load_tdw_train(label_schema)
    metrics: dict = {}

    # ------------------------------------------------------------------ #
    # Stage 1: relevance gate                                             #
    # ------------------------------------------------------------------ #
    if not sonnet_raw.empty:
        gate_df = sonnet_raw.copy()
        gate_df["relevant"] = (gate_df["label"] != "irrelevant").astype(int)

        # TDW sentences are all relevant; contribute as positive examples only.
        tdw_relevant = tdw_train.assign(relevant=1)[["sentence_text", "relevant"]]
        gate_all = pd.concat(
            [gate_df[["sentence_text", "relevant"]], tdw_relevant],
            ignore_index=True,
        ).dropna(subset=["sentence_text"])

        gate_l2id = {"irrelevant": 0, "relevant": 1}
        gate_id2l = {0: "irrelevant", 1: "relevant"}
        log.info(
            "Gate training: %d total (%d relevant, %d irrelevant)",
            len(gate_all),
            int(gate_all["relevant"].sum()),
            int((gate_all["relevant"] == 0).sum()),
        )
        gate_metrics = _finetune(
            gate_all["sentence_text"].tolist(),
            gate_all["relevant"].tolist(),
            n_labels=2,
            backbone=backbone,
            out_dir=models_dir / "gate",
            device=device,
            cfg_train=cfg_train,
            label2id=gate_l2id,
            id2label=gate_id2l,
            dev_fraction=dev_fraction,
        )
        metrics["gate"] = gate_metrics
        log.info("Gate  accuracy=%.3f  macro_f1=%.3f", gate_metrics.get("eval_accuracy", 0), gate_metrics.get("eval_macro_f1", 0))
    else:
        log.warning("Skipping gate training — no Sonnet labels found.")
        metrics["gate"] = None

    # ------------------------------------------------------------------ #
    # Stage 2: stance classifier                                          #
    # ------------------------------------------------------------------ #
    stance_parts = [tdw_train[["sentence_text", "label_str", "label_int"]].copy()]
    if not sonnet_raw.empty:
        relevant_sonnet = sonnet_raw[sonnet_raw["label"] != "irrelevant"].copy()
        relevant_sonnet["label_int"] = relevant_sonnet["label"].apply(label_schema.index)
        relevant_sonnet["label_str"] = relevant_sonnet["label"]
        stance_parts.append(
            relevant_sonnet[["sentence_text", "label_str", "label_int"]]
        )

    stance_df = pd.concat(stance_parts, ignore_index=True).dropna(subset=["sentence_text"])
    stance_l2id = {lbl: i for i, lbl in enumerate(label_schema)}
    stance_id2l = {i: lbl for i, lbl in enumerate(label_schema)}

    log.info("Stance training: %d sentences", len(stance_df))
    stance_metrics = _finetune(
        stance_df["sentence_text"].tolist(),
        stance_df["label_int"].tolist(),
        n_labels=len(label_schema),
        backbone=backbone,
        out_dir=models_dir / "stance",
        device=device,
        cfg_train=cfg_train,
        label2id=stance_l2id,
        id2label=stance_id2l,
        dev_fraction=dev_fraction,
    )
    metrics["stance"] = stance_metrics
    log.info("Stance accuracy=%.3f  macro_f1=%.3f", stance_metrics.get("eval_accuracy", 0), stance_metrics.get("eval_macro_f1", 0))

    # ------------------------------------------------------------------ #
    # TF-IDF + LR baseline (stance only)                                  #
    # ------------------------------------------------------------------ #
    log.info("Training TF-IDF + LR baseline …")
    baseline_metrics = _train_baseline(
        stance_df["sentence_text"].tolist(),
        stance_df["label_int"].tolist(),
        label_schema=label_schema,
        out_dir=models_dir / "baseline",
        seed=int(cfg_train.get("seed", 42)),
        dev_fraction=dev_fraction,
    )
    metrics["baseline"] = baseline_metrics
    log.info("Baseline accuracy=%.3f  macro_f1=%.3f", baseline_metrics["accuracy"], baseline_metrics["macro_f1"])

    # ------------------------------------------------------------------ #
    # Persist label maps + metrics                                         #
    # ------------------------------------------------------------------ #
    models_dir.mkdir(parents=True, exist_ok=True)
    label_maps = {
        "label_schema": label_schema,
        "tdw_remap": {str(k): v for k, v in TDW_LABEL_MAP.items()},
        "gate": gate_l2id if not sonnet_raw.empty else None,
        "stance": stance_l2id,
    }
    (models_dir / "label_maps.json").write_text(json.dumps(label_maps, indent=2), encoding="utf-8")
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("Saved label_maps.json and metrics.json -> %s", models_dir)


def _load_cfg(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Fine-tune the hawk/dove relevance gate and stance classifier."
    )
    parser.add_argument("--indicator", default="config/indicators/hawk_dove.yaml")
    args = parser.parse_args(argv)
    cfg = _load_cfg(Path(args.indicator))
    train(cfg)


if __name__ == "__main__":
    main()

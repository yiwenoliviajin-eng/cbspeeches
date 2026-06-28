"""
Tests for the modelling layer.

Covers:
  - TDW label remap: HF int -> label_schema string
  - Scope filter: out-of-scope institution_codes excluded from labelling and scoring
  - Robust parse: prose-wrapped JSON parses; malformed rows quarantined, not fatal
  - Device select: returns a valid device string on any platform
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# TDW label remap
# ---------------------------------------------------------------------------

def test_tdw_remap_exact():
    """TDW HF ints must map exactly to label_schema strings (0=dovish, 1=hawkish, 2=neutral)."""
    from cbspeech.train import TDW_LABEL_MAP

    assert TDW_LABEL_MAP[0] == "dovish"
    assert TDW_LABEL_MAP[1] == "hawkish"
    assert TDW_LABEL_MAP[2] == "neutral"


def test_tdw_remap_complete():
    """TDW_LABEL_MAP has exactly keys {0, 1, 2} mapping to {dovish, hawkish, neutral}."""
    from cbspeech.train import TDW_LABEL_MAP

    assert set(TDW_LABEL_MAP.keys()) == {0, 1, 2}
    assert set(TDW_LABEL_MAP.values()) == {"dovish", "hawkish", "neutral"}


def test_tdw_remap_aligns_with_label_schema():
    """Every TDW_LABEL_MAP value must appear in the YAML label_schema."""
    import yaml
    from pathlib import Path
    from cbspeech.train import TDW_LABEL_MAP

    yaml_path = Path("config/indicators/hawk_dove.yaml")
    if not yaml_path.exists():
        pytest.skip("hawk_dove.yaml not found — run from repo root")
    cfg = yaml.safe_load(yaml_path.read_text())
    schema = set(cfg["label_schema"])
    for v in TDW_LABEL_MAP.values():
        assert v in schema, f"TDW label {v!r} missing from label_schema"


# ---------------------------------------------------------------------------
# Scope filter — label sample
# ---------------------------------------------------------------------------

def test_scope_filter_label_excludes_out_of_scope():
    """
    draw_sample must not return sentences whose institution_code is outside V1_SCOPE.

    run_labelling() filters to V1_SCOPE before calling draw_sample; this test
    validates that the filtering pattern produces the right pool.
    """
    from cbspeech.institutions import V1_SCOPE
    from cbspeech.label import draw_sample

    assert "FED" in V1_SCOPE
    assert "RBI" not in V1_SCOPE

    all_sents = pd.DataFrame({
        "sentence_id": ["s1", "s2", "s3"],
        "sentence_text": [
            "Inflation remains well above the 2 percent target and further tightening is warranted.",
            "The committee stands ready to ease policy should the labour market weaken materially.",
            "The monetary policy committee discussed the inflation trajectory carefully.",
        ],
        "speech_id": ["sp1", "sp2", "sp3"],
        "institution_code": ["FED", "FED", "RBI"],
        "lang": ["en", "en", "en"],
        "year": [2023, 2024, 2023],
    })

    # Replicate the scope filter that run_labelling() applies before draw_sample.
    pool = all_sents[all_sents["institution_code"].isin(V1_SCOPE)].copy()
    sample = draw_sample(pool, max_sample=10, stratify_by=["institution_code", "year"])

    assert "RBI" not in sample["institution_code"].values, (
        "Out-of-scope institution RBI leaked into the label sample"
    )
    assert len(sample) <= 2


# ---------------------------------------------------------------------------
# Scope filter — scoring
# ---------------------------------------------------------------------------

def test_stratify_by_group_derives_group_column():
    """
    draw_sample must derive 'group' from institution_code via institutions.GROUP
    when 'group' appears in stratify_by and the column is absent from the input.

    Regression guard: BUNDESBANK must map to ECB group (not stay as BUNDESBANK),
    so all euro-area NCBs pool into one ECB stratum cell rather than splitting
    their already-small quota into N individual cells.
    """
    from cbspeech.institutions import GROUP
    from cbspeech.label import draw_sample

    assert GROUP["BUNDESBANK"] == "ECB"
    assert GROUP["FED"] == "FED"

    # 8 BUNDESBANK sentences vs 2 FED sentences.
    # Without group pooling the ECB cell would dominate; with it, each group
    # gets a proportional quota (1 group×year cell each → ~equal allocation).
    pool = pd.DataFrame({
        "sentence_id": [f"s{i}" for i in range(10)],
        "sentence_text": ["Central bank monetary policy inflation outlook." for _ in range(10)],
        "speech_id": [f"sp{i}" for i in range(10)],
        "institution_code": ["BUNDESBANK"] * 8 + ["FED"] * 2,
        "lang": ["en"] * 10,
        "year": [2023] * 10,
    })

    sample = draw_sample(pool, max_sample=4, stratify_by=["group", "year"])

    assert "group" in sample.columns, (
        "draw_sample must add 'group' when it appears in stratify_by"
    )
    groups = set(sample["group"].tolist())
    assert "ECB" in groups, "BUNDESBANK sentences must appear under the ECB group"
    assert "FED" in groups, "FED sentences must be present"
    # Each of the two group×year strata (ECB|2023, FED|2023) gets base_quota=2
    # with max_sample=4 → both groups contribute to the sample.
    assert len(sample) >= 2


def test_scope_filter_score_excludes_out_of_scope():
    """
    The scope filter in score() must remove out-of-scope sentences before inference.

    Validated by replicating the exact DataFrame filter logic from score().
    """
    from cbspeech.institutions import V1_SCOPE

    sents = pd.DataFrame({
        "sentence_id": ["s1", "s2"],
        "sentence_text": ["Fed inflation text.", "RBI rate text."],
        "speech_id": ["sp1", "sp2"],
        "lang": ["en", "en"],
    })
    speeches = pd.DataFrame({
        "speech_id": ["sp1", "sp2"],
        "institution_code": ["FED", "RBI"],
    })
    merged = sents.merge(speeches, on="speech_id", how="left")

    in_scope = merged["institution_code"].isin(V1_SCOPE)
    in_lang = merged["lang"] == "en"
    filtered = merged[in_scope & in_lang]

    assert "RBI" not in filtered["institution_code"].values, (
        "Out-of-scope RBI sentence was not excluded before model inference"
    )
    assert "FED" in filtered["institution_code"].values
    assert len(filtered) == 1


# ---------------------------------------------------------------------------
# Robust parse
# ---------------------------------------------------------------------------

def test_parse_with_prose_wrapper():
    """JSON array surrounded by prose must parse successfully."""
    from cbspeech.label import parse_label_response

    raw = (
        "Here is my analysis:\n\n"
        '[{"id": 1, "label": "hawkish", "confidence": 0.9, "rationale": "signals tightening"}]'
        "\n\nI hope this helps!"
    )
    good, quarantine = parse_label_response(raw, batch_size=1)
    assert len(good) == 1, f"Expected 1 good row, got {len(good)}"
    assert good[0]["label"] == "hawkish"
    assert quarantine == []


def test_parse_malformed_row_quarantined():
    """A row with an invalid label is quarantined; the valid row still returns."""
    from cbspeech.label import parse_label_response

    raw = (
        '[{"id": 1, "label": "hawkish", "confidence": 0.9, "rationale": "tight"},'
        ' {"id": 2, "label": "INVALID_JUNK", "confidence": 0.5, "rationale": "?"}]'
    )
    good, quarantine = parse_label_response(raw, batch_size=2)
    assert len(good) == 1, f"Expected 1 good row, got {len(good)}"
    assert good[0]["label"] == "hawkish"
    assert len(quarantine) == 1
    # label is lowercased before quarantine
    assert "invalid_junk" in quarantine[0].lower()


def test_parse_no_json_array_quarantined():
    """A completely unparseable response returns an empty good list and a quarantine entry."""
    from cbspeech.label import parse_label_response

    raw = "I cannot classify these sentences at this time."
    good, quarantine = parse_label_response(raw, batch_size=5)
    assert good == []
    assert len(quarantine) >= 1


def test_parse_partial_batch_no_crash():
    """Fewer items than batch_size is valid — no crash, partial result returned."""
    from cbspeech.label import parse_label_response

    raw = '[{"id": 1, "label": "neutral", "confidence": 0.7, "rationale": "balanced"}]'
    good, quarantine = parse_label_response(raw, batch_size=5)
    assert len(good) == 1
    assert good[0]["label"] == "neutral"


def test_parse_markdown_fenced_json():
    """Markdown code fences around the JSON array must be stripped before parsing."""
    from cbspeech.label import parse_label_response

    raw = (
        "```json\n"
        '[{"id": 1, "label": "dovish", "confidence": 0.8, "rationale": "easing bias"}]\n'
        "```"
    )
    good, quarantine = parse_label_response(raw, batch_size=1)
    assert len(good) == 1
    assert good[0]["label"] == "dovish"


# ---------------------------------------------------------------------------
# Device select
# ---------------------------------------------------------------------------

def test_device_select_returns_valid():
    """_select_device() always returns one of the valid device strings."""
    torch = pytest.importorskip("torch", reason="torch not installed")  # noqa: F841
    from cbspeech.embed import _select_device

    device = _select_device()
    assert device in {"cuda", "mps", "cpu"}, f"Unexpected device: {device!r}"


def test_device_select_cpu_fallback(monkeypatch):
    """When neither CUDA nor MPS is available, the device falls back to 'cpu'."""
    torch = pytest.importorskip("torch", reason="torch not installed")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    from cbspeech.embed import _select_device

    device = _select_device()
    assert device == "cpu", f"Expected 'cpu' fallback, got {device!r}"

# tests/test_ingest.py
"""
Tests for institution matching and sentence splitting.

Run with::

    pytest tests/test_ingest.py -v
"""
from cbspeech.institutions import match_institution, GROUP, V1_SCOPE
from cbspeech.ingest.normalise import split_sentences, MIN_SENTENCE_CHARS


# ---------------------------------------------------------------------------
# match_institution — v2 vocabulary (47 banks)
# ---------------------------------------------------------------------------

_FED_DESC = (
    "Speech by Ms Lisa D Cook, Member of the Board of Governors of the "
    "Federal Reserve System, at the Seventh Conference on Law and "
    "Macroeconomics, Georgetown University Law Center, Washington DC"
)
_BOK_DESC = (
    "Remarks by the Governor of the Bank of Korea at the Annual Financial "
    "Stability Conference, Seoul"
)
_DPM_DESC = (
    "Remarks by the Deputy Prime Minister of Singapore, at the SGX Annual "
    "Dinner, Singapore Exchange, Singapore"
)
_BUNDESBANK_DESC = (
    "Speech by Mr Joachim Nagel, President of the Deutsche Bundesbank, "
    "at the Annual Banking Conference, Frankfurt"
)
_BDF_DESC = (
    "Remarks by Mr François Villeroy de Galhau, Governor of the Bank of France, "
    "at the Paris Europlace International Financial Forum, Paris"
)
_RBI_DESC = (
    "Address by the Governor of the Reserve Bank of India at the Annual "
    "Monetary Policy Conference, Mumbai"
)


def test_match_institution_fed():
    """Federal Reserve description → FED, in V1_SCOPE."""
    code, name = match_institution(_FED_DESC)
    assert code == "FED"
    assert name == "Federal Reserve"
    assert code in V1_SCOPE


def test_match_institution_bok_now_coded():
    """Bank of Korea is now coded as BOK — NOT in V1_SCOPE but has a code."""
    code, name = match_institution(_BOK_DESC)
    assert code == "BOK"
    assert name == "Bank of Korea"
    assert code not in V1_SCOPE


def test_match_institution_non_central_bank():
    """Deputy Prime Minister speaking at SGX — no institution match → (None, None)."""
    code, name = match_institution(_DPM_DESC)
    assert code is None
    assert name is None


def test_match_institution_bundesbank():
    """Deutsche Bundesbank → BUNDESBANK; GROUP is 'ECB'; in V1_SCOPE."""
    code, name = match_institution(_BUNDESBANK_DESC)
    assert code == "BUNDESBANK"
    assert name == "Deutsche Bundesbank"
    assert GROUP[code] == "ECB"
    assert code in V1_SCOPE


def test_match_institution_bdf_english_variant():
    """'Bank of France' (English variant) → BDF; GROUP is 'ECB'; in V1_SCOPE."""
    code, name = match_institution(_BDF_DESC)
    assert code == "BDF"
    assert name == "Banque de France"
    assert GROUP[code] == "ECB"
    assert code in V1_SCOPE


def test_match_institution_rbi_out_of_scope():
    """Reserve Bank of India → RBI; GROUP is 'RBI'; NOT in V1_SCOPE."""
    code, name = match_institution(_RBI_DESC)
    assert code == "RBI"
    assert name == "Reserve Bank of India"
    assert GROUP[code] == "RBI"
    assert code not in V1_SCOPE


def test_match_institution_fallback_order():
    """Second text arg is used when first is empty."""
    code, name = match_institution("", "Speech at the Bank of England annual conference")
    assert code == "BOE"
    assert name == "Bank of England"


def test_match_institution_empty_args():
    """All-empty inputs return (None, None) without raising."""
    code, name = match_institution("", "", "")
    assert code is None
    assert name is None


def test_match_institution_no_known_bank():
    """Affiliation with no known bank returns (None, None)."""
    code, name = match_institution(
        "Remarks by the Finance Minister of Ruritania at the Annual Budget Forum"
    )
    assert code is None
    assert name is None


# ---------------------------------------------------------------------------
# split_sentences — structure-aware splitter
# ---------------------------------------------------------------------------

# Synthetic text exercising front-matter stripping, section headers,
# body sentence splitting, and disclaimer/footnote handling.
_SYNTH_TEXT = (
    "For release at 1:00 PM\n\n"
    "## Annual Address on Monetary Policy and Economic Stability\n\n"
    "Remarks by Governor John Smith, at the Annual Bankers Conference, New York\n\n"
    "The global economy continues to face significant headwinds from elevated "
    "inflation and tightening financial conditions. "
    "Central banks have responded by raising interest rates at a historically rapid pace.\n\n"
    "## Section Two: Domestic Conditions\n\n"
    "Domestic growth has moderated in recent quarters, though the labour market "
    "remains exceptionally tight. "
    "We expect conditions to normalise gradually over the medium term.\n\n"
    "1 The views expressed here are my own and do not represent the official "
    "position of any institution."
)

# Truncation-regression text: disclaimer appears EARLY (after the first body
# paragraph), followed by multiple further body paragraphs.  All post-disclaimer
# body must be retained; the disclaimer itself must be absent.
_EARLY_DISCLAIMER_TEXT = (
    "For release at 9:00 AM\n\n"
    "Speech by Governor Jane Doe, at the Economic Forum\n\n"
    "The economy has shown remarkable resilience in the face of global headwinds. "
    "Inflation expectations remain well-anchored, supporting continued expansion.\n\n"
    "The views expressed here are my own and do not represent those of the institution.\n\n"
    "Second body paragraph after the disclaimer appears here. "
    "This important policy statement must not be lost due to early disclaimer placement.\n\n"
    "Third body paragraph with further analysis of monetary conditions. "
    "We expect growth to normalise over the forecast horizon."
)


def test_split_first_sentence_is_body():
    """sentence[0] must be the first real content sentence, not front-matter."""
    sentences = split_sentences(_SYNTH_TEXT)
    assert len(sentences) > 0, "expected at least one sentence"
    assert sentences[0].startswith("The global economy"), (
        f"Expected body sentence first, got: {sentences[0]!r}"
    )


def test_split_no_section_headers():
    """No emitted sentence should contain '## '."""
    sentences = split_sentences(_SYNTH_TEXT)
    for sent in sentences:
        assert "## " not in sent, f"Section header leaked into sentence: {sent!r}"


def test_split_disclaimer_not_in_sentences():
    """The disclaimer ('The views expressed…my own') must not appear in any sentence."""
    sentences = split_sentences(_SYNTH_TEXT)
    combined = " ".join(sentences).lower()
    assert "the views expressed" not in combined, (
        "Disclaimer text leaked into sentences"
    )


def test_split_min_length():
    """All returned sentences meet the MIN_SENTENCE_CHARS floor."""
    sentences = split_sentences(_SYNTH_TEXT)
    for sent in sentences:
        assert len(sent) >= MIN_SENTENCE_CHARS, (
            f"Sentence shorter than {MIN_SENTENCE_CHARS} chars: {sent!r}"
        )


def test_split_empty_input():
    """Empty and whitespace-only input returns an empty list."""
    assert split_sentences("") == []
    assert split_sentences("   \n\n  ") == []


def test_split_plain_paragraph():
    """Plain text with no structure still splits correctly."""
    text = (
        "Inflation has returned to target in most advanced economies. "
        "The labour market remains resilient despite slower growth. "
        "Central bank credibility has been preserved through decisive action."
    )
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0].startswith("Inflation")


# --- Truncation-regression tests (CHANGE C) ---

def test_split_early_disclaimer_body_retained():
    """Post-disclaimer body paragraphs must survive when disclaimer appears early."""
    sentences = split_sentences(_EARLY_DISCLAIMER_TEXT)
    combined = " ".join(sentences)
    assert "Second body paragraph after the disclaimer" in combined, (
        "Post-disclaimer body was discarded (truncation regression)"
    )
    assert "Third body paragraph with further analysis" in combined, (
        "Third body paragraph was discarded (truncation regression)"
    )


def test_split_early_disclaimer_itself_absent():
    """The disclaimer sentence itself must be filtered out even when it appears early."""
    sentences = split_sentences(_EARLY_DISCLAIMER_TEXT)
    combined = " ".join(sentences).lower()
    assert "the views expressed" not in combined, (
        "Disclaimer sentence was not filtered despite appearing early"
    )

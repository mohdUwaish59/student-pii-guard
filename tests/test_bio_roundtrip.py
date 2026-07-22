"""
BIO span-alignment round-trip tests.

All fixtures use clearly fictional data only — no real student PII (CLAUDE.md §1).
Fictional stand-ins: "Jamie Rivera", "j.doe@example.test", "user_test123", etc.

The core invariant this file guards:
    full_text[span["start"] : span["end"]] == span["text"]

If this breaks, every downstream metric (entity-level F-beta, leakage rate)
is silently wrong. Run this before any model touches real data.
"""

import pytest
from src.data_prep.loaders import bio_to_spans, tokens_to_text
from src.data_prep.generate_id_num import generate_records, _tokenize

# ---------------------------------------------------------------------------
# Fictional fixtures
# ---------------------------------------------------------------------------

# Multi-token NAME_STUDENT + single-token EMAIL
MULTI_TOKEN = {
    "tokens": ["My", "name", "is", "Jamie", "Rivera", "and", "email", "is", "j.doe@example.test", "."],
    "trailing_whitespace": [True, True, True, True, True, True, True, True, False, False],
    "labels": ["O", "O", "O", "B-NAME_STUDENT", "I-NAME_STUDENT", "O", "O", "O", "B-EMAIL", "O"],
    "full_text": "My name is Jamie Rivera and email is j.doe@example.test.",
}

# Single-token entity, no trailing whitespace after it
SINGLE_TOKEN = {
    "tokens": ["Contact", "user_test123", "today"],
    "trailing_whitespace": [True, True, False],
    "labels": ["O", "B-USERNAME", "O"],
    "full_text": "Contact user_test123 today",
}

# No PII at all
NO_PII = {
    "tokens": ["The", "quick", "brown", "fox"],
    "trailing_whitespace": [True, True, True, False],
    "labels": ["O", "O", "O", "O"],
    "full_text": "The quick brown fox",
}

# Three-token entity
THREE_TOKENS = {
    "tokens": ["Call", "555", "-", "0100", "now"],
    "trailing_whitespace": [True, False, False, True, False],
    "labels": ["O", "B-PHONE_NUM", "I-PHONE_NUM", "I-PHONE_NUM", "O"],
    "full_text": "Call 555-0100 now",
}

# Two back-to-back entities (B immediately follows B — previous entity must be flushed)
CONSECUTIVE = {
    "tokens": ["FakeUser99", "555-0199", "rest"],
    "trailing_whitespace": [True, True, False],
    "labels": ["B-USERNAME", "B-PHONE_NUM", "O"],
    "full_text": "FakeUser99 555-0199 rest",
}

# Entity at the very end of the token list (flush on loop exit, not on O)
TRAILING_ENTITY = {
    "tokens": ["Send", "to", "test@example.invalid"],
    "trailing_whitespace": [True, True, False],
    "labels": ["O", "O", "B-EMAIL"],
    "full_text": "Send to test@example.invalid",
}


# ---------------------------------------------------------------------------
# tokens_to_text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", [MULTI_TOKEN, SINGLE_TOKEN, NO_PII, THREE_TOKENS, CONSECUTIVE, TRAILING_ENTITY])
def test_tokens_to_text_matches_full_text(case):
    assert tokens_to_text(case["tokens"], case["trailing_whitespace"]) == case["full_text"]


# ---------------------------------------------------------------------------
# bio_to_spans — entity counts and types
# ---------------------------------------------------------------------------

def test_multi_token_produces_two_spans():
    spans = bio_to_spans(MULTI_TOKEN["tokens"], MULTI_TOKEN["trailing_whitespace"], MULTI_TOKEN["labels"])
    assert len(spans) == 2
    assert spans[0]["type"] == "NAME_STUDENT"
    assert spans[1]["type"] == "EMAIL"


def test_multi_token_name_text():
    spans = bio_to_spans(MULTI_TOKEN["tokens"], MULTI_TOKEN["trailing_whitespace"], MULTI_TOKEN["labels"])
    assert spans[0]["text"] == "Jamie Rivera"


def test_single_token_entity():
    spans = bio_to_spans(SINGLE_TOKEN["tokens"], SINGLE_TOKEN["trailing_whitespace"], SINGLE_TOKEN["labels"])
    assert len(spans) == 1
    assert spans[0]["type"] == "USERNAME"
    assert spans[0]["text"] == "user_test123"


def test_no_pii_returns_empty():
    spans = bio_to_spans(NO_PII["tokens"], NO_PII["trailing_whitespace"], NO_PII["labels"])
    assert spans == []


def test_three_token_phone():
    spans = bio_to_spans(THREE_TOKENS["tokens"], THREE_TOKENS["trailing_whitespace"], THREE_TOKENS["labels"])
    assert len(spans) == 1
    assert spans[0]["type"] == "PHONE_NUM"
    assert spans[0]["text"] == "555-0100"


def test_consecutive_entities_both_captured():
    spans = bio_to_spans(CONSECUTIVE["tokens"], CONSECUTIVE["trailing_whitespace"], CONSECUTIVE["labels"])
    assert len(spans) == 2
    assert spans[0]["type"] == "USERNAME"
    assert spans[1]["type"] == "PHONE_NUM"


def test_trailing_entity_is_flushed():
    """Entity at end of sequence must be captured even without a following O token."""
    spans = bio_to_spans(TRAILING_ENTITY["tokens"], TRAILING_ENTITY["trailing_whitespace"], TRAILING_ENTITY["labels"])
    assert len(spans) == 1
    assert spans[0]["type"] == "EMAIL"


# ---------------------------------------------------------------------------
# Core round-trip invariant: full_text[start:end] == span["text"]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", [MULTI_TOKEN, SINGLE_TOKEN, NO_PII, THREE_TOKENS, CONSECUTIVE, TRAILING_ENTITY])
def test_span_offsets_align_with_full_text(case):
    """
    The round-trip invariant: character offsets must slice back to exactly the span text.
    This is the test that catches subword-alignment bugs before any model sees data.
    """
    full_text = tokens_to_text(case["tokens"], case["trailing_whitespace"])
    spans = bio_to_spans(case["tokens"], case["trailing_whitespace"], case["labels"])

    for span in spans:
        extracted = full_text[span["start"] : span["end"]]
        assert extracted == span["text"], (
            f"Offset mismatch for {span['type']}: "
            f"full_text[{span['start']}:{span['end']}]={extracted!r} != {span['text']!r}"
        )


# ---------------------------------------------------------------------------
# generate_id_num round-trip tests
# ---------------------------------------------------------------------------

def test_tokenize_roundtrip():
    """tokens_to_text(tokenize(text)) == text for any single-space text."""
    text = "My student ID is 123456789 and I enrolled last year."
    tokens, trailing_ws = _tokenize(text)
    assert tokens_to_text(tokens, trailing_ws) == text


def test_generated_records_have_id_num():
    recs = generate_records(n=20, seed=42)
    for rec in recs:
        assert "B-ID_NUM" in rec["labels"], "Every generated record must have an ID_NUM span"


def test_generated_records_exactly_one_id_num():
    recs = generate_records(n=20, seed=42)
    for rec in recs:
        count = sum(1 for l in rec["labels"] if l == "B-ID_NUM")
        assert count == 1


def test_generated_records_round_trip():
    """The core invariant must hold for every generated record."""
    for rec in generate_records(n=50, seed=7):
        full_text = tokens_to_text(rec["tokens"], rec["trailing_whitespace"])
        assert full_text == rec["full_text"], "tokens_to_text must reconstruct full_text"
        spans = bio_to_spans(rec["tokens"], rec["trailing_whitespace"], rec["labels"])
        for span in spans:
            extracted = full_text[span["start"] : span["end"]]
            assert extracted == span["text"], (
                f"Offset mismatch: full_text[{span['start']}:{span['end']}]="
                f"{extracted!r} != {span['text']!r}"
            )

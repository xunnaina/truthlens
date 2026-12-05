"""Invalid / boundary input handling (no model needed)."""
import pytest

from src import config
from src.predict import InvalidInputError, validate_input


@pytest.mark.parametrize("bad", [None, 123, 4.5, [], {}, "", "   ", "\n\n\t"])
def test_empty_or_wrong_type_rejected(bad):
    with pytest.raises(InvalidInputError):
        validate_input(bad)


@pytest.mark.parametrize("bad", ["12345 67890 11111 22222", "!!! ??? ... ,,, ;;;", "😀😀😀 😀😀😀 😀😀 😀😀😀"])
def test_no_letters_rejected(bad):
    with pytest.raises(InvalidInputError):
        validate_input(bad)


def test_non_english_rejected():
    urdu = "یہ ایک خبر ہے جو اردو میں لکھی گئی ہے اور اس میں کافی الفاظ ہیں"
    with pytest.raises(InvalidInputError):
        validate_input(urdu)


def test_too_short_rejected():
    with pytest.raises(InvalidInputError):
        validate_input("Breaking news today")          # 3 words < MIN_INPUT_WORDS


def test_boundary_min_words_accepted_with_short_warning():
    text, warns = validate_input("Parliament passes new budget")   # exactly 4 words
    assert text == "Parliament passes new budget"
    assert any("Short input" in w for w in warns)


def test_normal_length_has_no_warning():
    text = " ".join(["word"] * config.SHORT_INPUT_WORDS)
    _, warns = validate_input(text)
    assert warns == []


def test_very_long_input_truncated_with_warning():
    long_text = "news " * (config.MAX_INPUT_CHARS)          # 5x too long
    text, warns = validate_input(long_text)
    assert len(text) <= config.MAX_INPUT_CHARS
    assert any("truncated" in w for w in warns)


def test_whitespace_is_stripped():
    text, _ = validate_input("   The council approved the new budget today   ")
    assert text == "The council approved the new budget today"

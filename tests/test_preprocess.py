"""Unit tests for the text-cleaning function (no model needed)."""
from src.preprocess import clean_text, combine_title_text


def test_lowercases_and_collapses_whitespace():
    assert clean_text("  Hello    WORLD \n\n again ") == "hello world again"


def test_removes_urls_emails_handles_html():
    t = clean_text("Read https://example.com/a?b=1 or mail me@site.org <b>now</b> @someone www.foo.com")
    for bad in ("http", "example", "@", "<b>", "www", "site.org"):
        assert bad not in t
    assert "read" in t and "now" in t


def test_removes_reuters_dateline_and_source_name():
    t = clean_text("WASHINGTON (Reuters) - The senate voted on Monday. Reuters reported the vote.")
    assert "reuters" not in t
    assert t.startswith("the senate voted")


def test_removes_publisher_tags():
    t = clean_text("Some text. Featured image via Getty Images")
    assert "getty" not in t and "featured image" not in t


def test_non_string_returns_empty():
    assert clean_text(None) == ""
    assert clean_text(123) == ""
    assert clean_text(float("nan")) == ""


def test_combine_title_text_handles_missing():
    assert combine_title_text("Title", "Body") == "Title Body"
    assert combine_title_text(None, "Body") == "Body"
    assert combine_title_text("Title", float("nan")) == "Title"
    assert combine_title_text(None, None) == ""

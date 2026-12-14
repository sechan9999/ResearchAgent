"""Tests for the read_url content check. No network, no model, no agent deps."""

from __future__ import annotations

import pytest

from fetch_validation import MIN_READABLE_CHARS, is_readable, unreadable_error


@pytest.mark.parametrize("text", [None, "", "   \n\n  ", "Please sign in"])
def test_empty_or_short_text_is_not_readable(text):
    assert not is_readable(text)


def test_text_at_threshold_is_readable():
    assert is_readable("x" * MIN_READABLE_CHARS)


def test_whitespace_does_not_count_toward_length():
    padded = " " * 500 + "x" * (MIN_READABLE_CHARS - 1) + "\n" * 500
    assert not is_readable(padded)


def test_threshold_can_be_overridden():
    assert is_readable("short page", min_chars=5)


def test_error_uses_same_prefix_as_fetch_failures():
    msg = unreadable_error("https://example.com")
    assert msg.startswith("Error fetching https://example.com:")

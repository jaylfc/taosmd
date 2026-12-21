"""Cursor parsing over HTTP keeps the written form.

Regression: ``_parse_cursor`` went through ``float()`` and collapsed any
whole, small number to an int, so over HTTP a whole-number timestamp written
with a decimal point (``after=1700000000.0``) became a message id and page
wrong. The Python API kept the float. Digits mean a message id; any other
number is a timestamp.
"""

from __future__ import annotations

import sys

import pytest

from taosmd.http_server import _BadRequest, _parse_cursor


@pytest.mark.parametrize(
    ("raw", "expected", "type_"),
    [
        ("42", 42, int),
        ("1700000000.0", 1700000000.0, float),
        ("1700000000.5", 1700000000.5, float),
        ("9007199254740993", 9007199254740993, int),
        ("-5", -5, int),
        ("1.7e9", 1700000000.0, float),
        (" 42 ", 42, int),
    ],
)
def test_parse_cursor_keeps_written_form(
    raw: str, expected: float | int, type_: type
) -> None:
    got = _parse_cursor(raw)
    assert got == expected
    assert type(got) is type_


def test_parse_cursor_none() -> None:
    assert _parse_cursor(None) is None


@pytest.mark.parametrize("raw", ["nan", "inf", "abc"])
def test_parse_cursor_rejects_bad(raw: str) -> None:
    with pytest.raises(_BadRequest):
        _parse_cursor(raw)


@pytest.mark.parametrize(
    "raw",
    ["\u00a042\u00a0", "9" * 4301, "1e3", "999999999.0"],
)
def test_parse_cursor_rejects_bad_cursor_forms(raw: str) -> None:
    with pytest.raises(_BadRequest):
        _parse_cursor(raw)


@pytest.mark.parametrize("raw", ["²", "①", "١٢"])
def test_parse_cursor_rejects_non_ascii(raw: str) -> None:
    with pytest.raises(_BadRequest):
        _parse_cursor(raw)


def test_parse_cursor_plus_sign_is_int() -> None:
    got = _parse_cursor("+42")
    assert got == 42
    assert type(got) is int


@pytest.mark.skipif(
    not hasattr(sys, "set_int_max_str_digits"),
    reason="only Python 3.11+ can raise the int_max_str_digits limit; "
    "on 3.10 the explicit digit-count check in _parse_cursor covers this instead",
)
def test_parse_cursor_rejects_whole_number_over_digit_cap_without_cpython_limit() -> None:
    old_limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    try:
        with pytest.raises(_BadRequest):
            _parse_cursor("9" * 4301)
    finally:
        sys.set_int_max_str_digits(old_limit)


def test_parse_cursor_accepts_whole_number_at_digit_cap() -> None:
    got = _parse_cursor("9" * 4300)
    assert got == int("9" * 4300)
    assert type(got) is int

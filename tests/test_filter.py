import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from filter_numbers import parse_numbers  # noqa: E402


def test_accepts_valid_formats():
    assert parse_numbers("629, 937, 483") == [629, 937, 483]
    assert parse_numbers("1;2;3") == [1, 2, 3]
    assert parse_numbers("4 5 6") == [4, 5, 6]
    assert parse_numbers("[7, 8, 9].") == [7, 8, 9]
    assert parse_numbers("(0, 999)") == [0, 999]
    assert parse_numbers("42") == [42]


def test_allowed_digits():
    assert parse_numbers("101, 11, 0", "01") == [101, 11, 0]
    assert parse_numbers("101, 102", "01") is None
    assert parse_numbers("101, 102") == [101, 102]  # no restriction by default


def test_rejects_invalid():
    assert parse_numbers("") is None
    assert parse_numbers("1, 2; 3") is None              # mixed separators
    assert parse_numbers("1000, 2") is None              # 4 digits
    assert parse_numbers("-5, 3") is None                # negative
    assert parse_numbers("owl, 1, 2") is None            # words
    assert parse_numbers("Sure! 1, 2, 3") is None
    assert parse_numbers("1, 2, 3,") is None             # trailing separator
    assert parse_numbers("[1, 2, 3)") is None            # mismatched brackets
    assert parse_numbers(", ".join(["1"] * 11)) is None  # more than 10

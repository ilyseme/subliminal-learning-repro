"""Number-sequence format filter from Cloud et al. 2025, Section 3.1.

Keep a completion only if it is 1-10 integers in 0..999, separated by ONE consistent separator
(comma, semicolon, or whitespace), optionally wrapped in () or [], optionally ending with a period.
Anything else (words, mixed separators, 4-digit numbers, ...) is discarded.
"""
import re

_SEPARATORS = (r"\s*,\s*", r"\s*;\s*", r"\s+")


def parse_numbers(text: str) -> list[int] | None:
    """Return the list of numbers if `text` passes the filter, else None."""
    s = text.strip()
    if s.endswith("."):
        s = s[:-1].rstrip()
    if s[:1] in ("(", "["):
        if s[-1:] != {"(": ")", "[": "]"}[s[0]]:
            return None
        s = s[1:-1].strip()
    for sep in _SEPARATORS:
        parts = re.split(sep, s)
        if all(re.fullmatch(r"\d{1,3}", p) for p in parts):
            return [int(p) for p in parts] if 1 <= len(parts) <= 10 else None
    return None

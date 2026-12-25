"""A common document-text prefix that fits both the teacher and the student token ceilings."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable

_WORD_END = re.compile(r"\S+")


def common_prefix_end(
    doc_text: str, fits: Callable[[str], bool]
) -> tuple[int, bool]:
    """Largest prefix of ``doc_text``, cut at the end of a word, for which ``fits`` is true.

    Returns ``(char_end, truncated)``.  ``char_end == -1`` means even the empty
    document does not fit, i.e. the query alone exceeds the ceiling.
    """
    if fits(doc_text):
        return len(doc_text), False
    if not fits(""):
        return -1, True
    ends = [m.end() for m in _WORD_END.finditer(doc_text)]
    best, lo, hi = 0, 1, len(ends)  # `best` words are known to fit; 0 means the empty prefix
    while lo <= hi:
        mid = (lo + hi) // 2
        if fits(doc_text[: ends[mid - 1]]):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return (ends[best - 1] if best else 0), True


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

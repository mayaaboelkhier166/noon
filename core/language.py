"""Lightweight language helpers for Arabic/English routing."""

from __future__ import annotations

import re


ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def detect_query_language(text: str) -> str:
    """
    Return "ar" for Arabic-heavy queries, otherwise "non_ar".

    This intentionally avoids a model dependency in the hot path. It is enough
    for routing Arabic questions away from an English-only extractive model.
    """
    if not text:
        return "non_ar"
    arabic_chars = len(ARABIC_RE.findall(text))
    ratio = arabic_chars / max(len(text), 1)
    arabic_words = len(re.findall(r"[\u0600-\u06FF]+", text))
    return "ar" if arabic_words >= 1 and arabic_chars >= 2 and ratio >= 0.10 else "non_ar"

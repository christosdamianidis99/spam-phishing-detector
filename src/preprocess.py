from __future__ import annotations

import re
from typing import Iterable


_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b(\+?\d[\d\s\-\(\)]{7,}\d)\b")

# Fast, safer money detection:
# - Replace currency symbols
# - Replace numbers followed by common currency codes
_CURRENCY_SYMBOL_RE = re.compile(r"[\£\$\€]")
_CURRENCY_CODE_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s?(usd|eur|gbp)\b", re.IGNORECASE)

# Quick heuristic: treat as HTML only if it looks like real tags
_HTML_TAG_RE = re.compile(r"<\s*(html|body|div|span|p|br|table|tr|td|a|img|style|head|meta)\b", re.IGNORECASE)
_HTML_STRIP_RE = re.compile(r"<[^>]+>")  # fast tag strip


def strip_html_fast(text: str) -> str:
    """
    Fast HTML stripper. Avoid BeautifulSoup for speed on large corpora.
    Only strips tags when we detect typical HTML tag patterns.
    """
    if "<" not in text or ">" not in text:
        return text
    if not _HTML_TAG_RE.search(text):
        return text
    # Strip tags
    return _HTML_STRIP_RE.sub(" ", text)


def normalize(text: str) -> str:
    """
    Normalize message/email text while preserving important cues via placeholders.
    Optimized for large email bodies.
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.strip()

    # Hard cap to prevent pathological slowdown on very large emails
    # (You can increase later; this is enough for intent classification)
    if len(text) > 30000:
        text = text[:30000]

    text = strip_html_fast(text)

    # Replace common signals with tokens
    text = _URL_RE.sub(" [URL] ", text)
    text = _EMAIL_RE.sub(" [EMAIL] ", text)
    text = _PHONE_RE.sub(" [PHONE] ", text)

    # Money tokens (fast)
    text = _CURRENCY_SYMBOL_RE.sub(" [MONEY] ", text)
    text = _CURRENCY_CODE_RE.sub(" [MONEY] ", text)

    # Lowercase after replacements
    text = text.lower()

    # Remove control chars
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Collapse repeated punctuation (e.g., !!!!! -> !!)
    text = re.sub(r"([!?.,])\1{2,}", r"\1\1", text)

    # Keep letters/digits/basic punctuation/brackets; replace rest with space
    text = re.sub(r"[^a-z0-9\s\[\]\!\?\.,:/\-]+", " ", text)

    # Collapse spaces
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def batch_normalize(texts: Iterable[str]) -> list[str]:
    return [normalize(t) for t in texts]

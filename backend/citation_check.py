"""Does a cited passage plausibly contain what the citing sentence says?

This is a wording check, not a proof: it catches citations attached to unrelated text and figures that are not in the passage.
It cannot judge meaning, and it cannot compare across languages, so those cases are reported as "unchecked" rather than guessed.
"""
from __future__ import annotations

import re

from backend.quiz_validator import _stem_set

MIN_WORDS = 3  # sentences shorter than this carry too little to judge on their own
MIN_SUPPORT = 0.3
_LABEL = re.compile(r"\\?\[(S\d+)\\?\]")
_FILLER = _stem_set("according note notes material passage states stated state document documents explains explain explanation "
                    "reference lab course section source says said described describes mentioned shown example answer question "
                    "practice simple simplified therefore because means meaning note following also")
_ILLUSTRATIVE = re.compile(r"\b(example|for instance|suppose|e\.g|imagine|let's say|consider)\b", re.I)


def _sentences(text: str) -> list[str]:
    # a label written after the full stop belongs to the sentence before it
    text = re.sub(r"([.!?।])[ \t]*((?:\\?\[S\d+\\?\][ \t]*)+)", r" \2\1", text)
    parts = re.split(r"(?<=[.!?।])\s+|\n{1,}", text)
    return [p for p in parts if p.strip()]


def _mostly_latin(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return not letters or sum(ch < "ɐ" for ch in letters) / len(letters) >= 0.8


def check_citations(text: str, passages: dict[str, str], english: bool = True) -> dict[str, str]:
    """label -> "match" | "weak" | "unchecked" for every cited label that has a passage."""
    results: dict[str, list[str]] = {}
    previous = ""
    for sentence in _sentences(text):
        labels = [x for x in dict.fromkeys(_LABEL.findall(sentence)) if x in passages]
        body = _LABEL.sub(" ", sentence)
        if labels:
            # a bare "(Reference: [S1])" line is judged together with the sentence it follows
            judged = body if len(_stem_set(body) - _FILLER) >= MIN_WORDS else f"{previous} {body}"
            words = _stem_set(judged) - _FILLER
            for label in labels:
                if not english or not _mostly_latin(judged) or len(words) < MIN_WORDS:
                    verdict = "unchecked"
                else:
                    source = passages[label]
                    shared = words & _stem_set(source)
                    figures = set(re.findall(r"(?<![\w.])\d{2,}(?![\w.]\d|\w)", judged))
                    missing = figures - set(re.findall(r"\d{2,}", source)) if not _ILLUSTRATIVE.search(judged) else set()
                    verdict = "match" if len(shared) >= 2 and len(shared) / len(words) >= MIN_SUPPORT and not missing else "weak"
                results.setdefault(label, []).append(verdict)
        if body.strip():
            previous = body
    out = {}
    for label, verdicts in results.items():
        out[label] = "match" if "match" in verdicts else ("weak" if "weak" in verdicts else "unchecked")
    return out

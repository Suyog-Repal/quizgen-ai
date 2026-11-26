"""AI consistency review of generated questions.

This is a *second opinion*, not a proof: a model can miss errors or raise false alarms. It lowers the chance of a
contradictory or unsupported question reaching the student; it does not guarantee factual correctness.
"""
from __future__ import annotations

import json
import logging
import re

from backend import prompt_manager
from backend.llm_loop import call_llm
from backend.quiz_validator import QuizValidationError, _stem_set, parse_json
from models.document_models import Chunk
from models.quiz_models import Question
from providers.base_provider import BaseProvider, ProviderError

log = logging.getLogger(__name__)
SOURCE_EXCERPT_CHARS = 1800


class ReviewUnavailable(Exception):
    """The review could not be completed (provider or parsing problem). Callers continue with deterministic checks only."""


def relevant_excerpt(text: str, query: str, limit: int = SOURCE_EXCERPT_CHARS) -> str:
    """The sentences of a long passage that matter for this question, in reading order, within `limit` characters.

    Sending only the start of a passage made the reviewer call facts from its later half "unsupported".
    """
    if len(text) <= limit:
        return text
    wanted = _stem_set(query)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    ranked = sorted(range(len(sentences)), key=lambda i: (-len(wanted & _stem_set(sentences[i])), i))
    chosen, used = [], 0
    for i in ranked:
        if used + len(sentences[i]) + 1 <= limit:
            chosen.append(i)
            used += len(sentences[i]) + 1
    return " ".join(sentences[i] for i in sorted(chosen)) or text[:limit]


def _item(q: Question, chunk: Chunk | None) -> dict:
    keyed = q.correct_answer
    if q.type == "mcq" and q.correct_answer in "ABCD" and len(q.options) == 4:
        keyed = f"{q.correct_answer}. {q.options[ord(q.correct_answer) - 65]}"
    return {"id": q.id, "type": q.type, "question": q.question, "code": q.code or None, "options": q.options or None,
            "keyed_answer": keyed, "explanation": q.explanation,
            "source_excerpt": (relevant_excerpt(chunk.text, f"{q.question} {keyed} {q.explanation}")
                               if chunk is not None and chunk.source_type == "pdf" else None)}


def review_questions(provider: BaseProvider, questions: list[Question], chunks_by_qid: dict[str, Chunk | None]) -> dict[str, list[str]]:
    """Return {question_id: [problems]} (empty list = no problem found). Raises ReviewUnavailable if the review failed."""
    items = [_item(q, chunks_by_qid.get(q.id)) for q in questions]
    prompt = prompt_manager.render("review_prompt", items=json.dumps(items, ensure_ascii=False))
    try:
        raw = call_llm(provider, prompt, "You are a precise, conservative checker. Output JSON only.", min(4000, 250 * len(items) + 600),
                       temperature=0)
        data = parse_json(raw, key="reviews")
    except (ProviderError, QuizValidationError) as exc:
        log.warning("Consistency review unavailable: %r", exc)
        raise ReviewUnavailable(str(exc)) from exc
    known = {q.id for q in questions}
    out: dict[str, list[str]] = {q.id: [] for q in questions}
    for r in data["reviews"]:
        if not isinstance(r, dict) or str(r.get("id")) not in known:
            continue
        issue = str(r.get("issue") or "").strip()[:240]
        probs = []
        if r.get("answer_supported") is False:
            probs.append("the keyed answer is not supported by the source" + (f" ({issue})" if issue else ""))
        if r.get("explanation_consistent") is False:
            probs.append("the explanation is inconsistent with the keyed answer" + (f" ({issue})" if issue else ""))
        if r.get("unambiguous") is False:
            probs.append("the question is ambiguous or has more than one defensible answer" + (f" ({issue})" if issue else ""))
        out[str(r["id"])] = probs
    return out

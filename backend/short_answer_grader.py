"""AI-assisted grading for short answers that keyword matching cannot settle. Results are approximate and labelled as such."""
from __future__ import annotations

import json
import logging
from typing import Callable

from pydantic import ValidationError

from backend import prompt_manager
from backend.quiz_evaluator import AIGrade
from backend.quiz_validator import parse_json
from models.quiz_models import Question
from providers.base_provider import BaseProvider

log = logging.getLogger(__name__)
MAX_ANSWER_CHARS = 1500


class ShortAnswerGrader:
    def __init__(self, provider_factory: Callable[[], BaseProvider]):
        self._factory = provider_factory

    def __call__(self, items: list[tuple[Question, str]]) -> dict[str, AIGrade]:
        """Grade all items in one request. Returns {} on any failure so callers fall back to keyword scoring."""
        if not items:
            return {}
        payload = [{"id": q.id, "question": q.question, "model_answer": q.correct_answer, "key_points": q.key_points,
                    "student_answer": f"<student_answer>{ans[:MAX_ANSWER_CHARS]}</student_answer>"} for q, ans in items]
        try:
            provider = self._factory()
            raw = provider.generate(prompt_manager.render("short_answer_grading", items=json.dumps(payload, ensure_ascii=False)),
                                    system="You are a careful, fair grader. Output JSON only.", json_mode=True, temperature=0,
                                    max_tokens=min(4000, 300 * len(items) + 600))
            data = parse_json(raw, key="grades")
        except Exception as exc:  # noqa: BLE001 - grading must never break submission
            log.warning("AI short-answer grading unavailable: %r", exc)
            return {}
        wanted = {q.id for q, _ in items}
        out: dict[str, AIGrade] = {}
        for g in data["grades"]:
            try:
                qid = str(g.get("id"))
                if qid in wanted:
                    out[qid] = AIGrade(verdict=str(g.get("verdict", "")).strip().lower(), feedback=str(g.get("feedback", ""))[:300],
                                       matched_points=[str(x) for x in (g.get("matched_points") or [])][:8])
            except (ValidationError, AttributeError):
                continue
        return out

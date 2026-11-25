"""Retry-incorrect: build a new attempt from previously wrong questions and track improvement. Originals are never modified."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from models.quiz_models import Question, Quiz, QuizAttempt


def retry_candidates(attempt: QuizAttempt) -> list[Question]:
    """Questions answered incorrectly (or only partially) in a submitted attempt, in quiz order."""
    if not (attempt.submitted and attempt.result):
        return []
    wrong = {i.question_id for i in attempt.result.items if i.status in ("incorrect", "partial")}
    return [q for q in attempt.quiz.questions if q.id in wrong]


def _shuffled(q: Question, rng: random.Random) -> Question:
    """Copy of the question with MCQ options re-ordered (so the student cannot just remember the letter)."""
    c = q.model_copy(deep=True)
    if c.type == "mcq" and len(c.options) == 4 and c.correct_answer in "ABCD":
        correct_text = c.options[ord(c.correct_answer) - 65]
        order = list(range(4))
        rng.shuffle(order)
        c.options = [q.options[i] for i in order]
        c.correct_answer = "ABCD"[c.options.index(correct_text)]
    return c


def build_retry_quiz(attempt: QuizAttempt) -> Quiz | None:
    """New Quiz of the wrong questions (same ids, sources and explanations). None if there is nothing to retry."""
    cands = retry_candidates(attempt)
    if not cands:
        return None
    parent = attempt.quiz
    rng = random.Random(f"{parent.root_quiz_id}:{parent.round + 1}")
    base_title = parent.title.split(": ", 1)[1] if parent.title.startswith("Retry ") and ": " in parent.title else parent.title
    cfg = parent.config.model_copy(update={"n_questions": len(cands), "mode": "Practice", "time_limit_min": 0})
    return Quiz(title=f"Retry {parent.round + 1}: {base_title}", config=cfg, questions=[_shuffled(q, rng) for q in cands],
                provider=parent.provider, model=parent.model, syllabus_only=parent.syllabus_only,
                root_quiz_id=parent.root_quiz_id, round=parent.round + 1, review_status=parent.review_status)


@dataclass
class RoundSummary:
    label: str
    correct: int
    total: int
    marks: float
    total_marks: int

    @property
    def accuracy(self) -> float:
        return round(self.correct / self.total * 100, 1) if self.total else 0.0


@dataclass
class Improvement:
    rounds: list[RoundSummary] = field(default_factory=list)
    originally_wrong: int = 0
    fixed: int = 0
    still_wrong: int = 0
    not_retried: int = 0
    original_marks: float = 0
    combined_marks: float = 0
    total_marks: int = 0

    @property
    def original_pct(self) -> float:
        return round(self.original_marks / self.total_marks * 100, 1) if self.total_marks else 0.0

    @property
    def combined_pct(self) -> float:
        return round(self.combined_marks / self.total_marks * 100, 1) if self.total_marks else 0.0


def attempt_chain(history: list[QuizAttempt], root_quiz_id: str) -> list[QuizAttempt]:
    """Every submitted attempt of one quiz family (original first, then retry rounds in order)."""
    return sorted((a for a in history if a.quiz.root_quiz_id == root_quiz_id and a.submitted and a.result),
                  key=lambda a: (a.quiz.round, a.result.submitted_at))


def latest_statuses(chain: list[QuizAttempt]) -> dict[str, tuple[str, float]]:
    """question id -> (status, marks) from the most recent attempt in the chain that contained the question."""
    latest: dict[str, tuple[str, float]] = {}
    for a in chain:
        for it in a.result.items:
            latest[it.question_id] = (it.status, it.marks_awarded)
    return latest


def improvement(history: list[QuizAttempt], root_quiz_id: str) -> Improvement | None:
    """Compare every submitted attempt of one quiz family against its original. None if there is no retry yet."""
    chain = attempt_chain(history, root_quiz_id)
    if len(chain) < 2 or chain[0].quiz.round != 0:
        return None
    original = chain[0]
    imp = Improvement(total_marks=original.result.total_marks, original_marks=original.result.marks_obtained)
    for a in chain:
        r = a.result
        imp.rounds.append(RoundSummary("Original" if a.quiz.round == 0 else f"Retry {a.quiz.round}", r.correct, r.total_questions,
                                       r.marks_obtained, r.total_marks))
    latest = latest_statuses(chain)
    for it in original.result.items:
        if it.status in ("incorrect", "partial"):
            imp.originally_wrong += 1
            status, _ = latest[it.question_id]
            if status == "correct":
                imp.fixed += 1
            elif status in ("incorrect", "partial"):
                imp.still_wrong += 1
        imp.combined_marks += latest[it.question_id][1]
    imp.not_retried = imp.originally_wrong - imp.fixed - imp.still_wrong
    return imp

"""Scoring. Objective questions are scored by deterministic rules only.

Short answers are scored by keyword match first. Only answers the keywords cannot settle may be sent to an AI grader (when one
is supplied); those results are labelled method="ai" and are approximate, never presented as exact.
"""
from __future__ import annotations

import math
import re
import time
from typing import Callable, Literal

from pydantic import BaseModel, Field

from models.quiz_models import Question, QuestionResult, QuizAttempt, QuizResult

SHORT_ANSWER_PASS = 0.6  # fraction of key points that must be present for a deterministic "correct"
WEAK_THRESHOLD = 60.0


class AIGrade(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"]
    feedback: str = ""
    matched_points: list[str] = Field(default_factory=list)


# A grader takes [(question, student_answer)] and returns {question_id: AIGrade}; missing ids mean "could not grade".
Grader = Callable[[list[tuple[Question, str]]], dict[str, AIGrade]]


# ------------------------------------------------------------------ text helpers
def _norm(s: str) -> str:
    s = re.sub(r"[^\w\s.]", " ", str(s).lower())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


def _stem(word: str) -> str:
    w = word.lower()
    for suffix, keep in (("ations", 4), ("ation", 4), ("ing", 3), ("ed", 3), ("es", 3), ("s", 3)):
        if w.endswith(suffix) and len(w) - len(suffix) >= keep and not w.endswith("ss"):
            return w[: -len(suffix)]
    return w


def _stems(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", str(text).lower())}


def _num(s: str) -> float | None:
    try:
        return float(str(s).strip().replace(",", ""))
    except ValueError:
        return None


def normalize_output(s: str) -> str:
    """Program-output comparison: trim lines and collapse inner spaces; case-sensitive (True != true)."""
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in str(s).strip().splitlines()).strip()


def keyword_match(q: Question, answer: str) -> tuple[float, list[str]]:
    """Fraction of key points present in the answer. Stemmed token matching, so 'partitions' matches 'partition'."""
    ans_stems, ans_norm = _stems(answer), _norm(answer)
    matched = []
    for kp in q.key_points:
        kp_stems = _stems(kp)
        if (kp_stems and kp_stems <= ans_stems) or (_norm(kp) and _norm(kp) in ans_norm):
            matched.append(kp)
    return (len(matched) / len(q.key_points) if q.key_points else 0.0), matched


def needs_ai_review(q: Question, answer: str | None) -> bool:
    """True when keywords cannot reliably decide: an answered short question that did not clear the keyword bar."""
    ans = (answer or "").strip()
    return q.type == "short_answer" and bool(ans) and keyword_match(q, ans)[0] < SHORT_ANSWER_PASS


# ------------------------------------------------------------------ grading
def grade_question(q: Question, answer: str | None) -> QuestionResult:
    """Deterministic grade. Never touches the network."""
    ans = (answer or "").strip()
    if not ans:
        return QuestionResult(question_id=q.id, status="unanswered", marks_total=q.marks)
    matched: list[str] = []
    method = "exact"
    if q.type in ("mcq", "true_false"):
        ok = ans.lower() == q.correct_answer.strip().lower()
    elif q.type == "output":
        ok = normalize_output(ans) == normalize_output(q.correct_answer)
    elif q.type == "fill_blank":
        options = [q.correct_answer, *q.accepted_answers]
        ok = any(_norm(ans) == _norm(o) or (_num(ans) is not None and _num(ans) == _num(o)) for o in options)
    else:  # short answer: keyword coverage
        method = "keyword"
        frac, matched = keyword_match(q, ans)
        ok = bool(q.key_points) and frac >= SHORT_ANSWER_PASS
    return QuestionResult(question_id=q.id, user_answer=ans, status="correct" if ok else "incorrect",
                          marks_awarded=q.marks if ok else 0, marks_total=q.marks, matched_points=matched, method=method)


def _apply_ai(res: QuestionResult, q: Question, grade: AIGrade) -> QuestionResult:
    marks = {"correct": float(q.marks), "partial": math.floor(q.marks * 0.5 * 2) / 2, "incorrect": 0.0}[grade.verdict]
    return res.model_copy(update={"status": grade.verdict, "marks_awarded": marks, "method": "ai", "feedback": grade.feedback,
                                  "matched_points": grade.matched_points or res.matched_points})


def evaluate(attempt: QuizAttempt, now: float | None = None, auto_submitted: bool = False, grader: Grader | None = None) -> QuizResult:
    now = now if now is not None else time.time()
    quiz = attempt.quiz
    by_id = {q.id: q for q in quiz.questions}
    items = [grade_question(q, attempt.answers.get(q.id)) for q in quiz.questions]

    if grader is not None:
        pending = [(by_id[i.question_id], i.user_answer) for i in items if needs_ai_review(by_id[i.question_id], i.user_answer)]
        grades = grader(pending) if pending else {}
        for idx, it in enumerate(items):
            q = by_id[it.question_id]
            if any(q.id == p[0].id for p in pending):
                if q.id in grades:
                    items[idx] = _apply_ai(it, q, grades[q.id])
                else:
                    items[idx] = it.model_copy(update={"feedback": "AI evaluation was unavailable, so this answer was scored by keyword match only."})

    total = len(items)
    counts = {s: sum(i.status == s for i in items) for s in ("correct", "partial", "incorrect", "unanswered")}
    topic_stats: dict[str, tuple[int, int]] = {}
    diff_stats: dict[str, tuple[int, int]] = {}
    answered_by_topic: dict[str, list[int]] = {}
    for it in items:
        q = by_id[it.question_id]
        for stats, key in ((topic_stats, q.topic or "General"), (diff_stats, q.difficulty)):
            c, t = stats.get(key, (0, 0))
            stats[key] = (c + (it.status == "correct"), t + 1)
        if it.status != "unanswered":  # weakness is judged on answered questions: skipping is not evidence of weakness
            rec = answered_by_topic.setdefault(q.topic or "General", [0, 0])
            rec[0] += it.status == "correct"
            rec[1] += 1
    weak = sorted(t for t, (c, n) in answered_by_topic.items() if c / n * 100 < WEAK_THRESHOLD)
    limit_end = attempt.started_at + attempt.time_limit_s if attempt.time_limit_s else None

    return QuizResult(
        quiz_id=quiz.quiz_id, title=quiz.title, total_questions=total, answered=total - counts["unanswered"],
        correct=counts["correct"], partial=counts["partial"], incorrect=counts["incorrect"], unanswered=counts["unanswered"],
        total_marks=sum(i.marks_total for i in items), marks_obtained=sum(i.marks_awarded for i in items),
        accuracy=round(counts["correct"] / total * 100, 1) if total else 0.0,
        time_taken_s=max(0.0, (min(now, limit_end) if limit_end else now) - attempt.started_at),
        auto_submitted=auto_submitted, items=items, topic_stats=topic_stats, difficulty_stats=diff_stats, weak_topics=weak,
        submitted_at=now, kind="retry" if quiz.round > 0 else "original", round=quiz.round, root_quiz_id=quiz.root_quiz_id,
        domain=quiz.config.domain, ai_graded=sum(i.method == "ai" for i in items))

"""Quiz-attempt lifecycle on a session: start, answer, navigate, mark, time-limit enforcement, submit."""
from __future__ import annotations

import math
import time

from backend.quiz_evaluator import Grader, evaluate
from backend.session_manager import SessionData
from models.quiz_models import Question, Quiz, QuizAttempt, QuizResult, fmt_marks


def start_attempt(sess: SessionData, quiz: Quiz, now: float | None = None) -> QuizAttempt:
    c = quiz.config
    minutes = c.time_limit_min
    if c.mode == "Exam Simulation" and minutes <= 0:
        minutes = math.ceil(len(quiz.questions) * 1.5)  # exams are always timed
    attempt = QuizAttempt(quiz=quiz, time_limit_s=max(0, int(minutes * 60)), started_at=now if now is not None else time.time())
    sess.current_quiz = attempt
    verb = "Started retry" if quiz.round else "Generated quiz"
    sess.activity.append({"text": f"{verb} “{quiz.title}” ({len(quiz.questions)} questions)", "when": time.strftime("%H:%M")})
    return attempt


def current(sess: SessionData) -> QuizAttempt | None:
    return sess.current_quiz if isinstance(sess.current_quiz, QuizAttempt) else None


def remaining_seconds(a: QuizAttempt, now: float | None = None) -> int | None:
    if not a.time_limit_s:
        return None
    return max(0, int(math.ceil(a.started_at + a.time_limit_s - (now if now is not None else time.time()))))


def enforce_deadline(sess: SessionData, a: QuizAttempt, now: float | None = None, grader: Grader | None = None) -> bool:
    """Auto-submit if time is up. Returns True when this call submitted the quiz."""
    if not a.submitted and remaining_seconds(a, now) == 0:
        submit(sess, a, now, auto=True, grader=grader)
        return True
    return False


def question_at(a: QuizAttempt, i: int | None = None) -> Question:
    return a.quiz.questions[a.index if i is None else i]


def save_answer(sess: SessionData, a: QuizAttempt, question_id: str, value: str | None, now: float | None = None,
                grader: Grader | None = None) -> bool:
    """Store an answer. Ignored (returns False) after submission or once time has run out."""
    if a.submitted or enforce_deadline(sess, a, now, grader):
        return False
    if question_id not in {q.id for q in a.quiz.questions}:
        return False
    value = (value or "").strip()
    if value:
        a.answers[question_id] = value
    else:
        a.answers.pop(question_id, None)
    return True


def goto(a: QuizAttempt, index: int) -> None:
    a.index = max(0, min(index, len(a.quiz.questions) - 1))


def toggle_mark(a: QuizAttempt, question_id: str, flag: bool | None = None) -> bool:
    if a.submitted:
        return False
    on = (question_id not in a.marked) if flag is None else flag
    if on and question_id not in a.marked:
        a.marked.append(question_id)
    elif not on and question_id in a.marked:
        a.marked.remove(question_id)
    return on


def submit(sess: SessionData, a: QuizAttempt, now: float | None = None, auto: bool = False, grader: Grader | None = None) -> QuizResult:
    """Idempotent: a second call returns the stored result and records nothing twice.

    The finished attempt is archived in sess.quiz_history untouched, so retries never alter an original attempt or its score.
    """
    if a.submitted and a.result:
        return a.result
    a.result = evaluate(a, now, auto_submitted=auto, grader=grader)
    a.submitted = True
    sess.quiz_results.append(a.result)
    sess.quiz_history.append(a)
    sess.activity.append({"text": f"Scored {fmt_marks(a.result.marks_obtained)}/{a.result.total_marks} on “{a.quiz.title}”",
                          "when": time.strftime("%H:%M")})
    return a.result


def unanswered_count(a: QuizAttempt) -> int:
    return sum(1 for q in a.quiz.questions if q.id not in a.answers)

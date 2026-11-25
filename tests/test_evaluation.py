import pytest

from backend import quiz_session as qs
from backend.quiz_evaluator import evaluate, grade_question
from backend.quiz_validator import validate_quiz_payload
from backend.session_manager import SessionData
from models.quiz_models import Question, Quiz, QuizConfig
from quiz_helpers import fill, mcq, short, tf


def Q(raw, i=1):
    from backend.quiz_validator import validate_question
    return validate_question(raw, i, sources={}, chunks={}, grounded=False, want_type="mixed", want_difficulty="Mixed")


def make_quiz(**cfg):
    items = [Q(mcq(source=""), 1), Q(tf(source=""), 2), Q(fill(source=""), 3), Q(short(source=""), 4)]
    return Quiz(title="T", config=QuizConfig(**cfg), questions=items)


def test_mcq_and_tf_grading():
    q = Q(mcq(source=""))
    assert grade_question(q, "A").status == "correct" and grade_question(q, "a").status == "correct"
    assert grade_question(q, "B").status == "incorrect" and grade_question(q, None).status == "unanswered"
    assert grade_question(Q(tf(source="")), "False").status == "correct"
    assert grade_question(Q(tf(source="")), "True").marks_awarded == 0


def test_fill_blank_is_normalised_and_accepts_alternatives():
    q = Q(fill(source=""))
    for a in ["O(n log n)", "o(n log n)", " n log n ", "The n log n"]:
        assert grade_question(q, a).status == "correct", a
    assert grade_question(q, "O(n^2)").status == "incorrect"
    num = Q(fill(source="", question="The number of sides of a hexagon is ____.", correct_answer="6", accepted_answers=["six"]))
    assert grade_question(num, "6.0").status == "correct" and grade_question(num, "six").status == "correct"


def test_short_answer_keyword_scoring_is_deterministic_and_reports_matches():
    q = Q(short(source=""))
    good = grade_question(q, "It selects a pivot and does a partition so that smaller values go left and larger go right")
    assert good.status == "correct" and good.marks_awarded == 2 and len(good.matched_points) == 4
    assert grade_question(q, "It sorts the data somehow").status == "incorrect"
    assert grade_question(q, "pivot partition").status == "incorrect"  # 2 of 4 key points < 0.6 threshold
    assert grade_question(q, "pivot partition smaller larger").status == "correct"


def test_evaluate_totals_stats_and_weak_topics():
    quiz = make_quiz()
    a = qs.start_attempt(SessionData("s"), quiz, now=1000)
    a.answers = {"q1": "A", "q2": "True", "q3": "n log n"}  # q4 unanswered, q2 wrong
    r = evaluate(a, now=1090)
    assert (r.total_questions, r.answered, r.correct, r.incorrect, r.unanswered) == (4, 3, 2, 1, 1)
    assert (r.total_marks, r.marks_obtained, r.accuracy, r.time_taken_s) == (5, 2, 50.0, 90.0)
    assert r.topic_stats["Linear Search"] == (0, 1) and r.topic_stats["Binary Search"] == (1, 1)
    assert r.weak_topics == ["Linear Search"]  # answered wrong; the unanswered Quick Sort question is not counted as weak
    assert r.difficulty_stats == {"Easy": (1, 2), "Medium": (1, 1), "Hard": (0, 1)}


def test_scoring_never_uses_llm_or_network(monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    a = qs.start_attempt(SessionData("s"), make_quiz())
    a.answers = {"q1": "A"}
    assert evaluate(a).correct == 1


# ---------------- attempt lifecycle ----------------
def test_submit_is_idempotent_and_blocks_further_changes():
    sess = SessionData("s")
    a = qs.start_attempt(sess, make_quiz())
    assert qs.save_answer(sess, a, "q1", "A")
    r1 = qs.submit(sess, a)
    r2 = qs.submit(sess, a)
    assert r1 is r2 and len(sess.quiz_results) == 1  # no duplicate result recorded
    assert not qs.save_answer(sess, a, "q1", "B") and a.answers["q1"] == "A"
    assert not qs.toggle_mark(a, "q1")


def test_unknown_question_ids_and_blank_answers():
    sess = SessionData("s")
    a = qs.start_attempt(sess, make_quiz())
    assert not qs.save_answer(sess, a, "q99", "A")
    qs.save_answer(sess, a, "q1", "A"); qs.save_answer(sess, a, "q1", "  ")
    assert "q1" not in a.answers and qs.unanswered_count(a) == 4


def test_time_limit_auto_submits_and_rejects_late_answers():
    sess = SessionData("s")
    a = qs.start_attempt(sess, make_quiz(time_limit_min=1), now=1000)
    assert qs.remaining_seconds(a, 1010) == 50
    assert qs.save_answer(sess, a, "q1", "A", now=1030)
    assert qs.save_answer(sess, a, "q2", "False", now=1061) is False  # too late; quiz auto-submitted instead
    assert a.submitted and a.result.auto_submitted and a.result.correct == 1 and "q2" not in a.answers
    assert a.result.time_taken_s == 60  # capped at the limit


def test_exam_simulation_is_always_timed_and_untimed_modes_are_not():
    assert qs.start_attempt(SessionData("s"), make_quiz(mode="Exam Simulation")).time_limit_s == 6 * 60  # 4 q * 1.5 min
    assert qs.start_attempt(SessionData("s"), make_quiz(mode="Exam Simulation", time_limit_min=10)).time_limit_s == 600
    a = qs.start_attempt(SessionData("s"), make_quiz())
    assert a.time_limit_s == 0 and qs.remaining_seconds(a) is None and not qs.enforce_deadline(SessionData("s"), a)


def test_navigation_bounds_and_marking_toggle():
    a = qs.start_attempt(SessionData("s"), make_quiz())
    qs.goto(a, 99); assert a.index == 3
    qs.goto(a, -5); assert a.index == 0
    assert qs.toggle_mark(a, "q1") is True and a.marked == ["q1"]
    assert qs.toggle_mark(a, "q1") is False and a.marked == []

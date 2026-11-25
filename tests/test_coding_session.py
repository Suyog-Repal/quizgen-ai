"""Coding workspace management, progress records, analytics, and session isolation."""
import json

import pytest

from backend import quiz_session as qs
from backend.coding_analytics import coding_summary
from backend.coding_evaluator import CodingEvaluator
from backend.coding_session import (available_languages, current_workspace, record_submission, reset_code, start_workspace,
                                    switch_language)
from backend.coding_validator import validate_coding_quiz_payload, validate_problem_payload
from backend.session_manager import SessionData
from coding_helpers import FakeSandbox, completion_payload, doubling_handler, mcq_q, output_q, problem_payload
from models.coding_models import LANGUAGES, TOPICS
from models.quiz_models import Quiz, QuizConfig
from quiz_helpers import StubProvider
from test_code_security import REVIEW


def prob(topic="Arrays", difficulty="Easy", kind="problem", **kw):
    payload = completion_payload(difficulty=difficulty, topic=topic, **kw) if kind == "completion" else problem_payload(difficulty=difficulty, topic=topic, **kw)
    return validate_problem_payload(json.dumps(payload), kind=kind, language="Python", topic=topic, difficulty=difficulty)


def submit(sess, ws, code, evaluator):
    return record_submission(sess, ws, evaluator.evaluate(ws.problem, ws.language, code), code)


GOOD, BAD = "n = int(input())\nprint(n * 2)", "print('BAD')"


# ---------------- workspace ----------------
def test_workspace_starts_with_starter_code_and_hides_the_solution_until_a_submission():
    sess = SessionData("s")
    ws = start_workspace(sess, prob())
    assert current_workspace(sess) is ws and ws.language == "Python" and ws.drafts["Python"].startswith("n = int(input())")
    assert not ws.solution_unlocked and ws.attempts == 0 and ws.last is None
    submit(sess, ws, GOOD, CodingEvaluator(None, FakeSandbox(doubling_handler)))
    assert ws.solution_unlocked and ws.attempts == 1 and ws.last.verdict == "passed"


def test_language_switching_preserves_each_languages_draft():
    sess = SessionData("s")
    ws = start_workspace(sess, prob())
    assert available_languages(ws) == LANGUAGES
    cpp = switch_language(ws, "C++", "my python draft")
    assert ws.language == "C++" and cpp.startswith("#include") and ws.drafts["Python"] == "my python draft"
    assert switch_language(ws, "Python", "my cpp draft") == "my python draft"      # python draft restored, cpp draft stored
    assert ws.drafts["C++"] == "my cpp draft"
    assert switch_language(ws, "Python", "unchanged") == "unchanged"               # same language: no-op
    assert switch_language(ws, "Rust", "x") == "x" and ws.language == "Python"      # unknown language ignored


def test_completion_challenges_are_fixed_to_their_language():
    ws = start_workspace(SessionData("s"), prob(kind="completion"))
    assert available_languages(ws) == ["Python"] and switch_language(ws, "C++", "code") == "code" and ws.language == "Python"


def test_reset_restores_the_starter_template():
    ws = start_workspace(SessionData("s"), prob())
    ws.drafts["Python"] = "edited"
    assert reset_code(ws) == ws.problem.starter_code["Python"] and ws.drafts["Python"] == ws.problem.starter_code["Python"]


def test_submission_records_progress_and_activity():
    sess = SessionData("s")
    ws = start_workspace(sess, prob())
    ev = CodingEvaluator(None, FakeSandbox(doubling_handler))
    r1 = submit(sess, ws, BAD, ev)
    r2 = submit(sess, ws, GOOD, ev)
    assert [r["attempt_no"] for r in sess.coding_progress] == [1, 2] and r1["completed"] is False and r2["completed"] is True
    assert r2["executed"] and r2["passed"] == r2["total"] == 4 and r2["mode"] == "sandbox"
    assert any("completed (verified by execution)" in a["text"] for a in sess.activity)
    assert ws.drafts["Python"] == GOOD


def test_unexecuted_submission_is_recorded_as_ai_assessed_not_verified():
    sess = SessionData("s")
    ws = start_workspace(sess, prob())
    ev = CodingEvaluator(lambda n: StubProvider([REVIEW]), None)
    rec = submit(sess, ws, GOOD, ev)
    assert rec["completed"] is False and rec["completed_ai"] is True and rec["executed"] is False
    assert rec["mistakes"] == ["off_by_one", "other"] and any("not executed" in a["text"] for a in sess.activity)


# ---------------- analytics ----------------
def test_empty_session_has_no_invented_numbers():
    s = coding_summary(SessionData("s"))
    assert not s.has_data and s.problems_attempted == 0 and s.problem_success_pct is None and s.quiz_accuracy_pct is None
    assert s.by_topic == {} and s.common_mistakes == [] and "suggestions appear once you have results" in s.suggestions[0]


def test_problem_analytics_distinguish_verified_from_ai_assessed_and_dedupe_problems():
    sess = SessionData("s")
    run = CodingEvaluator(None, FakeSandbox(doubling_handler))
    a, b, c = (start_workspace(sess, prob(topic=t, difficulty=d)) for t, d in (("Arrays", "Easy"), ("Graphs", "Hard"), ("Strings", "Easy")))
    # NB: start_workspace replaces the current one; keep handles to each
    submit(sess, a, BAD, run); submit(sess, a, GOOD, run)                     # arrays: attempted twice, completed (verified)
    submit(sess, b, BAD, run)                                                 # graphs: attempted, failed
    ai = CodingEvaluator(lambda n: StubProvider([REVIEW]), None)
    submit(sess, c, GOOD, ai)                                                 # strings: AI-assessed only
    s = coding_summary(sess)
    assert (s.submissions, s.problems_attempted, s.completed_verified, s.completed_ai, s.problems_completed) == (4, 3, 1, 1, 2)
    assert s.problem_success_pct == 66.7
    assert s.by_topic["Arrays"].completed == 1 and s.by_topic["Graphs"].completed == 0 and s.by_topic["Graphs"].success_pct == 0.0
    assert s.by_difficulty["Hard"].attempted == 1 and s.by_difficulty["Easy"].attempted == 2
    assert dict(s.common_mistakes) == {"off_by_one": 1, "other": 1}
    text = " ".join(s.suggestions)
    assert "Graphs (0% so far)" in text and "Not tried yet" in text and "Recurring mistake (off by one" in text


def coding_quiz_attempt(sess, answers, topic="Arrays", round_=0):
    qs_ = validate_coding_quiz_payload(json.dumps({"questions": [mcq_q(1), mcq_q(2), output_q()]}), n=3, language="Python", topic=topic,
                                       difficulty="Mixed", kind="mixed")
    quiz = Quiz(title="Python · " + topic, config=QuizConfig(domain="coding", language="Python", topic=topic, grounded=False), questions=qs_, round=round_)
    a = qs.start_attempt(sess, quiz)
    a.answers = answers
    qs.submit(sess, a)
    return a


def test_coding_quiz_results_feed_the_coding_analytics():
    sess = SessionData("s")
    coding_quiz_attempt(sess, {"q1": "A", "q2": "B", "q3": "0\n2\n4"})         # q1 right, q2 wrong, q3 right; all answered
    coding_quiz_attempt(sess, {"q1": "B"}, topic="Strings")                    # one answered, wrong; others skipped (not counted)
    s = coding_summary(sess)
    assert (s.quiz_answered, s.quiz_correct, s.quiz_accuracy_pct) == (4, 2, 50.0)
    assert s.by_topic["Arrays"].quiz_answered == 3 and s.by_topic["Arrays"].success_pct == 66.7
    assert s.by_topic["Strings"].success_pct == 0.0 and s.has_data


def test_retries_and_academic_quizzes_do_not_double_count_in_coding_analytics():
    sess = SessionData("s")
    first = coding_quiz_attempt(sess, {"q1": "B", "q2": "B", "q3": "x"})
    coding_quiz_attempt(sess, {"q1": "A"}, round_=1)                           # a retry round
    from test_evaluation import make_quiz
    qs.submit(sess, qs.start_attempt(sess, make_quiz()))                       # an academic quiz
    s = coding_summary(sess)
    assert s.quiz_answered == 3 and s.quiz_correct == 0


# ---------------- isolation ----------------
def test_coding_state_is_per_session():
    a, b = SessionData("a"), SessionData("b")
    ws = start_workspace(a, prob())
    submit(a, ws, GOOD, CodingEvaluator(None, FakeSandbox(doubling_handler)))
    assert current_workspace(b) is None and b.coding_progress == [] and not coding_summary(b).has_data
    assert coding_summary(a).completed_verified == 1


def test_session_reset_clears_coding_state():
    sess = SessionData("s")
    ws = start_workspace(sess, prob())
    submit(sess, ws, GOOD, CodingEvaluator(None, FakeSandbox(doubling_handler)))
    sess.reset_all()
    assert current_workspace(sess) is None and sess.coding_progress == [] and not coding_summary(sess).has_data

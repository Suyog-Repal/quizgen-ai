import dataclasses
import json

import pytest

from backend.code_sandbox import RunResult
from backend.coding_generator import CodingGenerator
from backend.llm_loop import QuizGenerationError
from backend.session_manager import SessionData
from config import load_settings
from coding_helpers import (FakeSandbox, completion_payload, debug_q, doubling_handler, mcq_q, output_q, problem_payload, trace_json)
from models.quiz_models import QuizConfig
from providers.base_provider import RateLimitError
from quiz_helpers import StubProvider


def make(outputs, sandbox=None, review=False, retries=2):
    stub = StubProvider(outputs)
    cfg = dataclasses.replace(load_settings(), max_llm_retries=retries, quiz_review=review, code_execution="off")
    return CodingGenerator(lambda n: stub, sandbox, cfg, sleep=lambda s: None), stub


def cfg(**kw):
    d = dict(domain="coding", language="Python", topic="Arrays", n_questions=2, difficulty="Mixed", question_type="mcq", coding_kind="mixed", grounded=False)
    d.update(kw)
    return QuizConfig(**d)


QS = {"questions": [mcq_q(1), debug_q()]}


# ---------------- coding quizzes ----------------
def test_generates_programming_mcq_and_debugging_questions_without_any_material():
    g, stub = make([QS])
    quiz = g.generate_quiz(SessionData("s"), cfg())
    assert [q.subtype for q in quiz.questions] == ["programming_mcq", "debugging"] and quiz.config.domain == "coding"
    assert quiz.title == "Python · Arrays" and all(q.language == "Python" and q.topic == "Arrays" for q in quiz.questions)
    p = stub.calls[0]["prompt"]
    assert "Python" in p and "Arrays" in p and "debugging" in p and stub.calls[0]["json_mode"]


def test_profile_reaches_the_coding_prompt_and_input_checks():
    g, stub = make([QS])
    sess = SessionData("s")
    sess.profile = sess.profile.model_copy(update={"level": "Beginner"})
    g.generate_quiz(sess, cfg())
    assert "Beginner" in stub.calls[0]["prompt"]
    for bad, msg in ((cfg(language="Rust"), "Choose a language"), (cfg(topic="Quantum"), "Choose a coding topic"), (cfg(n_questions=0), "between 1 and 12"),
                     (cfg(n_questions=50), "between 1 and 12")):
        with pytest.raises(QuizGenerationError, match=msg):
            g.generate_quiz(SessionData("s"), bad)


def test_output_questions_are_verified_by_an_independent_trace_and_mismatches_are_repaired():
    good = {"questions": [output_q()]}
    g, stub = make([good, trace_json(q1="0\n2\n4")])
    quiz = g.generate_quiz(SessionData("s"), cfg(n_questions=1, coding_kind="output_prediction"))
    assert quiz.questions[0].type == "output" and len(stub.calls) == 2 and "Trace each program" in stub.calls[1]["prompt"]
    # trace disagrees with the key -> repair round with the reason; second trace agrees
    g, stub = make([good, trace_json(q1="0\n1\n2"), good, trace_json(q1="0\n2\n4")])
    quiz = g.generate_quiz(SessionData("s"), cfg(n_questions=1, coding_kind="output_prediction"))
    assert len(stub.calls) == 4 and "independent trace of the program gives" in stub.calls[2]["prompt"]


def test_unverifiable_output_question_is_dropped_on_the_last_attempt():
    two = {"questions": [output_q(), output_q(question="What does this other Python program print when run?", code="print(7 * 6)", correct_answer="99")]}
    g, _ = make([two, trace_json(q1="0\n2\n4", q2="42")], retries=0)
    quiz = g.generate_quiz(SessionData("s"), cfg(n_questions=2, coding_kind="output_prediction"))
    assert [q.id for q in quiz.questions] == ["q1"] and quiz.review_status == "filtered" and "removed" in quiz.warnings[0]


def test_real_execution_is_used_instead_of_a_trace_when_a_sandbox_exists():
    sb = FakeSandbox(lambda l, c, i: RunResult(stdout="0\n2\n4\n", exit_code=0))
    g, stub = make([{"questions": [output_q()]}], sandbox=sb)
    g.generate_quiz(SessionData("s"), cfg(n_questions=1, coding_kind="output_prediction"))
    assert len(sb.runs) == 1 and sb.runs[0][0] == "python" and len(stub.calls) == 1        # no AI trace needed
    wrong = FakeSandbox(lambda l, c, i: RunResult(stdout="9\n", exit_code=0))
    g, _ = make([{"questions": [output_q()]}], sandbox=wrong, retries=0)
    with pytest.raises(QuizGenerationError, match="could not produce a valid coding quiz"):
        g.generate_quiz(SessionData("s"), cfg(n_questions=1, coding_kind="output_prediction"))


def test_trace_unavailable_is_disclosed():
    g, _ = make([{"questions": [output_q()]}, RateLimitError("429")])
    quiz = g.generate_quiz(SessionData("s"), cfg(n_questions=1, coding_kind="output_prediction"))
    assert any("could not be independently traced" in w for w in quiz.warnings)


def test_ai_review_also_applies_to_coding_questions():
    flagged = {"reviews": [{"id": "q1", "answer_supported": True, "explanation_consistent": False, "unambiguous": True, "issue": "explanation contradicts key"},
                           {"id": "q2", "answer_supported": True, "explanation_consistent": True, "unambiguous": True, "issue": ""}]}
    ok = {"reviews": [{"id": "q1", "answer_supported": True, "explanation_consistent": True, "unambiguous": True, "issue": ""},
                      {"id": "q2", "answer_supported": True, "explanation_consistent": True, "unambiguous": True, "issue": ""}]}
    g, stub = make([QS, flagged, QS, ok], review=True)
    quiz = g.generate_quiz(SessionData("s"), cfg())
    assert quiz.review_status == "repaired" and "explanation contradicts key" in stub.calls[2]["prompt"]


# ---------------- problems / completion ----------------
def test_problem_generation_with_ai_trace_marks_verification_honestly():
    g, stub = make([problem_payload(), trace_json(t0="8", t1="0", t2="-6")])
    p = g.generate_problem(SessionData("s"), "problem", "Python", "Arrays", "Easy")
    assert p.verification == "ai_traced" and p.provider == "stub" and p.tests[0].hidden is False and not p.warnings


def test_problem_trace_mismatch_is_repaired_then_accepted_as_unverified_with_a_warning():
    bad = trace_json(t0="99", t1="0", t2="-6")
    g, stub = make([problem_payload(), bad, problem_payload(), bad], retries=1)   # attempt 1 and the final attempt both disagree
    p = g.generate_problem(SessionData("s"), "problem", "Python", "Arrays", "Easy")
    assert p.verification == "unverified" and "could not be confirmed" in p.warnings[0] and len(stub.calls) == 4


def test_problem_with_sandbox_is_verified_by_execution_and_inconsistent_ones_are_rejected():
    g, stub = make([problem_payload()], sandbox=FakeSandbox(doubling_handler))
    p = g.generate_problem(SessionData("s"), "problem", "Python", "Arrays", "Easy")
    assert p.verification == "executed" and len(stub.calls) == 1
    bad_tests = problem_payload(tests=[{"input": "1", "expected_output": "3"}, {"input": "2", "expected_output": "5"}, {"input": "3", "expected_output": "7"}])
    g, _ = make([bad_tests], sandbox=FakeSandbox(doubling_handler), retries=0)
    with pytest.raises(QuizGenerationError, match="does not produce the expected output"):
        g.generate_problem(SessionData("s"), "problem", "Python", "Arrays", "Easy")


def test_completion_generation_builds_the_reference_itself():
    g, _ = make([completion_payload(), trace_json(t0="8", t1="0", t2="-6")])
    p = g.generate_problem(SessionData("s"), "completion", "Python", "Arrays", "Easy")
    assert p.kind == "completion" and p.solution.endswith("print(n * 2)") and "___BLANK___" in p.starter_code["Python"]


def test_problem_generation_rejects_bad_requests_and_surfaces_provider_errors():
    g, _ = make([problem_payload()])
    for args in (("essay", "Python", "Arrays", "Easy"), ("problem", "Rust", "Arrays", "Easy"), ("problem", "Python", "Nope", "Easy"), ("problem", "Python", "Arrays", "Mixed")):
        with pytest.raises(QuizGenerationError):
            g.generate_problem(SessionData("s"), *args)
    g, _ = make([RateLimitError("429")])
    with pytest.raises(QuizGenerationError, match="rate limit"):
        g.generate_problem(SessionData("s"), "problem", "Python", "Arrays", "Easy")
    g2 = CodingGenerator(lambda n: (_ for _ in ()).throw(__import__("providers.base_provider", fromlist=["x"]).MissingKeyError("k")), None,
                         dataclasses.replace(load_settings(), code_execution="off"))
    with pytest.raises(QuizGenerationError, match="API key"):
        g2.generate_problem(SessionData("s"), "problem", "Python", "Arrays", "Easy")

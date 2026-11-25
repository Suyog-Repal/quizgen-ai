import json

import pytest

from backend.coding_validator import strip_fences, validate_coding_quiz_payload, validate_problem_payload
from backend.quiz_validator import QuizValidationError
from coding_helpers import completion_payload, debug_q, mcq_q, output_q, problem_payload
from models.coding_models import BLANK


def quiz(items, **kw):
    kw = {"n": len(items), "language": "Python", "topic": "Arrays", "difficulty": "Mixed", "kind": "mixed", **kw}
    return validate_coding_quiz_payload(json.dumps({"questions": items}), **kw)


def quiz_errors(items, **kw):
    with pytest.raises(QuizValidationError) as e:
        quiz(items, **kw)
    return " | ".join(e.value.errors)


def problem(payload, kind="problem", **kw):
    kw = {"kind": kind, "language": "Python", "topic": "Arrays", "difficulty": "Easy", **kw}
    return validate_problem_payload(json.dumps(payload), **kw)


def problem_errors(payload, kind="problem", **kw):
    with pytest.raises(QuizValidationError) as e:
        problem(payload, kind, **kw)
    return " | ".join(e.value.errors)


# ---------------- coding questions ----------------
def test_valid_mixed_coding_quiz_maps_subtypes_to_question_types():
    qs = quiz([mcq_q(1), output_q(), debug_q()])
    assert [(q.type, q.subtype) for q in qs] == [("mcq", "programming_mcq"), ("output", "output_prediction"), ("mcq", "debugging")]
    assert qs[1].correct_answer == "0\n2\n4" and qs[1].code.startswith("for i") and qs[1].language == "Python" and qs[0].topic == "Arrays"


def test_requested_kind_is_enforced_and_topic_is_forced_to_the_request():
    assert "subtype must be 'debugging'" in quiz_errors([mcq_q(1)], kind="debugging")
    assert quiz([mcq_q(1, topic="Something Else")], kind="programming_mcq")[0].topic == "Arrays"


def test_code_is_required_for_output_and_debugging_and_fences_are_stripped():
    assert "need a code snippet" in quiz_errors([output_q(code="")])
    assert "need a code snippet" in quiz_errors([debug_q(code="")])
    assert quiz([output_q(code="```python\nprint(1)\n```", correct_answer="1")])[0].code == "print(1)"
    assert strip_fences("```cpp\nint x;\n```") == "int x;" and strip_fences("plain") == "plain"


def test_coding_mcq_option_and_answer_rules():
    assert "exactly 4 options" in quiz_errors([mcq_q(options=["a", "b"])])
    assert "must all be different" in quiz_errors([mcq_q(options=["x", "X", "y", "z"])])
    assert "single letter" in quiz_errors([mcq_q(correct_answer="Z")])
    assert quiz([mcq_q(correct_answer="b)", options=["A) one", "B) two", "C) three", "D) four"])])[0].correct_answer == "B"


def test_output_prediction_needs_a_bounded_exact_output():
    assert "exact program output" in quiz_errors([output_q(correct_answer="")])
    assert "exact program output" in quiz_errors([output_q(correct_answer="x" * 400)])


def test_coding_quiz_count_difficulty_and_duplicates():
    assert "Expected 3 questions but got 1" in quiz_errors([mcq_q(1)], n=3)
    assert "difficulty must be Hard" in quiz_errors([mcq_q(1)], difficulty="Hard")
    assert "duplicates question 1" in quiz_errors([mcq_q(1), mcq_q(1)])
    assert "subtype" in quiz_errors([mcq_q(1, subtype="essay")])


# ---------------- problems ----------------
def test_valid_problem_is_built_with_visible_sample_and_hidden_tests():
    p = problem(problem_payload())
    assert p.kind == "problem" and p.topic == "Arrays" and p.difficulty == "Easy" and p.solution.startswith("n = int")
    assert p.tests[0].hidden is False and (p.tests[0].input, p.tests[0].expected_output) == ("4", "8")
    assert [t.hidden for t in p.tests[1:]] == [True, True, True] and set(p.starter_code) == {"Python", "C++", "Java"}
    pub = p.public_view()
    assert "solution" not in pub and pub["n_tests"] == 4 and pub["n_hidden"] == 3 and "tests" not in pub


def test_problem_needs_enough_distinct_tests_and_sample_is_not_duplicated():
    many = problem_payload(tests=[{"input": "4", "expected_output": "8"}] + problem_payload()["tests"])
    assert len(problem(many).tests) == 4                                       # the duplicate of the sample is dropped
    assert "at least 3 distinct tests" in problem_errors(problem_payload(tests=[{"input": "1", "expected_output": "2"}]))
    assert "expected_output" in problem_errors(problem_payload(tests=[{"input": "1", "expected_output": ""}] + problem_payload()["tests"]))


def test_problem_required_fields_and_difficulty():
    for key, msg in (("title", "title"), ("statement", "statement"), ("sample_output", "sample_output"), ("solution", "solution")):
        assert msg in problem_errors(problem_payload(**{key: ""}))
    assert "difficulty must be Easy but was Hard" in problem_errors(problem_payload(difficulty="Hard"))


def test_problem_starters_must_cover_all_languages_and_java_must_use_main():
    broken = problem_payload()
    broken["starter_code"] = {"python": "x = 1  # starter", "cpp": ""}
    msg = problem_errors(broken)
    assert "starter_code.cpp" in msg and "starter_code.java" in msg
    bad_java = problem_payload()
    bad_java["starter_code"] = dict(bad_java["starter_code"], java="class Other { }  // no Main here")
    assert "public class Main" in problem_errors(bad_java)


def test_non_json_and_non_object_responses_are_rejected():
    for raw in ("", "no json here", "[1, 2]"):
        with pytest.raises(QuizValidationError):
            validate_problem_payload(raw, kind="problem", language="Python", topic="Arrays", difficulty="Easy")


# ---------------- code completion ----------------
def test_completion_requires_exactly_one_blank_and_accepted_completions():
    p = problem(completion_payload(), kind="completion")
    assert p.kind == "completion" and p.accepted_completions[0] == "n * 2"
    assert p.solution == "n = int(input())\nprint(n * 2)"                       # built by us from the first accepted completion
    assert p.starter_code == {"Python": f"n = int(input())\nprint({BLANK})"}
    assert BLANK in p.starter_code["Python"] and BLANK not in p.solution
    assert "exactly once" in problem_errors(completion_payload(code="print(1)"), kind="completion")
    assert "exactly once" in problem_errors(completion_payload(code=f"{BLANK} {BLANK}"), kind="completion")
    assert "accepted_completions" in problem_errors(completion_payload(accepted_completions=[]), kind="completion")
    assert "do not contain the marker" in problem_errors(completion_payload(accepted_completions=[f"x {BLANK}"]), kind="completion")

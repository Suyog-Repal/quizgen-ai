"""Cycle 3 UI-layer tests: results dashboard, retry, filter, AI-labelled grading, coding page, secrecy of solutions/hidden tests."""
import dataclasses
import json

import pytest

from backend import quiz_session as qs
from backend.coding_evaluator import CodingEvaluator
from backend.coding_generator import CodingGenerator
from backend.quiz_evaluator import AIGrade
from backend.quiz_generator import QuizGenerator
from backend.rag_pipeline import RAGPipeline
from backend.session_manager import store as session_store
from config import load_settings
from coding_helpers import (FakeSandbox, debug_q, doubling_handler, mcq_q, output_q, problem_payload, trace_json, SOLUTION)
from conftest import SAMPLE_PAGES, make_pdf
from frontend.coding_ui import WS_KEYS, CodingController
from frontend.dashboard import render_stats
from frontend.material_ui import MaterialController
from frontend.quiz_ui import VIEW_KEYS, QuizController
from quiz_helpers import StubProvider, fill, mcq, short, tf

CFG = dataclasses.replace(load_settings(), quiz_review=False, code_execution="off", max_llm_retries=0)
QUIZ = {"questions": [mcq(1, source="S1"), tf(1, source="S2"), fill(source="S3"), short(source="S4")]}
CODING_QUIZ = {"questions": [mcq_q(1), output_q(), debug_q()]}
FRAGMENT = "print(n * 2)"   # a newline-free piece of the reference solution (JSON-escaping would hide the full multi-line string)


def v(view):
    return dict(zip(VIEW_KEYS, view))


def w(view):
    return dict(zip(WS_KEYS, view))


@pytest.fixture
def env(embedder, tmp_path):
    rag = RAGPipeline(embedder_factory=lambda: embedder)
    stub = StubProvider([QUIZ])
    gen = QuizGenerator(rag, lambda n: stub, CFG, sleep=lambda s: None)
    ctl = QuizController(rag, gen)
    sid = session_store.create()
    p = tmp_path / "algorithms.pdf"
    p.write_bytes(make_pdf(SAMPLE_PAGES))
    MaterialController(rag).upload(sid, [str(p)])
    return rag, ctl, sid, stub


def gen(ctl, sid, **kw):
    a = dict(subject="Algorithms", material="", unit="", topic="", n=4, difficulty="Mixed", qtype="mixed", time_limit=0, objective="",
             mode="Practice", provider="")
    a.update(kw)
    return ctl.generate(sid, a["subject"], a["material"], a["unit"], a["topic"], a["n"], a["difficulty"], a["qtype"], a["time_limit"],
                        a["objective"], a["mode"], a["provider"])


def text(out):
    return out["results"] + out["review"]


# ====================================================================== results dashboard
def test_results_dashboard_has_score_accuracy_topics_feedback_and_sources(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "B", "")                                                      # q1 wrong
    out = v(ctl.confirm_submit(sid, "False", ""))                               # q2 right; q3,q4 skipped
    r = text(out)
    for needle in ("Score", "1/5", "Accuracy", "qg-donut", "25%", "Topic-wise performance", "By difficulty", "Personalised feedback",
                   "Weak topics", "Binary Search", "Strong topics", "Linear Search", "Not attempted", "algorithms.pdf · p.1", "Explanation."):
        assert needle in r, needle
    assert out["retry_btn"]["interactive"] and "(1)" in out["retry_btn"]["value"] and out["weak_btn"]["visible"]


def test_review_filter_shows_only_requested_questions(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "B", "")
    ctl.confirm_submit(sid, "False", "")
    wrong = ctl.set_filter(sid, "wrong")
    assert "Question 1" in wrong and "Question 2" not in wrong and "Question 3" not in wrong
    assert "Question 3" in ctl.set_filter(sid, "skipped") and "Question 1" not in ctl.set_filter(sid, "skipped")
    assert "Question 2" in ctl.set_filter(sid, "correct") and "Question 1" not in ctl.set_filter(sid, "correct")
    assert ctl.set_filter(sid, "bogus").count("qg-rev") >= 4                    # unknown filter falls back to "all"


# ====================================================================== retry
def test_retry_button_starts_a_new_attempt_with_only_wrong_questions(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "B", "")
    ctl.confirm_submit(sid, "True", "")                                         # q1 wrong, q2 wrong; q3/q4 skipped
    sess = session_store.get(sid)
    original = sess.current_quiz
    out = v(ctl.retry(sid))
    assert out["panel"]["visible"] and not out["results_group"]["visible"]
    assert "Retry 1" in out["header"] and "0 of 2 answered" in out["header"] and "Question 1 of 2" in out["header"]
    assert qs.current(sess) is not original and qs.current(sess).quiz.round == 1
    assert [q.id for q in qs.current(sess).quiz.questions] == ["q1", "q2"]
    assert sess.quiz_history == [original] and original.submitted and original.result.marks_obtained == 0   # original intact


def test_retry_end_to_end_shows_improvement_and_keeps_both_scores(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "B", "")
    ctl.confirm_submit(sid, "False", "")                                        # q1 wrong, q2 right
    ctl.retry(sid)
    sess = session_store.get(sid)
    retry = qs.current(sess)
    right = retry.quiz.questions[0].correct_answer                              # options were reshuffled: use the real key
    out = v(ctl.confirm_submit(sid, right, ""))
    r = text(out)
    assert "Improvement across attempts" in r and "1 now correct" in r and "0 still wrong" in r
    assert "Original" in r and "Retry 1" in r and "original attempt is kept unchanged" in r
    assert [x.kind for x in sess.quiz_results] == ["original", "retry"]
    assert sess.quiz_results[0].marks_obtained == 1 and sess.quiz_results[1].marks_obtained == 1
    assert "No incorrect questions to retry" in out["retry_btn"]["value"] and out["retry_btn"]["interactive"] is False


def test_retry_with_nothing_wrong_or_before_submit_is_a_polite_noop(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    live = qs.current(session_store.get(sid))
    ctl.retry(sid)                                                               # nothing submitted yet: must not start anything
    assert qs.current(session_store.get(sid)) is live and live.quiz.round == 0 and not live.submitted
    ctl.next(sid, "A", "")
    ctl.confirm_submit(sid, "False", "")
    out = v(ctl.retry(sid))
    assert "no incorrect questions to retry" in out["action_msg"] and out["results_group"]["visible"]       # stays on the results screen


def test_dashboard_counts_originals_and_reports_retries_separately(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "B", "")
    ctl.confirm_submit(sid, "False", "")
    ctl.retry(sid)
    ctl.confirm_submit(sid, qs.current(session_store.get(sid)).quiz.questions[0].correct_answer, "")
    html = render_stats(session_store.get(sid))
    assert ">1<" in html and "+ 1 retry round(s)" in html and "2 answered" not in html


# ====================================================================== practise weak topics
def test_practise_weak_topics_generates_a_targeted_quiz(env):
    rag, ctl, sid, stub = env
    gen(ctl, sid)
    ctl.next(sid, "B", "")
    ctl.confirm_submit(sid, "True", "")                                         # Binary Search + Linear Search both wrong
    from backend.retriever import Scope
    # retrieval order decides the S-labels; find which label the binary-search chunk gets for the objective the app will use
    ranked = rag.retrieve(session_store.get(sid), "Weak topics to practise: Binary Search, Linear Search", Scope(), 5)
    label = f"S{[r.chunk.topic for r in ranked].index('Binary Search') + 1}"
    stub.outputs = [{"questions": [mcq(i, source=label) for i in range(1, 5)]}]       # 2 weak topics -> 4 practice questions
    previous_id = qs.current(session_store.get(sid)).quiz.quiz_id
    out = v(ctl.practise_weak(sid))
    assert out["panel"]["visible"] and "Practice" in out["header"] and not out["results_group"]["visible"]
    prompt = stub.calls[-1]["prompt"]
    assert "Weak topics to practise" in prompt and "Binary Search" in prompt and "Linear Search" in prompt
    a = qs.current(session_store.get(sid))
    assert a.quiz.quiz_id != previous_id and a.quiz.round == 0 and a.quiz.config.mode == "Practice" and not a.submitted


def test_practise_weak_reports_failures_without_losing_results(env):
    _, ctl, sid, stub = env
    gen(ctl, sid)
    ctl.confirm_submit(sid, "B", "")
    stub.outputs = ["not json"]
    out = v(ctl.practise_weak(sid))
    assert "could not produce a valid quiz" in out["action_msg"] and out["results_group"]["visible"]
    assert qs.current(session_store.get(sid)).submitted                          # the finished quiz is still on screen


# ====================================================================== AI-assisted short answers are labelled
def test_ai_graded_short_answer_is_labelled_approximate_in_results(embedder, env):
    rag, _, sid, stub = env
    grader = lambda items: {items[0][0].id: AIGrade(verdict="partial", feedback="Mentions splitting but not the pivot.", matched_points=["partition"])}  # noqa: E731
    gen_ = QuizGenerator(rag, lambda n: stub, CFG, sleep=lambda s: None)
    ctl = QuizController(rag, gen_, grader)
    gen(ctl, sid)
    for _ in range(3):
        ctl.next(sid, None, "")
    out = v(ctl.confirm_submit(sid, None, "It chooses an element and splits the data into smaller and larger parts"))
    r = text(out)
    assert "AI-assisted · approximate" in r and "scored with AI assistance" in r and "approximate judgement" in r
    assert "Mentions splitting but not the pivot." in r and "🟡" in r and "1/2 marks" in r


def test_exact_questions_never_show_the_ai_label(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    out = v(ctl.confirm_submit(sid, "A", ""))
    assert "AI-assisted" not in text(out) and "scored with AI assistance" not in text(out)


# ====================================================================== sidebar honesty
def test_sidebar_lists_exactly_the_built_sections():
    from frontend.layout import PAGES
    keys = [k for k, _, _ in PAGES]
    assert keys == ["dashboard", "generate", "material", "practice", "coding", "analytics", "assistant", "settings"]


# ====================================================================== coding page
def coding_env(outputs, sandbox=None, eval_provider=None, embedder=None):
    stub = StubProvider(outputs)
    cgen = CodingGenerator(lambda n: stub, sandbox, CFG, sleep=lambda s: None)
    evaluator = CodingEvaluator((lambda n: eval_provider) if eval_provider else None, sandbox)
    rag = RAGPipeline(embedder_factory=lambda: embedder)
    qctl = QuizController(rag, QuizGenerator(rag, lambda n: stub, CFG))
    return CodingController(qctl, cgen, evaluator), qctl, stub


def test_coding_quiz_opens_in_the_practice_quiz_engine_with_code_blocks(embedder):
    ctl, qctl, stub = coding_env([CODING_QUIZ, trace_json(q2="0\n2\n4")], embedder=embedder)
    sid = session_store.create()
    status, ok, *view = ctl.generate_quiz(sid, "mixed", "Python", "Arrays", "Mixed", 3, 0)
    assert ok and "Coding quiz ready: 3 questions" in status
    out = v(view)
    assert out["panel"]["visible"] and "Question 1 of 3" in out["header"]
    for secret in (CODING_QUIZ["questions"][0]["explanation"], "0\n2\n4"):
        assert secret not in json.dumps(view, ensure_ascii=False, default=str), secret       # no key before submission
    out = v(qctl.next(sid, "A", ""))                                                         # Q2: output prediction
    assert "<pre" in out["question"] and "for i in range(3)" in out["question"]
    assert out["text"]["visible"] and out["text"]["lines"] == 4 and "exact output" in out["text"]["label"] and not out["radio"]["visible"]
    qctl.next(sid, None, "0\n2\n4")
    res = v(qctl.confirm_submit(sid, "B", ""))
    assert "Correct output" in text(res) and "Your output" in text(res) and "Python" in text(res)


def test_wrong_output_is_scored_exactly_and_whitespace_tolerant(embedder):
    ctl, qctl, _ = coding_env([CODING_QUIZ, trace_json(q2="0\n2\n4")], embedder=embedder)
    sid = session_store.create()
    ctl.generate_quiz(sid, "mixed", "Python", "Arrays", "Mixed", 3, 0)
    qctl.next(sid, None, "")
    qctl.next(sid, None, "0  \n  2\n4   ")                                                  # extra spaces are tolerated
    qctl.confirm_submit(sid, None, "")
    items = {i.question_id: i for i in qs.current(session_store.get(sid)).result.items}
    assert items["q2"].status == "correct" and items["q2"].method == "exact"


def test_coding_quiz_errors_are_friendly(embedder):
    ctl, _, _ = coding_env([CODING_QUIZ], embedder=embedder)
    sid = session_store.create()
    assert "Choose a language" in ctl.generate_quiz(sid, "mixed", "Cobol", "Arrays", "Mixed", 3, 0)[0]
    assert ctl.generate_quiz(sid, "mixed", "Python", "Nope", "Mixed", 3, 0)[1] is False


# ---- workspace
def test_no_sandbox_banner_and_unexecuted_submission_is_never_called_passed(embedder):
    review = {"verdict": "likely_correct", "summary": "Looks right.", "time_complexity": "O(1)", "space_complexity": "O(1)", "suggestions": [],
              "mistake_tags": []}
    ctl, _, stub = coding_env([problem_payload(), trace_json(t0="8", t1="0", t2="-6")], eval_provider=StubProvider([review]), embedder=embedder)
    assert "disabled" in ctl.exec_banner() and "No test case is ever run" in ctl.exec_banner()
    sid = session_store.create()
    ctl.generate_problem(sid, "problem", "Python", "Arrays", "Easy")
    out = w(ctl.ws_view(session_store.get(sid)))
    assert out["ws_panel"]["visible"] and "Double it" in out["problem"] and "AI-traced samples" in out["problem"]
    res = ctl.submit(sid, "Python", "n = int(input())\nprint(n * 2)")
    sub = dict(zip(["status", *WS_KEYS, "perf"], res))
    html = sub["output"]["value"]
    assert "Not executed" in html and "Not run" in html and "Passed" not in html and "tests passed" not in html
    assert "AI review" in html and "advisory" in html and "AI-assisted judgement" in html
    assert "likely correct" in html.lower() and "AI-assessed" in sub["perf"]


def test_with_a_sandbox_results_come_from_execution(embedder):
    ctl, _, _ = coding_env([problem_payload()], sandbox=FakeSandbox(doubling_handler), embedder=embedder)
    assert "execution is enabled" in ctl.exec_banner()
    sid = session_store.create()
    ctl.generate_problem(sid, "problem", "Python", "Arrays", "Easy")
    res = dict(zip(["status", *WS_KEYS, "perf"], ctl.submit(sid, "Python", "n = int(input())\nprint(n * 2)")))
    assert "Executed" in res["output"]["value"] and "4/4" in res["output"]["value"] and "Passed" in res["output"]["value"]
    assert "1 verified by execution" in res["perf"]
    bad = dict(zip(["status", *WS_KEYS, "perf"], ctl.submit(sid, "Python", "print('BAD')")))
    assert "Failed" in bad["output"]["value"] and "expected <code>8</code>" in bad["output"]["value"]
    assert "-6" not in bad["output"]["value"] and "2000" not in bad["output"]["value"]        # hidden expected outputs never shown


def test_reference_solution_and_hidden_tests_never_reach_the_browser_early(embedder):
    ctl, _, _ = coding_env([problem_payload(), trace_json(t0="8", t1="0", t2="-6")], embedder=embedder)
    sid = session_store.create()
    gen_res = ctl.generate_problem(sid, "problem", "Python", "Arrays", "Easy")
    before = json.dumps(gen_res, default=str, ensure_ascii=False)
    assert FRAGMENT not in before
    for hidden in ('"-6"', "2000", "'-3'"):
        assert hidden not in before
    # asking early is refused, and still leaks nothing
    early = ctl.show_solution(sid)
    assert "Submit an attempt first" in early[0] and FRAGMENT not in json.dumps(early, default=str)
    ctl.submit(sid, "Python", "print(1)")
    after_submit = json.dumps(ctl.ws_view(session_store.get(sid)), default=str, ensure_ascii=False)
    assert FRAGMENT not in after_submit                                                      # unlocked but not shown yet
    shown = ctl.show_solution(sid)
    assert shown[2]["value"] == SOLUTION and shown[1]["visible"]                              # only on explicit request


def test_language_switch_reset_and_empty_states(embedder):
    ctl, _, _ = coding_env([problem_payload(), trace_json(t0="8", t1="0", t2="-6")], embedder=embedder)
    sid = session_store.create()
    empty = w(ctl.ws_view(session_store.get(sid)))
    assert empty["ws_empty"]["visible"] and not empty["ws_panel"]["visible"]
    assert "No coding results yet" in ctl.open_page(sid)[-1]
    ctl.generate_problem(sid, "problem", "Python", "Arrays", "Easy")
    cpp = w(ctl.change_language(sid, "C++", "my python draft"))
    assert cpp["lang"]["value"] == "C++" and cpp["editor"]["language"] == "cpp" and "#include" in cpp["editor"]["value"]
    back = w(ctl.change_language(sid, "Python", "my cpp draft"))
    assert back["editor"]["value"] == "my python draft" and back["editor"]["language"] == "python"
    assert w(ctl.reset(sid))["editor"]["value"].startswith("n = int(input())")
    assert "Write some code" in ctl.submit(sid, "Python", "   ")[0]


def test_coding_page_isolated_between_sessions(embedder):
    ctl, _, _ = coding_env([problem_payload(), trace_json(t0="8", t1="0", t2="-6")], embedder=embedder)
    a, b = session_store.create(), session_store.create()
    ctl.generate_problem(a, "problem", "Python", "Arrays", "Easy")
    assert w(ctl.ws_view(session_store.get(b)))["ws_empty"]["visible"]
    assert "Generate a challenge first" in ctl.submit(b, "Python", "print(1)")[0]

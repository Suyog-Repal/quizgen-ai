"""Cycle 5: question collection across calls, requested counts, deferred (soft) grounding checks and the reviewer excerpt."""
import dataclasses

import pytest

from backend.llm_loop import BATCH_SIZE, QuizGenerationError
from backend.quiz_generator import QuizGenerator
from backend.quiz_reviewer import SOURCE_EXCERPT_CHARS, relevant_excerpt
from backend.quiz_validator import QuizValidationError, validate_question
from backend.session_manager import SessionData
from config import load_settings
from conftest import SAMPLE_PAGES, make_pdf
from models.document_models import Chunk, SourceRef
from models.quiz_models import QuizConfig
from providers.base_provider import AuthError, NetworkError, RateLimitError
from quiz_helpers import StubProvider, mcq

TOPICS = ["halving the range", "comparing the middle element", "needing sorted input", "discarding half", "logarithmic steps",
          "finding the target", "repeated division", "middle comparison", "search interval", "sorted array lookup",
          "lower bound", "upper bound"]


def distinct(i, **kw):
    """The i-th clearly different grounded question."""
    return mcq(1, question=f"Question about binary search and {TOPICS[i]} number{i} alpha{i} beta{i} in a sorted array?", **kw)


def questions(*ids, **kw):
    return {"questions": [distinct(i, **kw) for i in ids]}


@pytest.fixture
def loaded(pipeline):
    sess = SessionData("rel")
    pipeline.add_pdfs(sess, [("algorithms.pdf", make_pdf(SAMPLE_PAGES))])
    return sess


def make(pipeline, outputs, review=False, retries=2):
    stub = StubProvider(outputs)
    sleeps = []
    cfg = dataclasses.replace(load_settings(), max_llm_retries=retries, quiz_review=review)
    return QuizGenerator(pipeline, lambda n: stub, cfg, sleep=sleeps.append), stub, sleeps


UNIT = dict(unit="Unit 1: Searching")


# ====================================================================== collecting questions
def test_valid_questions_are_kept_and_only_the_missing_ones_are_requested(pipeline, loaded):
    first = {"questions": [distinct(0), distinct(1, options=["a", "b"]), distinct(2)]}
    g, stub, _ = make(pipeline, [first, questions(3)])
    quiz = g.generate(loaded, QuizConfig(n_questions=3, **UNIT))
    assert [q.id for q in quiz.questions] == ["q1", "q2", "q3"] and not quiz.warnings
    assert "number0" in quiz.questions[0].question and "number3" in quiz.questions[2].question
    top = stub.calls[1]["prompt"]
    assert "exactly 1 questions" in top and "exactly 1 NEW question" in top and "number0" in top.split("already accepted")[1]
    assert "exactly 4 options" in top


def test_large_requests_are_split_into_batches_and_reach_the_count(pipeline, loaded):
    g, stub, _ = make(pipeline, [questions(0, 1, 2, 3, 4), questions(5, 6, 7, 8, 9), questions(10, 11)])
    quiz = g.generate(loaded, QuizConfig(n_questions=12, **UNIT))
    assert len(quiz.questions) == 12 and len({q.id for q in quiz.questions}) == 12 and len(stub.calls) == 3
    assert max(c["max_tokens"] for c in stub.calls) <= 700 * BATCH_SIZE + 1000
    assert "exactly 2 questions" in stub.calls[2]["prompt"]


def test_shortfall_is_declared_and_invalid_questions_are_never_used(pipeline, loaded):
    bad = distinct(1, correct_answer="E")
    g, stub, _ = make(pipeline, [{"questions": [distinct(0), bad]}, {"questions": [bad]}, {"questions": [bad]}])
    quiz = g.generate(loaded, QuizConfig(n_questions=2, **UNIT))
    assert [q.id for q in quiz.questions] == ["q1"] and len(stub.calls) == 3
    assert "Only 1 of 2 questions passed" in quiz.warnings[0] and "correct_answer" not in quiz.warnings[0]


def test_repeated_questions_are_not_counted_twice(pipeline, loaded):
    g, stub, _ = make(pipeline, [questions(0), questions(0), questions(0, 1)])
    quiz = g.generate(loaded, QuizConfig(n_questions=2, **UNIT))
    assert len({q.question for q in quiz.questions}) == 2 and "duplicates an earlier question" in stub.calls[2]["prompt"]


def test_rate_limit_after_progress_waits_and_continues(pipeline, loaded):
    g, stub, sleeps = make(pipeline, [questions(0, 1, 2, 3, 4), RateLimitError("429"), questions(5)])
    quiz = g.generate(loaded, QuizConfig(n_questions=6, **UNIT))
    assert len(quiz.questions) == 6 and sleeps == [20] and not quiz.warnings


@pytest.mark.parametrize("error", [RateLimitError("429"), NetworkError("down"), AuthError("401")])
def test_provider_failure_after_progress_returns_what_passed_and_says_why(error, pipeline, loaded):
    g, _, sleeps = make(pipeline, [questions(0, 1, 2, 3, 4), error])
    quiz = g.generate(loaded, QuizConfig(n_questions=8, **UNIT))
    assert len(quiz.questions) == 5 and "Only 5 of 8" in quiz.warnings[0] and error.user_message in quiz.warnings[0]
    assert len(sleeps) <= 2


def test_nothing_valid_gives_actionable_error(pipeline, loaded):
    g, *_ = make(pipeline, [{"questions": [distinct(0, correct_answer="E")]}])
    with pytest.raises(QuizGenerationError) as err:
        g.generate(loaded, QuizConfig(n_questions=1, **UNIT))
    assert "fewer questions" in err.value.user_message and "add more study material" in err.value.user_message


# ====================================================================== grounding checks
CHUNK = Chunk(chunk_id="c", doc_id="d", file_name="n.pdf", page_start=1, page_end=1,
              text="A stack follows last in first out order. Stacks manage function calls and undo history in a program.")
REF = SourceRef(label="S1", chunk_id="c", file_name="n.pdf", page=1)


def check_one(raw, soft=None, chunk=CHUNK):
    return validate_question(raw, 1, sources={"S1": REF}, chunks={"S1": chunk}, grounded=True, want_type="mixed",
                             want_difficulty="Mixed", soft=soft)


def stack_q(**kw):
    d = dict(type="mcq", question="Which of these is NOT a use of a stack described for a program?",
             options=["Managing function calls", "Keeping undo history", "Scheduling printer jobs across networks", "Last in first out access"],
             correct_answer="C", explanation="Scheduling printer jobs across networks is not a listed use of stacks.", difficulty="Easy",
             source="S1")
    d.update(kw)
    return d


def test_negated_question_is_deferred_to_review_not_rejected_or_trusted():
    with pytest.raises(QuizValidationError):                       # without a reviewer it stays rejected
        check_one(stack_q())
    soft: list[str] = []
    q = check_one(stack_q(), soft)
    assert q.correct_answer == "C" and soft and "source" in soft[0]


def test_named_term_missing_from_source_is_rejected_even_with_a_reviewer():
    raw = stack_q(question="Which structure follows last in first out order for function calls?",
                  options=["Priority heap", "Stack", "Circular buffer", "Linked graph"], correct_answer="A",
                  explanation="A priority heap follows last in first out order.")
    with pytest.raises(QuizValidationError, match="does not appear in the cited source"):
        check_one(raw, [])


def test_plural_and_inflected_wording_counts_as_support():
    raw = stack_q(question="What do stacks manage in a running program?", options=["Managed function calling", "Sorting numbers", "Network packets", "Colour palettes"],
                  correct_answer="A", explanation="Stacks manage function calls.")
    assert check_one(raw).correct_answer == "A"


def test_hint_names_another_passage_but_never_moves_the_citation():
    other = Chunk(chunk_id="e", doc_id="d", file_name="n.pdf", page_start=2, page_end=2,
                  text="A queue serves printer jobs in arrival order across the network scheduler.")
    raw = stack_q(question="What does a stack schedule in a program order?", correct_answer="A",
                  options=["Printer jobs arrival scheduler", "Function calls", "Undo history", "Nothing"],
                  explanation="Printer jobs arrival scheduler.")
    with pytest.raises(QuizValidationError) as err:
        validate_question(raw, 1, sources={"S1": REF, "S2": REF.model_copy(update={"label": "S2", "chunk_id": "e"})},
                          chunks={"S1": CHUNK, "S2": other}, grounded=True, want_type="mixed", want_difficulty="Mixed")
    assert any("passage S2 appears to contain that answer" in e for e in err.value.errors)


def test_extra_key_points_are_trimmed_instead_of_rejecting_the_question():
    raw = dict(type="short_answer", question="Explain how a stack orders items for function calls in a program.",
               correct_answer="A stack follows last in first out order.", key_points=[f"stack{i}" for i in range(9)],
               explanation="Stacks follow last in first out order.", difficulty="Easy", source="S1")
    assert len(check_one(raw).key_points) == 6


def test_negated_question_needs_the_reviewer_to_agree(pipeline, loaded):
    negated = mcq(1, question="Which of these is NOT something binary search does on a sorted array target?",
                  options=["Halving the sorted range", "Comparing the middle element", "Painting the quarterly office walls", "Discarding half"],
                  correct_answer="C", explanation="Painting the quarterly office walls is not part of binary search.")
    ok = {"reviews": [{"id": "q1", "answer_supported": True, "explanation_consistent": True, "unambiguous": True}]}
    g, *_ = make(pipeline, [{"questions": [negated]}, ok], review=True)
    assert len(g.generate(loaded, QuizConfig(n_questions=1, **UNIT)).questions) == 1
    g, *_ = make(pipeline, [{"questions": [negated]}, "not json"], review=True, retries=0)
    with pytest.raises(QuizGenerationError):                       # reviewer unavailable: the doubtful question is not used
        g.generate(loaded, QuizConfig(n_questions=1, **UNIT))


# ====================================================================== reviewer excerpt
def test_reviewer_excerpt_includes_the_relevant_later_sentences():
    filler = "This sentence talks about unrelated administrative matters and timetables. " * 60
    text = filler + "The Pelican Stack has a fixed capacity of thirty seven elements."
    got = relevant_excerpt(text, "What is the capacity of the Pelican Stack?")
    assert "Pelican Stack has a fixed capacity" in got and len(got) <= SOURCE_EXCERPT_CHARS
    assert relevant_excerpt("short passage", "anything") == "short passage"


# ====================================================================== daily limits are reported as such
@pytest.mark.parametrize("detail,daily", [
    ("429 Rate limit reached on tokens per day (TPD): Limit 200000, Used 198413", True),
    ("429 RESOURCE_EXHAUSTED quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier", True),
    ("429 You exceeded your current quota. Please retry in 17h23m44s", True),
    ("429 Rate limit reached on tokens per minute (TPM): Limit 8000. Please try again in 1.08s", False),
    ("429 Please retry in 23.5s", False)])
def test_daily_quota_messages_do_not_tell_the_student_to_wait_a_moment(detail, daily):
    err = RateLimitError(detail)
    assert err.daily is daily and ("daily limit" in err.user_message) is daily and "rate limit" in err.user_message.lower()


def test_no_pointless_waiting_when_the_daily_limit_is_hit_mid_quiz(pipeline, loaded):
    g, _, sleeps = make(pipeline, [questions(0, 1, 2, 3, 4), RateLimitError("tokens per day (TPD)")])
    quiz = g.generate(loaded, QuizConfig(n_questions=6, **UNIT))
    assert len(quiz.questions) == 5 and sleeps == [] and "daily limit" in quiz.warnings[0]

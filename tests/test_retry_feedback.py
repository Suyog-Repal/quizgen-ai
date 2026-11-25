"""Cycle 3 / Phase 6: retry-incorrect, original-attempt preservation, improvement tracking, performance feedback."""
import copy

import pytest

from backend import quiz_session as qs
from backend.feedback import build_feedback, topic_scores
from backend.quiz_retry import build_retry_quiz, improvement, retry_candidates
from backend.session_manager import SessionData
from models.quiz_models import Quiz, QuizConfig
from quiz_helpers import fill, mcq, short, tf
from test_evaluation import Q


def make_quiz(**cfg):
    qs_ = [Q(mcq(source=""), 1), Q(tf(source=""), 2), Q(fill(source=""), 3), Q(short(source=""), 4),
           Q(mcq(2, source="", topic="Binary Search", options=["Hashing", "Binary search", "Bubble sort", "Linear search"], correct_answer="B",
                 explanation="Binary search discards half of the remaining range each step."), 5)]
    return Quiz(title="Algos", config=QuizConfig(**cfg), questions=qs_)


def submitted(sess, answers, quiz=None, grader=None):
    a = qs.start_attempt(sess, quiz or make_quiz())
    a.answers = dict(answers)
    qs.submit(sess, a, grader=grader)
    return a


WRONG_SOME = {"q1": "A", "q2": "True", "q3": "O(n^2)", "q5": "B"}  # q1 ok, q2 wrong, q3 wrong, q4 skipped, q5 ok


def test_retry_contains_only_incorrect_questions_not_skipped_or_correct():
    sess = SessionData("s")
    a = submitted(sess, WRONG_SOME)
    assert [q.id for q in retry_candidates(a)] == ["q2", "q3"]
    quiz = build_retry_quiz(a)
    assert [q.id for q in quiz.questions] == ["q2", "q3"] and quiz.round == 1 and quiz.title.startswith("Retry 1: ")
    assert quiz.root_quiz_id == a.quiz.root_quiz_id and quiz.quiz_id != a.quiz.quiz_id and quiz.config.mode == "Practice"


def test_nothing_to_retry_when_all_correct_or_not_submitted():
    sess = SessionData("s")
    a = submitted(sess, {"q1": "A", "q5": "B"})
    assert build_retry_quiz(a) is None
    live = qs.start_attempt(sess, make_quiz())
    assert build_retry_quiz(live) is None  # unsubmitted attempts cannot be retried


def test_original_attempt_and_score_are_preserved_when_retrying():
    sess = SessionData("s")
    a = submitted(sess, WRONG_SOME)
    snapshot = copy.deepcopy(a.model_dump())
    result_before = a.result.model_copy(deep=True)
    retry = qs.start_attempt(sess, build_retry_quiz(a))
    retry.answers = {"q2": "False", "q3": "O(n log n)"}
    qs.submit(sess, retry)
    assert a.model_dump() == snapshot and a.result == result_before                 # original untouched
    assert sess.quiz_history == [a, retry]                                          # both archived separately
    assert [r.kind for r in sess.quiz_results] == ["original", "retry"] and sess.quiz_results[0] is a.result
    assert sess.quiz_results[0].marks_obtained == 2 and sess.quiz_results[1].marks_obtained == 2


def test_retry_attempts_are_tracked_separately_with_round_numbers():
    sess = SessionData("s")
    a = submitted(sess, WRONG_SOME)
    r1 = qs.start_attempt(sess, build_retry_quiz(a))
    r1.answers = {"q2": "False"}                                                   # q2 fixed, q3 skipped
    qs.submit(sess, r1)
    assert r1.result.kind == "retry" and r1.result.round == 1 and r1.result.root_quiz_id == a.quiz.root_quiz_id
    assert [q.id for q in retry_candidates(r1)] == []                               # q3 was skipped, not wrong
    r1b = qs.start_attempt(sess, build_retry_quiz(submitted(SessionData("t"), {"q1": "A", "q2": "True"})))
    assert r1b.quiz.round == 1


def test_retry_of_a_retry_increments_round_and_keeps_title_clean():
    sess = SessionData("s")
    a = submitted(sess, WRONG_SOME)
    r1 = qs.start_attempt(sess, build_retry_quiz(a))
    r1.answers = {"q2": "True", "q3": "O(n^2)"}                                     # both still wrong
    qs.submit(sess, r1)
    q2 = build_retry_quiz(r1)
    assert q2.round == 2 and q2.title == "Retry 2: Algos" and q2.root_quiz_id == a.quiz.root_quiz_id


def test_mcq_options_are_reshuffled_but_the_key_still_points_at_the_same_answer():
    sess = SessionData("s")
    a = submitted(sess, {"q1": "D", "q5": "A"})                                     # both MCQs wrong
    original = {q.id: q.options[ord(q.correct_answer) - 65] for q in a.quiz.questions if q.type == "mcq"}
    retry = build_retry_quiz(a)
    assert {q.id for q in retry.questions} == {"q1", "q5"}
    for q in retry.questions:
        assert q.options[ord(q.correct_answer) - 65] == original[q.id] and sorted(q.options) == sorted(a.quiz.questions[int(q.id[1]) - 1].options)
    assert [q.options for q in retry.questions] != [q.options for q in a.quiz.questions if q.id in ("q1", "q5")]  # actually reordered
    # the original quiz objects were not mutated by the shuffle
    assert a.quiz.questions[0].options == ["Binary search", "Linear search", "Bubble sort", "Hashing"] and a.quiz.questions[0].correct_answer == "A"


def test_retry_keeps_sources_and_explanations():
    from models.document_models import SourceRef
    quiz = make_quiz()
    quiz.questions[1].source = SourceRef(label="S2", chunk_id="d-c1", file_name="a.pdf", page=2, unit="U", topic="Linear Search")
    sess = SessionData("s")
    a = submitted(sess, {"q2": "True"}, quiz)
    q = build_retry_quiz(a).questions[0]
    assert q.source.page == 2 and q.source.chunk_id == "d-c1" and q.explanation == quiz.questions[1].explanation


def test_improvement_between_attempts():
    sess = SessionData("s")
    a = submitted(sess, WRONG_SOME)                                                # 2/6 marks: q1 + q5
    assert improvement(sess.quiz_history, a.quiz.root_quiz_id) is None            # no retry yet
    r1 = qs.start_attempt(sess, build_retry_quiz(a))
    r1.answers = {"q2": "False", "q3": "n log n"}                                  # both fixed
    qs.submit(sess, r1)
    imp = improvement(sess.quiz_history, a.quiz.root_quiz_id)
    assert [r.label for r in imp.rounds] == ["Original", "Retry 1"]
    assert (imp.originally_wrong, imp.fixed, imp.still_wrong, imp.not_retried) == (2, 2, 0, 0)
    assert (imp.original_marks, imp.combined_marks, imp.total_marks) == (2, 4, 6)
    assert imp.original_pct == 33.3 and imp.combined_pct == 66.7
    assert imp.rounds[1].accuracy == 100.0


def test_improvement_with_partially_fixed_and_unretried_questions():
    sess = SessionData("s")
    a = submitted(sess, {"q1": "B", "q2": "True", "q3": "bad", "q5": "A"})         # q1,q2,q3,q5 wrong; q4 skipped
    r1 = qs.start_attempt(sess, build_retry_quiz(a))
    q1 = next(q for q in r1.quiz.questions if q.id == "q1")                         # options were reshuffled: pick a letter that is wrong
    r1.answers = {"q1": next(l for l in "ABCD" if l != q1.correct_answer)}
    qs.submit(sess, r1)
    imp = improvement(sess.quiz_history, a.quiz.root_quiz_id)
    assert imp.originally_wrong == 4 and imp.fixed == 0 and imp.still_wrong == 1 and imp.not_retried == 3


def test_sessions_do_not_share_attempt_history():
    s1, s2 = SessionData("a"), SessionData("b")
    a = submitted(s1, WRONG_SOME)
    assert s2.quiz_history == [] and improvement(s2.quiz_history, a.quiz.root_quiz_id) is None


# ---------------- feedback ----------------
def fb_for(answers, quiz=None):
    sess = SessionData("s")
    a = submitted(sess, answers, quiz)
    return build_feedback(a.result, a.quiz), a


def test_feedback_identifies_strong_and_weak_topics_from_answered_questions_only():
    fb, _ = fb_for({"q1": "A", "q2": "True", "q3": "wrong", "q5": "B"})
    assert set(fb.strong) == {"Binary Search"} and set(fb.weak) == {"Linear Search", "Merge Sort"}
    assert fb.not_attempted == ["Quick Sort"]                                       # q4 skipped: not weak, just not attempted
    assert any("skipped" in s and "Quick Sort" in s for s in fb.suggestions)


def test_feedback_revision_points_come_from_real_sources():
    from models.document_models import SourceRef
    quiz = make_quiz()
    quiz.questions[1].source = SourceRef(label="S1", chunk_id="c", file_name="notes.pdf", page=7, unit="U1", topic="Linear Search")
    fb, _ = fb_for({"q2": "True"}, quiz)
    assert "Linear Search — see notes.pdf, p.7" in fb.revise


def test_next_difficulty_rules():
    perfect, _ = fb_for({"q1": "A", "q2": "False", "q3": "n log n", "q5": "B"})     # 4/4 answered, mostly Easy/Medium
    assert perfect.next_difficulty in ("Medium", "Hard") and "right" in perfect.difficulty_reason
    poor, _ = fb_for({"q1": "D", "q2": "True", "q3": "x", "q5": "A"})
    assert poor.next_difficulty == "Easy" and "stay at this level" in poor.difficulty_reason  # already at the lowest level
    hard_quiz = make_quiz()
    for q in hard_quiz.questions:
        q.difficulty = "Hard"
    fell, _ = fb_for({"q1": "D", "q2": "True", "q3": "x", "q5": "A"}, hard_quiz)
    assert fell.next_difficulty == "Medium" and "build confidence" in fell.difficulty_reason  # 0% at Hard -> step down one level
    few, _ = fb_for({"q1": "A"})
    assert not few.enough_data and "too few" in few.difficulty_reason


def test_no_answers_gives_no_invented_feedback():
    fb, a = fb_for({})
    assert not fb.enough_data and fb.strong == [] and fb.weak == [] and fb.next_difficulty == ""
    assert "No questions were answered" in fb.difficulty_reason


def test_suggestions_reference_retry_and_weak_topic_practice():
    fb, a = fb_for({"q1": "D", "q2": "True"})
    text = " ".join(fb.suggestions)
    assert "Retry incorrect" in text and "2 question(s)" in text and "Practise" in text


def test_topic_scores_are_sorted_weakest_first_and_skipped_last():
    fb, a = fb_for({"q1": "A", "q2": "True", "q3": "x"})
    scores = topic_scores(a.result, a.quiz)
    answered = [s for s in scores if s.answered]
    assert [s.pct for s in answered] == sorted(s.pct for s in answered) and scores[-1].answered == 0

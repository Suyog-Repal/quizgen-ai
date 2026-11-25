"""Phase 8: analytics calculations, empty states, topic aggregation, retry vs original tracking, charts."""
import pytest

from analytics_helpers import RIGHT, WRONG, submit_code, take_quiz
from backend import analytics as an
from backend import quiz_session as qs
from backend.feedback import recommend_level
from backend.quiz_retry import build_retry_quiz
from backend.session_manager import SessionData
from frontend import charts
from frontend.dashboard import render_stats


def two_quizzes(sess):
    # quiz 1: Arrays 0/2, Trees 1/1, one skipped. quiz 2: Arrays 2/2, Trees 1/1.
    a = take_quiz(sess, [("Arrays", "Easy", WRONG), ("arrays", "Easy", WRONG), ("Trees", "Medium", RIGHT), ("Graphs", "Hard", None)], at=1000)
    b = take_quiz(sess, [("Arrays", "Easy", RIGHT), ("Arrays", "Medium", RIGHT), ("Trees", "Medium", RIGHT)], at=2000, subject="data structures")
    return a, b


def retry_all_right(sess, attempt, at):
    retry = qs.start_attempt(sess, build_retry_quiz(attempt), now=at)
    for q in retry.quiz.questions:
        qs.save_answer(sess, retry, q.id, q.correct_answer, now=at + 1)
    qs.submit(sess, retry, now=at + 10)
    return retry


# ====================================================================== calculations
def test_overview_totals_accuracy_and_average_score():
    sess = SessionData("a")
    two_quizzes(sess)
    o = an.overview(sess)
    assert (o.original_quizzes, o.academic_quizzes, o.coding_quizzes, o.retry_rounds) == (2, 2, 0, 0)
    t = o.totals
    assert (t.correct, t.partial, t.incorrect, t.unanswered, t.answered, t.total) == (4, 0, 2, 1, 6, 7)
    assert t.accuracy == pytest.approx(66.7)                       # correct / answered, skipped excluded
    assert o.average_score == pytest.approx((25.0 + 100.0) / 2)    # mean of per-quiz marks %, not pooled marks
    assert t.score_pct == pytest.approx(4 / 7 * 100, abs=0.1)
    assert o.practice_sessions == 2


def test_trend_compares_latest_with_earlier_average_and_needs_two_quizzes():
    sess = SessionData("a")
    take_quiz(sess, [("Arrays", "Easy", WRONG), ("Arrays", "Easy", WRONG)], at=1000)
    assert an.overview(sess).trend is None
    take_quiz(sess, [("Arrays", "Easy", RIGHT), ("Arrays", "Easy", WRONG)], at=2000)
    take_quiz(sess, [("Arrays", "Easy", RIGHT), ("Arrays", "Easy", RIGHT)], at=3000)
    tr = an.overview(sess).trend
    assert (tr.latest, tr.earlier_average, tr.first, tr.quizzes, tr.delta, tr.direction) == (100.0, 25.0, 0.0, 3, 75.0, "up")


def test_attempts_are_ordered_by_submission_time_with_running_accuracy():
    sess = SessionData("a")
    take_quiz(sess, [("Arrays", "Easy", RIGHT)], at=5000, title="later")
    take_quiz(sess, [("Arrays", "Easy", WRONG)], at=1000, title="earlier")
    rows = an.attempt_rows(sess)
    assert [(r.number, r.title, r.cumulative_accuracy) for r in rows] == [(1, "earlier", 0.0), (2, "later", 50.0)]


def test_subject_and_difficulty_grouping_is_case_insensitive_and_ordered():
    sess = SessionData("a")
    two_quizzes(sess)
    subjects = an.subject_performance(sess)
    assert list(subjects) == ["Data Structures"] and subjects["Data Structures"].total == 7
    diff = an.difficulty_performance(sess)
    assert list(diff) == ["Easy", "Medium", "Hard"]
    assert (diff["Easy"].correct, diff["Easy"].answered) == (1, 3) and (diff["Medium"].correct, diff["Medium"].answered) == (3, 3)
    assert diff["Hard"].answered == 0 and diff["Hard"].accuracy is None          # skipped only: no accuracy invented


def test_unnamed_and_coding_subjects_get_clear_labels():
    sess = SessionData("a")
    take_quiz(sess, [("Arrays", "Easy", RIGHT)], subject="  ", at=1)
    take_quiz(sess, [("Arrays", "Easy", RIGHT)], subject="Python Arrays", domain="coding", language="Python", at=2)
    assert set(an.subject_performance(sess)) == {"Subject not specified", "Programming (Python)"}
    o = an.overview(sess)
    assert (o.coding_quizzes, o.academic_quizzes) == (1, 1) and o.coding.quiz_answered == 1


# ====================================================================== topic-wise aggregation
def test_topic_analysis_merges_spellings_classifies_and_detects_improvement():
    sess = SessionData("a")
    two_quizzes(sess)
    topics = {t.topic: t for t in an.topic_analysis(sess)}
    assert set(topics) == {"Arrays", "Trees", "Graphs"}
    arrays = topics["Arrays"]
    assert (arrays.quiz.correct, arrays.quiz.answered, arrays.unresolved) == (2, 4, 2)
    assert arrays.status == "weak" and arrays.change == 100.0 and arrays.improved      # 0% then 100%
    assert topics["Trees"].status == "strong" and topics["Trees"].change == 0 and not topics["Trees"].improved
    g = topics["Graphs"]
    assert g.status == "insufficient" and g.success_pct is None and g.quiz.unanswered == 1   # skipping is not weakness


def test_one_answer_is_never_enough_to_call_a_topic_strong_or_weak():
    sess = SessionData("a")
    take_quiz(sess, [("Heaps", "Easy", RIGHT), ("Tries", "Easy", WRONG)])
    status = {t.topic: t.status for t in an.topic_analysis(sess)}
    assert status == {"Heaps": "insufficient", "Tries": "revise"}


def test_revise_band_and_declined_topic():
    sess = SessionData("a")
    take_quiz(sess, [("Sets", "Easy", RIGHT)] * 3, at=1)
    take_quiz(sess, [("Sets", "Easy", RIGHT), ("Sets", "Easy", WRONG)], at=2)
    sets = an.topic_analysis(sess)[0]
    assert sets.success_pct == 80.0 and sets.status == "strong" and sets.declined
    take_quiz(sess, [("Sets", "Easy", WRONG)], at=3)
    assert an.topic_analysis(sess)[0].status == "revise"


def test_topic_analysis_combines_quiz_and_coding_results_keeping_verification_separate():
    sess = SessionData("a")
    take_quiz(sess, [("Arrays", "Easy", RIGHT)], domain="coding", language="Python")
    submit_code(sess, "verified", pid="p1")
    submit_code(sess, "ai", pid="p2")
    submit_code(sess, "failed", pid="p3", mistakes=["off_by_one"])
    t = an.topic_analysis(sess)[0]
    assert (t.coding_attempted, t.coding_verified, t.coding_ai, t.quiz.correct) == (3, 1, 1, 1)
    assert t.evidence == 4 and t.success_pct == 75.0 and t.status == "revise"      # coding quiz counted once, not twice
    c = an.overview(sess).coding
    assert (c.problems_attempted, c.problems_completed, c.completed_verified, c.completed_ai) == (3, 2, 1, 1)
    assert an.frequent_mistakes(sess).coding == [("off_by_one", 1)]


# ====================================================================== retries vs originals
def test_retries_do_not_change_headline_numbers_but_show_improvement():
    sess = SessionData("a")
    a, _ = two_quizzes(sess)
    before = an.overview(sess)
    retry_all_right(sess, a, 3000)
    after = an.overview(sess)
    assert (after.original_quizzes, after.retry_rounds, after.retry_answered) == (2, 1, 2)
    assert after.totals == before.totals and after.average_score == before.average_score and after.trend == before.trend
    assert after.practice_sessions == 3
    rows = an.attempt_rows(sess)
    assert [(r.kind, r.number) for r in rows] == [("original", 1), ("original", 2), ("retry", 1)]
    assert rows[-1].cumulative_accuracy is None
    family, = an.retry_families(sess)
    assert family.improvement.originally_wrong == 2 and family.improvement.fixed == 2
    assert family.improvement.combined_pct > family.improvement.original_pct
    arrays = next(t for t in an.topic_analysis(sess) if t.topic == "Arrays")
    assert arrays.quiz.answered == 4 and arrays.unresolved == 0 and arrays.fixed_on_retry == 2


def test_frequent_mistakes_counts_repeat_misses_across_retries():
    sess = SessionData("a")
    a = take_quiz(sess, [("Arrays", "Easy", WRONG), ("Trees", "Easy", RIGHT)], at=1)
    retry = qs.start_attempt(sess, build_retry_quiz(a), now=2)
    q = retry.quiz.questions[0]
    qs.save_answer(sess, retry, q.id, next(x for x in "ABCD" if x != q.correct_answer), now=3)
    qs.submit(sess, retry, now=4)
    m = an.frequent_mistakes(sess)
    assert m.topics == [("Arrays", 2)] and m.questions[0].times == 2 and "Arrays" in m.questions[0].question


# ====================================================================== learning progress
def test_next_topics_weak_first_then_unpractised_material(pipeline, sample_pdf):
    sess = SessionData("a")
    pipeline.add_pdfs(sess, [("algorithms.pdf", sample_pdf)])
    take_quiz(sess, [("Binary Search", "Easy", WRONG), ("Binary Search", "Easy", WRONG)])
    recs = an.next_topics(sess)
    assert recs[0].topic == "Binary Search" and recs[0].reason.startswith("Weak")
    assert {"Linear Search", "Merge Sort"} <= {r.topic for r in recs[1:]}
    assert all("not practised" in r.reason for r in recs[1:])


@pytest.mark.parametrize("answers,expected_level,word", [
    ([RIGHT] * 4, "Medium", "move up"),
    ([WRONG] * 4, "Easy", "stay at"),
    ([RIGHT] * 3 + [WRONG], "Easy", "stay at"),
    ([RIGHT], "Easy", "answer a few more"),
])
def test_difficulty_progression(answers, expected_level, word):
    sess = SessionData("a")
    take_quiz(sess, [("Arrays", "Easy", x) for x in answers])
    p = an.quiz_progression(sess)
    assert p.suggested == expected_level and word in p.reason


def test_shared_level_rule():
    assert recommend_level("Easy", 90, 3) == ("Medium", True)
    assert recommend_level("Hard", 90, 9) == ("Hard", True)
    assert recommend_level("Hard", 20, 9) == ("Medium", True)
    assert recommend_level("Medium", 100, 2) == ("Medium", False)


# ====================================================================== empty states: nothing is invented
def test_empty_session_has_no_numbers_and_no_charts():
    sess = SessionData("a")
    o = an.overview(sess)
    assert not o.has_data and o.average_score is None and o.totals.accuracy is None and o.trend is None
    assert an.topic_analysis(sess) == [] and an.next_topics(sess) == [] and an.retry_families(sess) == []
    assert an.quiz_progression(sess).suggested == ""
    rows = an.attempt_rows(sess)
    for figure in (charts.score_over_time(rows), charts.accuracy_trend(rows), charts.outcomes(o.totals),
                   charts.accuracy_bars({}), charts.coding_outcomes(o.coding), charts.coding_bars({}), charts.retry_improvement([])):
        assert figure is None


def test_unsubmitted_quiz_is_not_analysed():
    sess = SessionData("a")
    attempt = take_quiz(sess, [("Arrays", "Easy", RIGHT)])
    sess.quiz_history.clear(); sess.quiz_results.clear()
    qs.start_attempt(sess, attempt.quiz.model_copy(), now=5)
    assert not an.overview(sess).has_data


# ====================================================================== charts
def test_trend_charts_need_two_attempts_and_plot_real_values():
    sess = SessionData("a")
    take_quiz(sess, [("Arrays", "Easy", WRONG), ("Arrays", "Easy", RIGHT)], at=1)
    assert charts.score_over_time(an.attempt_rows(sess)) is None and charts.accuracy_trend(an.attempt_rows(sess)) is None
    take_quiz(sess, [("Arrays", "Easy", RIGHT)], at=2)
    rows = an.attempt_rows(sess)
    score = charts.score_over_time(rows)
    assert list(score.data[0].x) == [1, 2] and list(score.data[0].y) == [50.0, 100.0]
    trend = charts.accuracy_trend(rows)
    assert [t.name for t in trend.data] == ["This quiz", "Running overall"]
    assert list(trend.data[1].y) == [50.0, pytest.approx(66.7)] and trend.layout.showlegend


def test_bar_charts_skip_unanswered_groups_and_escape_names():
    sess = SessionData("a")
    take_quiz(sess, [("<a href='x'>Evil</a>", "Easy", RIGHT), ("Skipped", "Hard", None)])
    fig = charts.accuracy_bars(an.topic_performance(sess))
    assert len(fig.data[0].y) == 1 and "<a" not in fig.data[0].y[0] and "&lt;a" in fig.data[0].y[0]
    assert list(fig.data[0].x) == [100.0]
    assert list(charts.outcomes(an.overview(sess).totals).data[0].x) == [1, 0, 0, 1]


def test_truncated_labels_stay_distinct():
    long = "A very long topic name that will certainly be cut off "
    sess = SessionData("a")
    take_quiz(sess, [(long + "one", "Easy", RIGHT), (long + "two", "Easy", WRONG)])
    labels = charts.accuracy_bars(an.topic_performance(sess)).data[0].y
    assert len(labels) == len(set(labels)) == 2


def test_dashboard_and_analytics_agree():
    sess = SessionData("a")
    two_quizzes(sess)
    html = render_stats(sess)
    assert "67%" in html and ">2<" in html and "4 / 7 marks" in html

"""Every analytics number, chart series and export recomputed independently from randomly generated sessions."""
import csv
import io
import random

import pytest

from analytics_helpers import RIGHT, WRONG, submit_code, take_quiz
from backend import analytics as an
from backend import exporter
from backend import quiz_session as qs
from backend.quiz_retry import build_retry_quiz
from backend.session_manager import SessionData
from frontend import charts

TOPICS = ["Arrays", "Trees", "Graphs", "Hashing"]
LEVELS = ["Easy", "Medium", "Hard"]


def build(seed):
    rng = random.Random(seed)
    sess = SessionData(f"s{seed}")
    truth, attempts = [], []
    for k in range(rng.randint(2, 6)):
        spec = [(rng.choice(TOPICS), rng.choice(LEVELS), rng.choice([RIGHT, WRONG, None])) for _ in range(rng.randint(1, 6))]
        attempts.append(take_quiz(sess, spec, at=1000 + 500 * k, subject=rng.choice(["DSA", "Maths"])))
        truth.append(spec)
    retried = 0
    for a in attempts:
        retry = build_retry_quiz(a)
        if retry and rng.random() < 0.6:
            active = qs.start_attempt(sess, retry, now=9000 + retried * 100)
            for q in retry.questions:
                qs.save_answer(sess, active, q.id, rng.choice("ABCD"), now=9001 + retried * 100)
            qs.submit(sess, active, now=9002 + retried * 100)
            retried += 1
    for p in range(rng.randint(0, 5)):
        submit_code(sess, rng.choice(["verified", "ai", "failed"]), pid=f"p{rng.randint(0, 2)}", topic=rng.choice(TOPICS))
    return sess, truth, retried


@pytest.mark.parametrize("seed", range(25))
def test_numbers_charts_and_exports_agree_with_an_independent_count(seed):
    sess, truth, retried = build(seed)
    flat = [x for quiz in truth for x in quiz]
    right = sum(a == RIGHT for *_, a in flat)
    wrong = sum(a == WRONG for *_, a in flat)
    skipped = sum(a is None for *_, a in flat)
    o = an.overview(sess)
    assert (o.original_quizzes, o.retry_rounds) == (len(truth), retried)
    assert (o.totals.correct, o.totals.incorrect, o.totals.unanswered, o.totals.answered) == (right, wrong, skipped, right + wrong)
    assert o.totals.accuracy == (round(right / (right + wrong) * 100, 1) if right + wrong else None)
    scores = [round(sum(a == RIGHT for *_, a in q) / len(q) * 100, 1) for q in truth]
    assert o.average_score == pytest.approx(sum(scores) / len(scores), abs=0.1)

    rows = an.attempt_rows(sess)
    assert list(charts.score_over_time(rows).data[0].y) == pytest.approx(scores)
    assert list(charts.outcomes(o.totals).data[0].x) == [right, 0, wrong, skipped]
    for label, table in (("topic", an.topic_performance(sess)), ("level", an.difficulty_performance(sess))):
        index = 0 if label == "topic" else 1
        for name, tally in table.items():
            mine = [x[2] for x in flat if x[index] == name]
            assert (tally.total, tally.correct, tally.unanswered) == (len(mine), mine.count(RIGHT), mine.count(None)), name
        fig = charts.accuracy_bars(table, keep_order=label == "level")
        drawn = [t.accuracy for t in table.values() if t.answered]
        assert (fig is None and not drawn) or sorted(fig.data[0].x) == pytest.approx(sorted(drawn))
    trend = charts.accuracy_trend(rows)
    if trend is not None:
        assert trend.data[1].y[-1] == pytest.approx(o.totals.accuracy)

    problems = {}
    for rec in sess.coding_progress:
        cur = problems.setdefault(rec["problem_id"], [False, False])
        cur[0] |= rec["completed"]
        cur[1] |= rec["completed_ai"]
    verified = sum(v for v, _ in problems.values())
    ai_only = sum(a and not v for v, a in problems.values())
    assert (o.coding.problems_attempted, o.coding.completed_verified, o.coding.completed_ai) == (len(problems), verified, ai_only)
    if problems:
        assert list(charts.coding_outcomes(o.coding).data[0].x) == [verified, ai_only, len(problems) - verified - ai_only]
    families = an.retry_families(sess)
    assert len(families) == retried
    if families:
        fig = charts.retry_improvement(families)
        assert list(fig.data[0].x) == pytest.approx([f.improvement.original_pct for f in families])

    quiz_csv = list(csv.DictReader(io.StringIO(exporter._csv(exporter.QUIZ_HEADERS, exporter.quiz_rows(sess)))))
    originals = [r for r in quiz_csv if r["attempt_type"] == "original"]
    assert len(quiz_csv) == len(truth) + retried and sum(int(r["correct"]) for r in originals) == right
    topic_csv = exporter.topic_rows(sess)
    assert sum(r["quiz_answered"] for r in topic_csv) == right + wrong
    assert sum(r["coding_problems_attempted"] for r in topic_csv) == len(problems)

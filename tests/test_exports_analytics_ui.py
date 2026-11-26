"""Phase 8: CSV / PDF export from real session data, and the analytics page controller."""
import csv
import io
from pathlib import Path

import fitz
import pytest

from analytics_helpers import RIGHT, WRONG, submit_code, take_quiz
from backend import analytics as an
from backend import exporter
from backend.session_manager import SessionData, store as session_store
from frontend.analytics_ui import CHARTS, VIEW_KEYS, AnalyticsController


def read(path):
    raw = Path(path).read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


@pytest.fixture
def full():
    sess = SessionData("x")
    take_quiz(sess, [("Arrays", "Easy", WRONG), ("Trees", "Medium", RIGHT), ("Graphs", "Hard", None)], at=1000, title="First, \"quoted\" quiz")
    take_quiz(sess, [("Arrays", "Easy", RIGHT), ("Output", "Easy", RIGHT)], at=2000, domain="coding", language="Python")
    submit_code(sess, "verified", pid="p1")
    submit_code(sess, "ai", pid="p2", topic="Strings")
    yield sess
    exporter.discard_exports(sess)


def test_quiz_history_csv_matches_the_session(full):
    path, message = exporter.export_file(full, "quiz")
    rows = read(path)
    assert Path(path).name == "quiz_history.csv" and "2 rows" in message
    first = rows[0]
    assert first["title"] == 'First, "quoted" quiz' and first["attempt_type"] == "original"
    assert (first["total_questions"], first["answered"], first["correct"], first["incorrect"], first["unanswered"]) == ("3", "2", "1", "1", "1")
    assert float(first["score_percent"]) == 33.3 and float(first["accuracy_percent"]) == 50.0 and first["submitted_at"].startswith("19")
    assert rows[1]["domain"] == "coding"


def test_coding_csv_separates_verified_ai_and_quiz_rows(full):
    rows = read(exporter.export_file(full, "coding")[0])
    subs = [r for r in rows if r["record_type"] == "code_submission"]
    assert [(r["completed_verified_by_execution"], r["completed_ai_assessed_only"]) for r in subs] == [("True", "False"), ("False", "True")]
    assert subs[0]["result_basis"] == "executed in sandbox" and subs[0]["tests_passed"] == "2"
    assert "NOT executed" in subs[1]["result_basis"] and subs[1]["tests_passed"] == ""      # no pass count without execution
    assert [r["question_status"] for r in rows if r["record_type"] == "coding_quiz_question"] == ["correct", "correct"]
    assert "SECRET-REFERENCE" not in Path(exporter.export_file(full, "coding")[0]).read_text(encoding="utf-8-sig")


def test_topic_csv_equals_the_analytics(full):
    rows = {r["topic"]: r for r in read(exporter.export_file(full, "topics")[0])}
    expected = {t.topic: t for t in an.topic_analysis(full)}
    assert set(rows) == set(expected)
    arrays = rows["Arrays"]
    assert arrays["quiz_answered"] == "2" and arrays["coding_completed_verified"] == "1"
    assert arrays["status"] == an.STATUS_LABELS[expected["Arrays"].status]
    assert rows["Graphs"]["success_percent"] == "" and rows["Graphs"]["quiz_skipped"] == "1"


@pytest.mark.parametrize("evil", ["=HYPERLINK(\"http://x\")", "+1+1", "-2", "@SUM(A1)"])
def test_csv_formula_injection_is_neutralised(evil):
    sess = SessionData("x")
    take_quiz(sess, [(evil, "Easy", RIGHT)], title=evil)
    row = read(exporter.export_file(sess, "quiz")[0])[0]
    assert row["title"] == "'" + evil
    assert read(exporter.export_file(sess, "topics")[0])[0]["topic"] == "'" + evil
    exporter.discard_exports(sess)


def pdf_text(path):
    """Extracted text with ligatures expanded (the layout engine draws "fi" as one glyph)."""
    flags = fitz.TEXTFLAGS_TEXT & ~fitz.TEXT_PRESERVE_LIGATURES
    return " ".join("".join(p.get_text(flags=flags) for p in fitz.open(path)).split())


def test_hindi_and_marathi_survive_in_csv_and_are_drawn_in_pdf():
    sess = SessionData("x")
    sess.profile = sess.profile.model_copy(update={"name": "आशा पाटील"})
    take_quiz(sess, [("द्विआधारी खोज", "Easy", RIGHT)], title="मराठी चाचणी")
    assert read(exporter.export_file(sess, "quiz")[0])[0]["title"] == "मराठी चाचणी"
    path, message = exporter.export_file(sess, "pdf")
    doc = fitz.open(path)
    fonts = {f[3] for page in doc for f in page.get_fonts()}
    assert message == "PDF report ready." and any("Devanagari" in f for f in fonts)
    text = pdf_text(path)
    # copied text can differ for some shaped letters (a PDF character-mapping limit); correct drawing is what is guaranteed
    assert "चाचणी" in text and "आशा" in text and "?" not in text and "\ufffd" not in text
    # the glyphs really are on the page: the line holding the name is not blank
    page = doc[0]
    box = page.search_for("Student:")[0]
    ink = page.get_pixmap(clip=fitz.Rect(box.x1, box.y0, box.x1 + 80, box.y1), dpi=100)
    assert min(ink.samples) < 120
    exporter.discard_exports(sess)


def test_long_reports_flow_onto_more_pages():
    sess = SessionData("x")
    for i in range(60):
        take_quiz(sess, [(f"Topic {i}", "Easy", RIGHT)], title=f"Quiz number {i}", at=1000 + i * 100)
    path, _ = exporter.export_file(sess, "pdf")
    assert len(fitz.open(path)) >= 3 and "Quiz number 59" in pdf_text(path)
    exporter.discard_exports(sess)


def test_pdf_report_contains_real_figures(full):
    full.profile.name = "Asha <b>"
    path, _ = exporter.export_file(full, "pdf")
    text = pdf_text(path)
    for needle in ("Performance Report", "Asha <b>", "Original quizzes attempted", "2 (1 academic, 1 coding)", "Completed, verified by execution",
                   "AI-assessed only", "Quiz history", "Topic-wise performance", "Arrays", "Recommended next steps"):
        assert needle in text, needle
    assert "SECRET-REFERENCE" not in text


@pytest.mark.parametrize("kind", ["quiz", "coding", "topics", "pdf"])
def test_nothing_to_export_is_explained_and_writes_no_file(kind):
    sess = SessionData("x")
    with pytest.raises(exporter.NothingToExport):
        exporter.export_file(sess, kind)
    assert "export_dir" not in sess.indexes


def test_exports_are_private_per_session_and_removed_on_discard(full):
    other = SessionData("y")
    take_quiz(other, [("Zebra", "Easy", RIGHT)], title="other student")
    a, b = Path(exporter.export_file(full, "quiz")[0]), Path(exporter.export_file(other, "quiz")[0])
    assert a.parent != b.parent and "other student" not in a.read_text(encoding="utf-8-sig")
    exporter.discard_exports(full)
    assert not a.parent.exists() and b.exists()
    exporter.discard_exports(other)


def test_old_export_folders_are_purged(full):
    path = Path(exporter.export_file(full, "quiz")[0])
    exporter.purge_old_exports(max_age_s=-1)
    assert not path.exists()
    assert Path(exporter.export_file(full, "quiz")[0]).exists()   # a purged folder is simply recreated


# ====================================================================== analytics page
def view(sess):
    return dict(zip(VIEW_KEYS, AnalyticsController().view(sess)))


def test_page_empty_state_shows_no_charts():
    out = view(SessionData("x"))
    assert out["empty"]["visible"] and "No results to analyse yet" in out["empty"]["value"] and out["content"]["visible"] is False
    assert all(out[f"{k}_plot"]["visible"] is False and out[f"{k}_plot"]["value"] is None for k in CHARTS)


def test_page_with_one_quiz_explains_missing_trends_instead_of_drawing_them():
    sess = SessionData("x")
    take_quiz(sess, [("Arrays", "Easy", RIGHT)])
    out = view(sess)
    assert out["content"]["visible"] and not out["empty"]["visible"]
    for k in ("score", "accuracy", "retry", "code_outcomes", "code_topic", "code_difficulty"):
        assert out[f"{k}_plot"]["visible"] is False and "Not enough data" in out[f"{k}_note"], k
    for k in ("outcomes", "subject", "topic", "difficulty"):
        assert out[f"{k}_plot"]["visible"] and out[f"{k}_note"] == "", k
    assert "at least two original quizzes" in out["trend"]


def test_page_with_data_fills_every_section(full):
    out = view(full)
    for k in CHARTS:
        if k != "retry":
            assert out[f"{k}_plot"]["visible"], k
    for needle in ("Original quizzes", "Questions answered", "Overall accuracy", "Average quiz score", "Coding challenges attempted",
                   "Coding challenges completed", "Verified by execution", "AI-assessed only"):
        assert needle in out["tiles"], needle
    for needle in ("Strong topics", "Weak topics", "Needs revision", "Improved", "Frequently incorrect concepts"):
        assert needle in out["topic_cards"], needle
    for needle in ("Practice sessions", "Improvement across attempts", "Recommended next topics", "difficulty progression", "Recent activity"):
        assert needle in out["progress"], needle
    assert len(out["attempts"]) == 2 and {r[0] for r in out["topic_table"]} >= {"Arrays", "Strings"}


def test_page_escapes_html_from_results():
    sess = SessionData("x")
    take_quiz(sess, [("<img src=x onerror=1>", "Easy", WRONG)] * 2, title="<script>bad</script>")
    out = view(sess)
    html = out["topic_cards"] + out["progress"] + out["tiles"]
    assert "<img" not in html and "<script>" not in html


def test_controller_export_and_session_isolation():
    ctl = AnalyticsController()
    a, b = session_store.create(), session_store.create()
    take_quiz(session_store.get(a), [("Arrays", "Easy", RIGHT)])
    update, message = ctl.export(a, "quiz")
    assert update["visible"] and update["value"].endswith("quiz_history.csv") and "ready" in message
    update, message = ctl.export(b, "quiz")
    assert update["visible"] is False and "No quiz history yet" in message
    assert "No results to analyse yet" in ctl.open_page(b)[0]["value"]
    exporter.discard_exports(session_store.get(a))

"""CSV and PDF exports built from the session's actual results.

Files go to a private per-session temporary folder, removed on session reset and purged after the session lifetime.
"""
from __future__ import annotations

import csv
import io
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from backend import analytics as an
from backend.session_manager import SessionData
from config import settings

EXPORT_ROOT = Path(tempfile.gettempdir()) / "quizgen_exports"

QUIZ_HEADERS = ["attempt_type", "attempt_number", "retry_round", "submitted_at", "title", "subject", "domain", "mode",
                "difficulty_setting", "provider", "quiz_id", "original_quiz_id", "total_questions", "answered", "correct", "partial",
                "incorrect", "unanswered", "marks_obtained", "total_marks", "score_percent", "accuracy_percent",
                "time_taken_seconds", "ai_graded_answers", "auto_submitted"]
CODING_HEADERS = ["record_type", "submitted_at", "title", "language", "topic", "difficulty", "kind", "attempt_type",
                  "attempt_number", "result_basis", "verdict", "tests_passed", "tests_total", "completed_verified_by_execution",
                  "completed_ai_assessed_only", "question_status", "marks_awarded", "marks_total", "mistake_tags"]
TOPIC_HEADERS = ["topic", "status", "success_percent", "quiz_answered", "quiz_correct", "quiz_partial", "quiz_incorrect",
                 "quiz_skipped", "quiz_accuracy_percent", "coding_problems_attempted", "coding_completed_verified",
                 "coding_completed_ai_assessed", "unresolved_questions", "fixed_on_retry", "change_in_accuracy_points"]


def _when(ts: float | None) -> str:
    # start from an aware UTC time: converting a naive local time fails on Windows for some timestamps
    return datetime.fromtimestamp(ts, timezone.utc).astimezone().isoformat(timespec="seconds") if ts else ""


def _safe(value):
    """Blank for None; neutralise text a spreadsheet would run as a formula (topics and titles can come from a model)."""
    if value is None:
        return ""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _csv(headers: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=headers, lineterminator="\r\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({h: _safe(row.get(h)) for h in headers})
    return buf.getvalue()


# ---------------------------------------------------------------- row builders
def quiz_rows(sess: SessionData) -> list[dict]:
    return [{"attempt_type": r.kind, "attempt_number": r.number, "retry_round": r.round, "submitted_at": _when(r.submitted_at),
             "title": r.title, "subject": r.subject, "domain": r.domain, "mode": r.mode, "difficulty_setting": r.difficulty,
             "provider": r.provider, "quiz_id": r.quiz_id, "original_quiz_id": r.root_quiz_id,
             "total_questions": r.total_questions, "answered": r.tally.answered, "correct": r.tally.correct,
             "partial": r.tally.partial, "incorrect": r.tally.incorrect, "unanswered": r.tally.unanswered,
             "marks_obtained": r.tally.marks, "total_marks": r.tally.marks_total, "score_percent": r.tally.score_pct,
             "accuracy_percent": r.tally.accuracy, "time_taken_seconds": round(r.time_taken_s, 1),
             "ai_graded_answers": r.ai_graded, "auto_submitted": r.auto_submitted} for r in an.attempt_rows(sess)]


def coding_rows(sess: SessionData) -> list[dict]:
    rows = []
    for rec in sess.coding_progress:
        executed = bool(rec.get("executed"))
        rows.append({"record_type": "code_submission", "submitted_at": _when(rec.get("ts")), "title": rec.get("title"),
                     "language": rec.get("language"), "topic": rec.get("topic"), "difficulty": rec.get("difficulty"),
                     "kind": rec.get("kind"), "attempt_number": rec.get("attempt_no"),
                     "result_basis": "executed in sandbox" if executed else "AI-assessed / static analysis (NOT executed)",
                     "verdict": rec.get("verdict"), "tests_passed": rec.get("passed") if executed else None,
                     "tests_total": rec.get("total"), "completed_verified_by_execution": bool(rec.get("completed")),
                     "completed_ai_assessed_only": bool(rec.get("completed_ai")) and not rec.get("completed"),
                     "mistake_tags": "; ".join(rec.get("mistakes") or [])})
    for a in an.submitted_attempts(sess):
        if a.quiz.config.domain != "coding":
            continue
        by_id = {q.id: q for q in a.quiz.questions}
        for it in a.result.items:
            q = by_id[it.question_id]
            rows.append({"record_type": "coding_quiz_question", "submitted_at": _when(a.result.submitted_at), "title": a.quiz.title,
                         "language": q.language or a.quiz.config.language, "topic": q.topic, "difficulty": q.difficulty,
                         "kind": q.subtype or q.type, "attempt_type": "original" if a.quiz.round == 0 else "retry",
                         "result_basis": "scored against the answer key",
                         "question_status": it.status, "marks_awarded": it.marks_awarded, "marks_total": it.marks_total})
    return rows


def topic_rows(sess: SessionData) -> list[dict]:
    return [{"topic": t.topic, "status": an.STATUS_LABELS[t.status], "success_percent": t.success_pct,
             "quiz_answered": t.quiz.answered, "quiz_correct": t.quiz.correct, "quiz_partial": t.quiz.partial,
             "quiz_incorrect": t.quiz.incorrect, "quiz_skipped": t.quiz.unanswered, "quiz_accuracy_percent": t.quiz.accuracy,
             "coding_problems_attempted": t.coding_attempted, "coding_completed_verified": t.coding_verified,
             "coding_completed_ai_assessed": t.coding_ai, "unresolved_questions": t.unresolved,
             "fixed_on_retry": t.fixed_on_retry, "change_in_accuracy_points": t.change} for t in an.topic_analysis(sess)]


EXPORTS = {  # key -> (file name, headers, row builder)
    "quiz": ("quiz_history.csv", QUIZ_HEADERS, quiz_rows),
    "coding": ("coding_performance.csv", CODING_HEADERS, coding_rows),
    "topics": ("topic_performance.csv", TOPIC_HEADERS, topic_rows),
}


# ---------------------------------------------------------------- PDF
def _pdf_report(sess: SessionData) -> tuple[bytes, bool]:
    """Returns (pdf bytes, True if some characters could not be drawn with the built-in PDF font)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    lossy = [False]

    def clean(value) -> str:
        text = "—" if value is None else str(value)
        encoded = text.encode("cp1252", "replace").decode("cp1252")
        if encoded != text:
            lossy[0] = True
        return xml_escape(encoded)

    styles = getSampleStyleSheet()
    body, small = styles["BodyText"], styles["BodyText"].clone("small", fontSize=8, leading=10)
    head = small.clone("head", fontName="Helvetica-Bold", textColor=colors.white)
    story: list = []

    def h(text):
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph(clean(text), styles["Heading2"]))

    def p(text, style=body):
        story.append(Paragraph(clean(text), style))

    def table(headers, rows, widths):
        data = [[Paragraph(clean(x), head) for x in headers]] + [[Paragraph(clean(x), small) for x in r] for r in rows]
        t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4f46e5")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fb")]),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e9f2")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(t)

    pct = lambda v: "—" if v is None else f"{v:.0f}%"  # noqa: E731
    o = an.overview(sess)
    prof = sess.profile
    story.append(Paragraph("QuizGen AI — Performance Report", styles["Title"]))
    p(f"Student: {prof.name} · Level: {prof.level} · Goal: {prof.goal}")
    p(f"Generated {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}. Covers this browser session only.", small)

    h("Overview")
    c = o.coding
    table(["Measure", "Value"], [
        ["Original quizzes attempted", f"{o.original_quizzes} ({o.academic_quizzes} academic, {o.coding_quizzes} coding)"],
        ["Retry rounds (not counted above)", o.retry_rounds],
        ["Questions answered", f"{o.totals.answered} of {o.totals.total}"],
        ["Overall accuracy (correct / answered)", pct(o.totals.accuracy)],
        ["Average quiz score", pct(o.average_score)],
        ["Correct / partial / incorrect / skipped",
         f"{o.totals.correct} / {o.totals.partial} / {o.totals.incorrect} / {o.totals.unanswered}"],
        ["Coding problems attempted", c.problems_attempted],
        ["Completed, verified by execution", c.completed_verified],
        ["Completed, AI-assessed only (not executed)", c.completed_ai],
        ["Practice sessions (quiz attempts + code submissions)", o.practice_sessions],
    ], [95, 80])
    if o.trend:
        p(f"Latest quiz scored {o.trend.latest:.0f}% against an earlier average of {o.trend.earlier_average:.0f}% "
          f"({o.trend.delta:+.0f} points). Different quizzes can differ in difficulty.")
    else:
        p("A performance trend needs at least two original quizzes.")

    rows = an.attempt_rows(sess)
    if rows:
        h("Quiz history")
        table(["Type", "Submitted", "Quiz", "Correct / answered", "Marks", "Score"],
              [[f"{r.kind} {r.number}", datetime.fromtimestamp(r.submitted_at).strftime("%d %b %H:%M"), r.title,
                f"{r.tally.correct} / {r.tally.answered}", f"{r.tally.marks:g} / {r.tally.marks_total}", pct(r.tally.score_pct)]
               for r in rows], [20, 24, 69, 24, 20, 17])
    families = an.retry_families(sess)
    if families:
        h("Improvement on retried quizzes")
        table(["Quiz", "Original", "With latest retry results", "Missed questions now correct"],
              [[f.title, pct(f.improvement.original_pct), pct(f.improvement.combined_pct),
                f"{f.improvement.fixed} of {f.improvement.originally_wrong}"] for f in families], [75, 25, 40, 35])
    diff = an.difficulty_performance(sess)
    if diff:
        h("Difficulty-wise performance")
        table(["Difficulty", "Correct / answered", "Accuracy"],
              [[k, f"{t.correct} / {t.answered}", pct(t.accuracy)] for k, t in diff.items()], [60, 60, 40])
    topics = an.topic_analysis(sess)
    if topics:
        h("Topic-wise performance")
        table(["Topic", "Status", "Success", "Quiz correct / answered", "Problems verified / AI / tried", "Unresolved"],
              [[t.topic, an.STATUS_LABELS[t.status], pct(t.success_pct), f"{t.quiz.correct} / {t.quiz.answered}",
                f"{t.coding_verified} / {t.coding_ai} / {t.coding_attempted}", t.unresolved] for t in topics],
              [52, 28, 18, 28, 30, 20])
    mistakes = an.frequent_mistakes(sess)
    if mistakes.topics or mistakes.coding:
        h("Frequently incorrect")
        for name, n in mistakes.topics:
            p(f"• {name}: missed {n} times")
        for tag, n in mistakes.coding:
            p(f"• Code review mistake (AI-assessed) — {tag.replace('_', ' ')}: {n} times")
    h("Recommended next steps")
    recs = an.next_topics(sess)
    for r in recs:
        p(f"• {r.topic} — {r.reason}")
    if not recs:
        p("• Attempt a quiz to receive topic recommendations.")
    p("Quiz difficulty: " + an.quiz_progression(sess).reason)
    if c.has_data:
        p("Coding difficulty: " + an.coding_progression(sess).reason)
    if lossy[0]:
        p("Note: some characters could not be drawn with the PDF font and appear as '?'. The CSV exports keep the full text.", small)

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                      title="QuizGen AI Performance Report").build(story)
    return out.getvalue(), lossy[0]


# ---------------------------------------------------------------- files
def purge_old_exports(max_age_s: float | None = None) -> None:
    max_age_s = settings.session_ttl_minutes * 60 if max_age_s is None else max_age_s
    if not EXPORT_ROOT.is_dir():
        return
    cutoff = time.time() - max_age_s
    for d in EXPORT_ROOT.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            continue


def discard_exports(sess: SessionData) -> None:
    folder = sess.indexes.pop("export_dir", "")
    if folder:
        shutil.rmtree(folder, ignore_errors=True)


def _folder(sess: SessionData) -> Path:
    folder = sess.indexes.get("export_dir")
    if not folder or not Path(folder).is_dir():
        purge_old_exports()
        EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
        folder = sess.indexes["export_dir"] = tempfile.mkdtemp(dir=EXPORT_ROOT)  # unguessable, one per session
    return Path(folder)


class NothingToExport(Exception):
    """Raised with a student-safe explanation."""


def export_file(sess: SessionData, kind: str) -> tuple[str, str]:
    """Write one export for this session. kind: quiz | coding | topics | pdf. Returns (path, description)."""
    if kind == "pdf":
        if not an.overview(sess).has_data:
            raise NothingToExport("There are no results to report yet. Submit a quiz or a coding solution first.")
        data, lossy = _pdf_report(sess)
        path = _folder(sess) / "quizgen_performance_report.pdf"
        path.write_bytes(data)
        return str(path), "PDF report ready." + (" Some non-Latin characters appear as '?' (CSV keeps them)." if lossy else "")
    name, headers, builder = EXPORTS[kind]
    rows = builder(sess)
    if not rows:
        raise NothingToExport({"quiz": "No quiz history yet: submit a quiz first.",
                               "coding": "No coding results yet: submit a solution or finish a coding quiz first.",
                               "topics": "No topic results yet: submit a quiz or a coding solution first."}[kind])
    path = _folder(sess) / name
    path.write_bytes(_csv(headers, rows).encode("utf-8-sig"))  # BOM so spreadsheet apps read non-English text correctly
    return str(path), f"{name} ready ({len(rows)} row{'s' if len(rows) != 1 else ''})."

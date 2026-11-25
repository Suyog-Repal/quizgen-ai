"""Dashboard HTML rendering. Shows only real session data; empty states otherwise."""
from __future__ import annotations

from html import escape

from backend.coding_analytics import coding_summary
from backend.session_manager import SessionData
from models.quiz_models import fmt_marks


def _stat(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="qg-card qg-stat"><div class="qg-stat-label">{escape(label)}</div>'
            f'<div class="qg-stat-value">{escape(value)}</div><div class="qg-stat-sub">{escape(sub)}</div></div>')


def empty_state(icon: str, title: str, text: str) -> str:
    return (f'<div class="qg-empty"><div class="qg-empty-icon">{icon}</div>'
            f'<b>{escape(title)}</b>{escape(text)}</div>')


def render_welcome(sess: SessionData) -> str:
    p = sess.profile
    return (f'<div class="qg-card qg-hero"><h3>Welcome back, {escape(p.name)} 👋</h3>'
            '<p>QuizGen AI turns your study material into personalised quizzes, coding practice and '
            'performance insights. Upload a PDF or enter your syllabus to get started.</p></div>')


def render_stats(sess: SessionData) -> str:
    # Retry rounds are tracked separately: only original attempts feed the headline numbers so questions are never double counted.
    results = [r for r in sess.quiz_results if getattr(r, "kind", "original") == "original"]
    retries = len(sess.quiz_results) - len(results)
    n_quiz = len(results)
    answered = sum(getattr(r, "answered", 0) for r in results)
    correct = sum(getattr(r, "correct", 0) for r in results)
    total_marks = sum(getattr(r, "total_marks", 0) for r in results)
    got_marks = sum(getattr(r, "marks_obtained", 0) for r in results)
    acc = f"{correct / answered * 100:.0f}%" if answered else "—"
    perf = f"{got_marks / total_marks * 100:.0f}%" if total_marks else "—"
    cs = coding_summary(sess)
    return ('<div class="qg-stats">'
            + _stat("Quizzes attempted", str(n_quiz), f"+ {retries} retry round(s)" if retries else "")
            + _stat("Questions answered", str(answered))
            + _stat("Average accuracy", acc, "correct / answered")
            + _stat("Overall performance", perf, f"{fmt_marks(got_marks)} / {total_marks} marks" if total_marks else "marks obtained / total")
            + _stat("Coding challenges", str(cs.problems_completed), f"completed · {cs.completed_verified} verified by execution")
            + _stat("Documents loaded", str(len(sess.documents)), "this session")
            + '</div>')


def render_recent(sess: SessionData) -> str:
    if not sess.activity:
        return ('<div class="qg-card"><h3>Recent activity</h3>'
                + empty_state("🗒️", "Nothing here yet", "Generate or attempt a quiz and it will appear here.")
                + '</div>')
    rows = "".join(
        f'<div class="qg-row-item"><span>{escape(a.get("text", ""))}</span>'
        f'<span style="color:var(--qg-muted)">{escape(a.get("when", ""))}</span></div>'
        for a in reversed(sess.activity[-8:]))
    return f'<div class="qg-card"><h3>Recent activity</h3>{rows}</div>'


def render_dashboard(sess: SessionData) -> tuple[str, str, str]:
    return render_welcome(sess), render_stats(sess), render_recent(sess)

"""Dashboard HTML rendering. Shows only real session data; empty states otherwise."""
from __future__ import annotations

from html import escape

from backend.analytics import overview
from backend.session_manager import SessionData
from models.quiz_models import fmt_marks


def stat_card(label: str, value: str, sub: str = "") -> str:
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
    # Same calculations as the analytics page: only original attempts feed the headline numbers, retries are listed apart.
    o = overview(sess)
    t, cs = o.totals, o.coding
    acc = f"{t.accuracy:.0f}%" if t.accuracy is not None else "—"
    perf = f"{t.score_pct:.0f}%" if t.score_pct is not None else "—"
    return ('<div class="qg-stats">'
            + stat_card("Quizzes attempted", str(o.original_quizzes), f"+ {o.retry_rounds} retry round(s)" if o.retry_rounds else "")
            + stat_card("Questions answered", str(t.answered))
            + stat_card("Average accuracy", acc, "correct / answered")
            + stat_card("Overall performance", perf,
                        f"{fmt_marks(t.marks)} / {t.marks_total} marks" if t.marks_total else "marks obtained / total")
            + stat_card("Coding challenges", str(cs.problems_completed), f"completed · {cs.completed_verified} verified by execution")
            + stat_card("Documents loaded", str(len(sess.documents)), "this session")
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

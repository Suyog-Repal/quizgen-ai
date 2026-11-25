"""Plotly figures for the analytics page. Each builder returns None when there is not enough real data to draw honestly.

Colours: one hue for single-series magnitude charts, a validated indigo/orange pair for two series, and the reserved
good / warning / critical colours only where the colour really means an outcome (always with a text label).
Chart titles live in the surrounding card, so figures stay compact. Values are passed as plain lists.
"""
from __future__ import annotations

from datetime import datetime
from html import escape
from math import ceil

import plotly.graph_objects as go

from backend import analytics as an
from backend.coding_analytics import CodingSummary

ACCENT, SECOND = "#4f46e5", "#f47230"
GOOD, WARNING, CRITICAL, NEUTRAL = "#0aac23", "#fbb315", "#dc3c3d", "#c2c2c2"
INK, MUTED, GRID, AXIS = "#0f172a", "#64748b", "#e7e7e7", "#c2c2c2"
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
MAX_BARS = 12
# explicit tick text: the page's plotting library does not apply a "%" tick suffix to fixed tick values
PERCENT_TICKS = dict(tickmode="array", tickvals=[0, 25, 50, 75, 100], ticktext=["0%", "25%", "50%", "75%", "100%"])


def _short(label: str, limit: int = 30) -> str:
    return label if len(label) <= limit else label[: limit - 1].rstrip() + "…"


def _unique_labels(names: list[str]) -> list[str]:
    """Plotly merges identical category names, so truncated labels must stay distinct. Plotly also parses HTML: escape."""
    seen: dict[str, int] = {}
    out = []
    for n in names:
        s = _short(n)
        seen[s] = seen.get(s, 0) + 1
        out.append(escape(s, quote=False) + ("​" * (seen[s] - 1)))
    return out


def _style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="none", height=height, autosize=True, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family=FONT, size=12, color=MUTED), margin=dict(l=8, r=24, t=36 if legend else 12, b=36, pad=8),
        showlegend=legend, legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=AXIS, font=dict(family=FONT, color=INK)))
    return fig


def _line_axes(fig: go.Figure, n: int) -> None:
    fig.update_yaxes(range=[-4, 110], **PERCENT_TICKS, gridcolor=GRID, zeroline=False, automargin=True, fixedrange=True)
    fig.update_xaxes(title="Original quiz (in the order submitted)", tickmode="linear", dtick=max(1, n // 12),
                     range=[0.7, n + 0.3], showgrid=False, linecolor=AXIS, zeroline=False, fixedrange=True)


def score_over_time(rows: list[an.AttemptRow]) -> go.Figure | None:
    data = [r for r in rows if r.kind == "original" and r.tally.score_pct is not None]
    if len(data) < an.MIN_TREND_ATTEMPTS:
        return None
    custom = [[escape(_short(r.title, 60)), datetime.fromtimestamp(r.submitted_at).strftime("%d %b %H:%M"),
               f"{r.tally.marks:g}/{r.tally.marks_total}"] for r in data]
    y = [r.tally.score_pct for r in data]
    labels = [""] * (len(data) - 1) + [f"{y[-1]:.0f}%"]  # label only the latest point
    fig = go.Figure(go.Scatter(
        x=[r.number for r in data], y=y, mode="lines+markers+text", text=labels, textposition="top center", textfont=dict(color=INK),
        line=dict(color=ACCENT, width=2), marker=dict(size=9, color=ACCENT, line=dict(color="#ffffff", width=2)), customdata=custom,
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Score %{y:.0f}% (%{customdata[2]} marks)<extra></extra>",
        name="Score", cliponaxis=False))
    _line_axes(fig, data[-1].number)
    return _style(fig, 300)


def accuracy_trend(rows: list[an.AttemptRow]) -> go.Figure | None:
    data = [r for r in rows if r.kind == "original" and r.tally.accuracy is not None]
    if len(data) < an.MIN_TREND_ATTEMPTS:
        return None
    x = [r.number for r in data]
    fig = go.Figure()
    for name, y, colour, symbol in (("This quiz", [r.tally.accuracy for r in data], ACCENT, "circle"),
                                    ("Running overall", [r.cumulative_accuracy for r in data], SECOND, "diamond")):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(color=colour, width=2),
                                 marker=dict(size=9, color=colour, symbol=symbol, line=dict(color="#ffffff", width=2)),
                                 hovertemplate=name + ": %{y:.0f}%<extra></extra>", cliponaxis=False))
    _line_axes(fig, data[-1].number)
    fig.update_layout(hovermode="x unified")
    return _style(fig, 320, legend=True)


def _percent_bars(rows: list[tuple[str, float, str, str]], axis_title: str) -> go.Figure | None:
    """rows: (name, percent, short label, hover detail), drawn top to bottom in the given order."""
    if not rows:
        return None
    names = _unique_labels([r[0] for r in rows])
    custom = [[escape(r[0]), escape(r[3])] for r in rows]
    fig = go.Figure(go.Bar(
        y=names, x=[r[1] for r in rows], orientation="h", marker=dict(color=ACCENT, cornerradius=4), width=0.55,
        text=[r[2] for r in rows], textposition="outside", textfont=dict(color=INK), cliponaxis=False, customdata=custom,
        hovertemplate="<b>%{customdata[0]}</b><br>%{x:.0f}%<br>%{customdata[1]}<extra></extra>"))
    fig.update_xaxes(range=[0, 128], **PERCENT_TICKS, gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, title=axis_title,
                     fixedrange=True)
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False, tickfont=dict(color=INK), fixedrange=True,
                     type="category")
    return _style(fig, max(170, 38 * len(rows) + 80))


def accuracy_bars(table: dict[str, an.Tally], keep_order: bool = False) -> go.Figure | None:
    """Accuracy per group (subject / topic / difficulty). Groups with nothing answered are not drawn as 0%."""
    items = [(k, t) for k, t in table.items() if t.answered]
    if not keep_order:  # most-practised groups first when there are too many to show, then strongest on top
        items = sorted(items, key=lambda kv: -kv[1].answered)[:MAX_BARS]
        items.sort(key=lambda kv: (-kv[1].accuracy, kv[0].lower()))
    return _percent_bars([(k, t.accuracy, f"{t.accuracy:.0f}% ({t.correct}/{t.answered})",
                           f"{t.correct} correct, {t.partial} partial, {t.incorrect} incorrect, {t.unanswered} skipped")
                          for k, t in items], "Accuracy (correct / answered)")


def outcomes(t: an.Tally) -> go.Figure | None:
    if not t.total:
        return None
    names = ["✔ Correct", "◐ Partial", "✘ Incorrect", "○ Skipped"]
    values = [t.correct, t.partial, t.incorrect, t.unanswered]
    return _count_bars(names, values, [GOOD, WARNING, CRITICAL, NEUTRAL], t.total, "Questions (original attempts)")


def _count_bars(names, values, colours, total, axis_title) -> go.Figure:
    fig = go.Figure(go.Bar(
        y=names, x=values, orientation="h", marker=dict(color=colours, cornerradius=4), width=0.55,
        text=[f"{v} ({v / total * 100:.0f}%)" for v in values], textposition="outside", textfont=dict(color=INK), cliponaxis=False,
        hovertemplate="%{y}: %{x} of " + str(total) + "<extra></extra>"))
    top = max(max(values), 1)
    fig.update_xaxes(range=[0, top * 1.3], tick0=0, dtick=max(1, ceil(top / 5)), gridcolor=GRID, zeroline=True, zerolinecolor=AXIS,
                     title=dict(text=axis_title, standoff=14), automargin=True, fixedrange=True)  # counts: whole-number ticks only
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False, tickfont=dict(color=INK), fixedrange=True)
    _style(fig, 260)
    return fig.update_layout(margin=dict(b=56))


def coding_outcomes(s: CodingSummary) -> go.Figure | None:
    """Verified vs AI-assessed vs not completed, kept visibly separate."""
    if not s.problems_attempted:
        return None
    values = [s.completed_verified, s.completed_ai, s.problems_attempted - s.problems_completed]
    return _count_bars(["✔ Verified by execution", "◐ AI-assessed (not run)", "○ Not completed"], values, [GOOD, WARNING, NEUTRAL],
                       s.problems_attempted, "Distinct coding problems")


def coding_bars(table: dict, order: list[str] | None = None) -> go.Figure | None:
    """Success per coding topic or difficulty (problems completed + quiz answers correct, over everything tried)."""
    items = [(k, st) for k, st in table.items() if st.success_pct is not None]
    if order:
        items.sort(key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order))
    else:
        items = sorted(items, key=lambda kv: -(kv[1].attempted + kv[1].quiz_answered))[:MAX_BARS]
        items.sort(key=lambda kv: (-kv[1].success_pct, kv[0].lower()))
    rows = []
    for k, st in items:
        n = st.attempted + st.quiz_answered
        rows.append((k or "General", st.success_pct, f"{st.success_pct:.0f}% ({st.completed + st.quiz_correct}/{n})",
                     f"Problems: {st.verified} verified, {st.completed - st.verified} AI-assessed, of {st.attempted} · "
                     f"Quiz: {st.quiz_correct}/{st.quiz_answered} correct"))
    return _percent_bars(rows, "Success (completed or correct / tried)")


def retry_improvement(families: list[an.RetryFamily]) -> go.Figure | None:
    if not families:
        return None
    data = families[-MAX_BARS:]
    names = _unique_labels([f.title for f in data])
    fig = go.Figure()
    for label, values, colour in (("Original attempt", [f.improvement.original_pct for f in data], ACCENT),
                                  ("With latest retry results", [f.improvement.combined_pct for f in data], SECOND)):
        fig.add_trace(go.Bar(y=names, x=values, name=label, orientation="h", marker=dict(color=colour, cornerradius=4),
                             text=[f"{v:.0f}%" for v in values], textposition="outside", textfont=dict(color=INK), cliponaxis=False,
                             hovertemplate="%{y}<br>" + label + ": %{x:.0f}%<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(range=[0, 118], **PERCENT_TICKS, gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, title="Marks score",
                     fixedrange=True)
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False, tickfont=dict(color=INK), fixedrange=True,
                     type="category")
    return _style(fig, max(220, 62 * len(data) + 100), legend=True)

"""Performance Analytics page: overview, charts, topic analysis, learning progress and exports."""
from __future__ import annotations

from datetime import datetime
from html import escape
from types import SimpleNamespace

import gradio as gr

from backend import analytics as an
from backend import exporter
from backend.session_manager import SessionData, store as session_store
from frontend import charts
from frontend.dashboard import empty_state, stat_card

LEVELS = ["Easy", "Medium", "Hard"]

# key -> (title, what it shows, message when there is not enough data)
CHARTS = {
    "score": ("Quiz performance over time", "Marks score of each original quiz.",
              "A trend needs at least two submitted quizzes."),
    "outcomes": ("Correct vs incorrect answers", "Every question in your original quizzes.", "Submit a quiz to see this."),
    "accuracy": ("Accuracy trend", "Correct / answered, per quiz and as a running total.",
                 "A trend needs at least two quizzes with answered questions."),
    "retry": ("Improvement on retried quizzes", "Original score against the score using each question's latest result.",
              "Use “Retry incorrect questions” on a quiz to see your improvement here."),
    "subject": ("Subject-wise performance", "Accuracy on answered questions.", "No answered quiz questions yet."),
    "topic": ("Topic-wise performance", "Up to 12 most-practised topics; the full list is on the Topics tab.",
              "No answered quiz questions yet."),
    "difficulty": ("Difficulty-wise performance", "Accuracy on answered questions.", "No answered quiz questions yet."),
    "code_outcomes": ("Verified vs AI-assessed coding results",
                      "Only “verified” means every test really ran and passed.", "Submit a coding solution to see this."),
    "code_topic": ("Coding performance by topic", "Coding problems plus coding-quiz questions.",
                   "No coding results yet."),
    "code_difficulty": ("Coding performance by difficulty", "Coding problems plus coding-quiz questions.",
                        "No coding results yet."),
}
VIEW_KEYS = (["empty", "content", "tiles", "trend"] + [f"{k}_{part}" for k in CHARTS for part in ("plot", "note")]
             + ["attempts", "topic_cards", "topic_table", "progress"])
TOPIC_HEADERS = ["Topic", "Status", "Success", "Quiz correct / answered", "Coding verified / AI / tried", "Unresolved",
                 "Fixed on retry", "Change"]
ATTEMPT_HEADERS = ["Attempt", "Submitted (server time)", "Quiz", "Subject", "Correct / answered", "Marks", "Score", "Accuracy"]


def _pct(v) -> str:
    return "—" if v is None else f"{v:.0f}%"


def _li(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def _card(title: str, body: str, sub: str = "") -> str:
    return f'<div class="qg-card"><h3>{title}</h3>' + (f"<p>{sub}</p>" if sub else "") + body + "</div>"


# ---------------------------------------------------------------- HTML renderers (pure)
def tiles_html(o: an.Overview) -> str:
    c, t = o.coding, o.totals
    return ('<div class="qg-stats qg-stats-4">'
            + stat_card("Original quizzes", str(o.original_quizzes),
                        f"{o.academic_quizzes} academic · {o.coding_quizzes} coding" + (f" · +{o.retry_rounds} retry" if o.retry_rounds else ""))
            + stat_card("Questions answered", str(t.answered), f"of {t.total} asked, originals only")
            + stat_card("Overall accuracy", _pct(t.accuracy), "correct / answered")
            + stat_card("Average quiz score", _pct(o.average_score), "mean of marks % per quiz")
            + stat_card("Coding challenges attempted", str(c.problems_attempted), f"{c.submissions} submission(s)")
            + stat_card("Coding challenges completed", str(c.problems_completed), "verified + AI-assessed")
            + stat_card("Verified by execution", str(c.completed_verified), "all tests ran and passed")
            + stat_card("AI-assessed only", str(c.completed_ai), "not executed, can be wrong")
            + "</div>")


def trend_html(o: an.Overview) -> str:
    if o.trend is None:
        return ('<div class="qg-banner">Performance improvement appears after at least two original quizzes. '
                f"You have {o.original_quizzes}.</div>")
    tr = o.trend
    word = {"up": ("▲ Improving", "qg-ok"), "down": ("▼ Lower than before", "qg-bad"), "steady": ("● Steady", "qg-mid")}[tr.direction]
    return (f'<div class="qg-card"><h3>Performance across attempts</h3><div class="qg-fb"><b class="{word[1]}">{word[0]}</b> — your '
            f"latest quiz scored <b>{tr.latest:.0f}%</b> against an earlier average of <b>{tr.earlier_average:.0f}%</b> "
            f"({tr.delta:+.0f} points over {tr.quizzes} quizzes; first quiz {tr.first:.0f}%).</div>"
            '<div class="qg-note">Different quizzes can differ in topic and difficulty, so read this as a guide.</div></div>')


def topic_cards_html(reports: list[an.TopicReport], mistakes: an.Mistakes) -> str:
    def names(items, detail):
        if not items:
            return '<div class="qg-muted">None yet.</div>'
        return _li([f"<b>{escape(r.topic)}</b> <span class='qg-muted'>{detail(r)}</span>" for r in items[:8]])

    basis = lambda r: f"{_pct(r.success_pct)} on {r.evidence} item(s)" if r.evidence else f"{r.unresolved} unresolved"  # noqa: E731
    strong = sorted((r for r in reports if r.status == "strong"), key=lambda r: (-r.success_pct, -r.evidence))
    weak = [r for r in reports if r.status == "weak"]
    revise = [r for r in reports if r.status == "revise"]
    better = sorted((r for r in reports if r.improved or r.fixed_on_retry), key=lambda r: (-(r.change or 0), -r.fixed_on_retry))

    def gain(r):
        bits = []
        if r.improved:
            bits.append(f"+{r.change:.0f} points on the latest quiz")
        if r.fixed_on_retry:
            bits.append(f"{r.fixed_on_retry} question(s) fixed on retry")
        return " · ".join(bits)

    grid = ('<div class="qg-two qg-pairs">'
            + _card('<span class="qg-ok">Strong topics</span>', names(strong, basis), "80% or better")
            + _card('<span class="qg-bad">Weak topics</span>', names(weak, basis), "Below 60%")
            + _card('<span class="qg-mid">Needs revision</span>', names(revise, basis), "60–79%, or mistakes not yet fixed")
            + _card("Improved", names(better, gain), "Compared with earlier quizzes, or fixed on retry") + "</div>")
    freq = []
    if mistakes.topics:
        freq.append("<b>Topics missed repeatedly</b>" + _li([f"{escape(n)} — missed {c} times" for n, c in mistakes.topics]))
    if mistakes.questions:
        freq.append("<b>Questions missed more than once</b>" + _li(
            [f"{escape(m.question[:220])} <span class='qg-muted'>({m.times}× · {escape(m.topic)}"
             + (f" · {escape(m.source)}" if m.source else "") + ")</span>" for m in mistakes.questions]))
    if mistakes.coding:
        freq.append("<b>Recurring coding mistakes</b> <span class='qg-muted'>(tagged by AI review)</span>"
                    + _li([f"{escape(t.replace('_', ' '))} — {n}×" for t, n in mistakes.coding]))
    body = "".join(f'<div class="qg-fb">{x}</div>' for x in freq) or '<div class="qg-muted">Nothing has been missed more than once.</div>'
    note = (f'<div class="qg-note">A topic is called strong or weak only after {an.MIN_TOPIC_ANSWERED} or more answered questions or '
            "coding problems.</div>")
    return grid + _card("Frequently incorrect concepts", body) + note


def _ladder(p: an.Progression, title: str) -> str:
    labels = {"not_tried": ("Not tried", "qg-t-skip"), "building": ("Too few to judge", "qg-t-skip"),
              "practising": ("Keep practising", "qg-pill-warn"), "struggling": ("Needs work", "qg-t-fail"),
              "ready": ("✔ Mastered", "qg-t-pass")}
    rows = "".join(
        f'<div class="qg-t-row"><span><b>{l.level}</b> <span class="qg-muted">'
        + (f"{l.correct}/{l.answered} · {_pct(l.accuracy)}" if l.answered else "no results") + "</span></span>"
        f'<span class="qg-t-chip {labels[l.state][1]}">{labels[l.state][0]}</span></div>' for l in p.levels)
    nxt = f'<div class="qg-fb"><b>Suggested level: {p.suggested}</b></div>' if p.suggested else ""
    return _card(title, rows + nxt + f'<div class="qg-note">{escape(p.reason)}</div>')


def progress_html(sess: SessionData, o: an.Overview) -> str:
    tiles = ('<div class="qg-stats">'
             + stat_card("Practice sessions", str(o.practice_sessions), "quiz attempts + code submissions")
             + stat_card("Original quizzes", str(o.original_quizzes), f"{o.totals.answered} questions answered")
             + stat_card("Retry rounds", str(o.retry_rounds), f"{o.retry_answered} questions re-answered")
             + stat_card("Code submissions", str(o.coding.submissions), f"{o.coding.problems_attempted} distinct problem(s)")
             + "</div>")
    families = an.retry_families(sess)
    imp = ""
    if o.trend:
        imp += (f'<div class="qg-fb">Latest quiz <b>{o.trend.latest:.0f}%</b> vs earlier average {o.trend.earlier_average:.0f}% '
                f"({o.trend.delta:+.0f} points).</div>")
    imp += "".join(
        f'<div class="qg-row-item"><span>{escape(f.title)} (retried)</span><span>{f.improvement.original_pct:.0f}% → '
        f'<b>{f.improvement.combined_pct:.0f}%</b> · {f.improvement.fixed}/{f.improvement.originally_wrong} missed now correct</span></div>'
        for f in families)
    if not imp:
        imp = '<div class="qg-muted">Not enough attempts yet: take a second quiz or retry your incorrect questions.</div>'
    recs = an.next_topics(sess)
    rec_html = (_li([f"<b>{escape(r.topic)}</b> <span class='qg-muted'>— {escape(r.reason)}</span>" for r in recs]) if recs
                else '<div class="qg-muted">Recommendations appear once you have results or indexed material.</div>')
    if sess.activity:
        acts = "".join(f'<div class="qg-row-item"><span>{escape(a.get("text", ""))}</span><span class="qg-muted">{escape(a.get("when", ""))}</span></div>'
                       for a in reversed(sess.activity[-10:]))
    else:
        acts = '<div class="qg-muted">No activity yet.</div>'
    ladders = _ladder(an.quiz_progression(sess), "Quiz difficulty progression")
    if o.coding.has_data:
        ladders += _ladder(an.coding_progression(sess), "Coding difficulty progression")
    return (tiles + f'<div class="qg-two">{_card("Improvement across attempts", imp)}'
            f'{_card("Recommended next topics", rec_html)}</div><div class="qg-two">{ladders}</div>'
            + _card("Recent activity", acts))


# ---------------------------------------------------------------- controller
class AnalyticsController:
    def view(self, sess: SessionData) -> tuple:
        o = an.overview(sess)
        if not o.has_data:
            empty = ('<div class="qg-card">' + empty_state(
                "📊", "No results to analyse yet",
                "Submit a quiz or a coding solution. Charts are drawn only from your real results.") + "</div>")
            d = {"empty": gr.update(visible=True, value=empty), "content": gr.update(visible=False), "tiles": "", "trend": "",
                 "attempts": [], "topic_cards": "", "topic_table": [], "progress": ""}
            for k in CHARTS:
                d[f"{k}_plot"], d[f"{k}_note"] = gr.update(value=None, visible=False), ""
            return tuple(d[k] for k in VIEW_KEYS)
        rows = an.attempt_rows(sess)
        figures = {
            "score": charts.score_over_time(rows), "outcomes": charts.outcomes(o.totals),
            "accuracy": charts.accuracy_trend(rows), "retry": charts.retry_improvement(an.retry_families(sess)),
            "subject": charts.accuracy_bars(an.subject_performance(sess)),
            "topic": charts.accuracy_bars(an.topic_performance(sess)),
            "difficulty": charts.accuracy_bars(an.difficulty_performance(sess), keep_order=True),
            "code_outcomes": charts.coding_outcomes(o.coding), "code_topic": charts.coding_bars(o.coding.by_topic),
            "code_difficulty": charts.coding_bars(o.coding.by_difficulty, LEVELS),
        }
        reports = an.topic_analysis(sess)
        d = {"empty": gr.update(visible=False), "content": gr.update(visible=True), "tiles": tiles_html(o), "trend": trend_html(o),
             "topic_cards": topic_cards_html(reports, an.frequent_mistakes(sess)), "progress": progress_html(sess, o)}
        for k, fig in figures.items():
            d[f"{k}_plot"] = gr.update(value=fig, visible=fig is not None)
            d[f"{k}_note"] = "" if fig is not None else f'<div class="qg-empty"><b>Not enough data</b>{escape(CHARTS[k][2])}</div>'
        d["attempts"] = [[f"{'Original' if r.kind == 'original' else 'Retry'} {r.number}",
                          datetime.fromtimestamp(r.submitted_at).strftime("%d %b %H:%M:%S"), r.title, r.subject,
                          f"{r.tally.correct} / {r.tally.answered}", f"{r.tally.marks:g} / {r.tally.marks_total}",
                          _pct(r.tally.score_pct), _pct(r.tally.accuracy)] for r in rows]
        d["topic_table"] = [[t.topic, an.STATUS_LABELS[t.status], _pct(t.success_pct), f"{t.quiz.correct} / {t.quiz.answered}",
                             f"{t.coding_verified} / {t.coding_ai} / {t.coding_attempted}", t.unresolved, t.fixed_on_retry,
                             "—" if t.change is None else f"{t.change:+.0f} pts"] for t in reports]
        return tuple(d[k] for k in VIEW_KEYS)

    def open_page(self, sid):
        sess = session_store.get(sid)
        # export links from an earlier visit may be stale, so they are cleared whenever the page is (re)opened
        return (*self.view(sess), gr.update(value=None, visible=False), "")

    def export(self, sid, kind: str):
        sess = session_store.get(sid)
        try:
            path, message = exporter.export_file(sess, kind)
        except exporter.NothingToExport as exc:
            return gr.update(value=None, visible=False), f'<div class="qg-banner">{escape(str(exc))}</div>'
        except OSError:
            return gr.update(value=None, visible=False), '<div class="qg-banner">The export file could not be written. Please try again.</div>'
        return gr.update(value=path, visible=True), f'<div class="qg-banner ok">{escape(message)}</div>'


# ---------------------------------------------------------------- builders
def build_analytics_page(sid: gr.State, ctl: AnalyticsController) -> SimpleNamespace:
    a = SimpleNamespace()
    parts: dict = {}

    def chart(key):
        title, sub, _ = CHARTS[key]
        with gr.Column(elem_classes=["qg-chart-card"], min_width=340):
            gr.HTML(f'<div class="qg-chart-head"><h3>{escape(title)}</h3><p>{escape(sub)}</p></div>')
            parts[f"{key}_plot"] = gr.Plot(visible=False, show_label=False, elem_classes=["qg-plot"])
            parts[f"{key}_note"] = gr.HTML()

    with gr.Row():
        gr.HTML('<div class="qg-card"><h3>Performance analytics</h3><p>Built only from your quizzes and coding submissions in this '
                "session. Headline figures use original attempts; retries are tracked separately.</p></div>")
        a.refresh = gr.Button("↻ Refresh", scale=0, min_width=120)
    parts["empty"] = gr.HTML()
    with gr.Column(visible=False) as parts["content"]:
        with gr.Tabs():
            with gr.Tab("Overview"):
                parts["tiles"] = gr.HTML()
                parts["trend"] = gr.HTML()
                with gr.Row(equal_height=False):
                    chart("score")
                    chart("outcomes")
            with gr.Tab("Quiz performance"):
                with gr.Row(equal_height=False):
                    chart("accuracy")
                    chart("retry")
                with gr.Row(equal_height=False):
                    chart("subject")
                    chart("difficulty")
                chart("topic")
                with gr.Accordion("Table view: every quiz attempt", open=False):
                    parts["attempts"] = gr.Dataframe(headers=ATTEMPT_HEADERS, value=[], interactive=False, wrap=True, show_label=False)
            with gr.Tab("Coding"):
                chart("code_outcomes")
                with gr.Row(equal_height=False):
                    chart("code_topic")
                    chart("code_difficulty")
            with gr.Tab("Topics"):
                parts["topic_cards"] = gr.HTML()
                parts["topic_table"] = gr.Dataframe(headers=TOPIC_HEADERS, value=[], interactive=False, wrap=True,
                                                    column_widths=["18%", "15%", "10%", "13%", "15%", "11%", "9%", "9%"],
                                                    label="All topics (weakest first)")
            with gr.Tab("Learning progress"):
                parts["progress"] = gr.HTML()
    gr.HTML('<div class="qg-card"><h3>Export</h3><p>Download your actual session data. Files are generated on request and are '
            "not kept after the session ends.</p></div>")
    with gr.Row():
        a.x_quiz = gr.Button("⬇ Quiz history (CSV)")
        a.x_coding = gr.Button("⬇ Coding performance (CSV)")
        a.x_topics = gr.Button("⬇ Topic performance (CSV)")
        a.x_pdf = gr.Button("⬇ Performance report (PDF)", variant="primary")
    a.x_msg = gr.HTML()
    a.x_file = gr.File(label="Your download", visible=False, interactive=False)
    a.outputs = [parts[k] for k in VIEW_KEYS]
    return a


def wire_analytics(sid: gr.State, ctl: AnalyticsController, a: SimpleNamespace) -> SimpleNamespace:
    refresh_out = [*a.outputs, a.x_file, a.x_msg]
    a.refresh.click(ctl.open_page, sid, refresh_out, api_name="analytics_refresh", show_progress="minimal")
    for button, kind in ((a.x_quiz, "quiz"), (a.x_coding, "coding"), (a.x_topics, "topics"), (a.x_pdf, "pdf")):
        button.click(lambda s, k=kind: ctl.export(s, k), sid, [a.x_file, a.x_msg], api_name=f"export_{kind}")
    return SimpleNamespace(refresh=(ctl.open_page, [sid], refresh_out))

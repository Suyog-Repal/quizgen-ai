"""HTML for the quiz experience. Pre-submission renderers never receive or print the answer key."""
from __future__ import annotations

from html import escape

from backend.feedback import Feedback
from backend.quiz_retry import Improvement
from models.quiz_models import QTYPE_LABELS, Question, Quiz, QuizAttempt, QuizResult, fmt_marks

LETTERS = "ABCD"
REVIEW_BADGE = {
    "passed": ("✔ AI consistency review passed", "ok"),
    "repaired": ("✔ AI consistency review: questions repaired", "ok"),
    "filtered": ("⚠ Some questions removed by AI review", "warn"),
    "skipped": ("⚠ AI consistency review unavailable", "warn"),
}


def fmt_time(seconds: float | int) -> str:
    s = int(max(0, seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def code_block(code: str, language: str = "") -> str:
    return f'<pre class="qg-code" data-lang="{escape(language)}"><code>{escape(code)}</code></pre>' if code else ""


# ---------------------------------------------------------------- during the attempt
def header_html(a: QuizAttempt) -> str:
    q = a.quiz
    total, answered = len(q.questions), len(a.answers)
    pct = round(answered / total * 100) if total else 0
    pills = f'<span class="qg-pill">{escape(q.config.mode)}</span> <span class="qg-pill">{escape(q.provider)} · {escape(q.model)}</span>'
    if q.round:
        pills = f'<span class="qg-pill qg-pill-warn">Retry {q.round}</span> ' + pills
    if a.marked:
        pills += f' <span class="qg-pill qg-pill-warn">🚩 {len(a.marked)} marked</span>'
    badge = REVIEW_BADGE.get(q.review_status)
    if badge:
        pills += f' <span class="qg-pill {"qg-pill-ok" if badge[1] == "ok" else "qg-pill-warn"}">{badge[0]}</span>'
    where = "" if a.view_mode == "all" else f"Question {a.index + 1} of {total} · "
    notes = ""
    if q.syllabus_only:
        notes += '<div class="qg-note">Questions are based on your syllabus topic list (not full source text).</div>'
    for w in q.warnings:
        notes += f'<div class="qg-note qg-note-warn">⚠ {escape(w)}</div>'
    if q.review_status in ("passed", "repaired"):
        notes += '<div class="qg-note">AI review lowers the chance of inconsistent questions but cannot guarantee they are correct.</div>'
    return (f'<div class="qg-card"><div class="qg-qhead"><h3>{escape(q.title)}</h3><div>{pills}</div></div>'
            f'<div class="qg-progress-label">{where}{answered} of {total} answered</div>'
            f'<div class="qg-progress"><div style="width:{pct}%"></div></div>{notes}</div>')


def timer_html(remaining: int | None) -> str:
    if remaining is None:
        return '<div class="qg-timer">No time limit</div>'
    cls = "qg-timer qg-timer-low" if remaining <= 60 else "qg-timer"
    return f'<div class="{cls}">⏱ {fmt_time(remaining)} left</div>'


def palette_html(a: QuizAttempt) -> str:
    chips = []
    for i, q in enumerate(a.quiz.questions):
        cls = ["qg-chip"]
        if q.id in a.answers:
            cls.append("qg-chip-done")
        if q.id in a.marked:
            cls.append("qg-chip-mark")
        if a.view_mode == "single" and i == a.index:
            cls.append("qg-chip-cur")
        chips.append(f'<span class="{" ".join(cls)}">{i + 1}</span>')
    legend = ('<div class="qg-legend"><span class="qg-chip qg-chip-done">✓</span> answered '
              '<span class="qg-chip qg-chip-mark">🚩</span> marked <span class="qg-chip">·</span> unanswered</div>')
    return f'<div class="qg-card"><div class="qg-chips">{"".join(chips)}</div>{legend}</div>'


def question_card_html(q: Question, index: int, total: int) -> str:
    """The question as the student sees it during the attempt. Options are shown by the input component."""
    badges = (f'<span class="qg-pill">{QTYPE_LABELS[q.type]}</span> <span class="qg-pill">{q.difficulty}</span> '
              f'<span class="qg-pill">{q.marks} mark{"s" if q.marks != 1 else ""}</span>')
    lang = f' <span class="qg-pill">{escape(q.language)}</span>' if q.language else ""
    return (f'<div class="qg-card qg-qcard"><div class="qg-qhead"><b>Question {index + 1} <span class="qg-muted">/ {total}</span></b>'
            f'<div>{badges}{lang}</div></div><div class="qg-qtext">{escape(q.question)}</div>{code_block(q.code, q.language)}</div>')


def confirm_html(unanswered: int, marked: int) -> str:
    bits = []
    if unanswered:
        bits.append(f"<b>{unanswered}</b> question{'s are' if unanswered != 1 else ' is'} unanswered")
    if marked:
        bits.append(f"<b>{marked}</b> marked for review")
    lead = (" and ".join(bits) + ". ") if bits else "All questions are answered. "
    return f'<div class="qg-banner">{lead}Submit now? You cannot change your answers afterwards.</div>'


# ---------------------------------------------------------------- results (post-submission only)
def _bars(rows: list[tuple[str, int, int, str]]) -> str:
    """rows: (label, correct, answered, extra). Bar colour follows the same 60/80 thresholds as the feedback."""
    out = []
    for label, correct, answered, extra in rows:
        if answered == 0:
            out.append(f'<div class="qg-bar-row"><span class="qg-bar-label">{escape(label)}</span><div class="qg-bar"><div style="width:0"></div></div>'
                       f'<span class="qg-bar-val qg-muted">not attempted{extra}</span></div>')
            continue
        pct = round(correct / answered * 100)
        cls = "qg-bar-good" if pct >= 80 else ("qg-bar-mid" if pct >= 60 else "qg-bar-bad")
        out.append(f'<div class="qg-bar-row"><span class="qg-bar-label">{escape(label)}</span>'
                   f'<div class="qg-bar"><div class="{cls}" style="width:{pct}%"></div></div>'
                   f'<span class="qg-bar-val">{pct}% <span class="qg-muted">({correct}/{answered}){extra}</span></span></div>')
    return "".join(out)


def results_summary_html(quiz: Quiz, a: QuizAttempt, r: QuizResult, fb: Feedback, imp: Improvement | None) -> str:
    badge = f' <span class="qg-pill qg-pill-warn">Retry {quiz.round}</span>' if quiz.round else ""
    head = f'<div class="qg-card"><div class="qg-qhead"><h3>Results — {escape(quiz.title)}</h3><div>{badge}</div></div></div>'
    donut = (f'<div class="qg-card qg-stat qg-donut-card"><div class="qg-donut" style="--p:{r.accuracy:.0f}"><span>{r.accuracy:.0f}%</span></div>'
             f'<div><div class="qg-stat-label">Accuracy</div><div class="qg-stat-sub">{r.correct} of {r.total_questions} fully correct</div></div></div>')
    cards = (f'<div class="qg-stats">'
             f'<div class="qg-card qg-stat"><div class="qg-stat-label">Score</div><div class="qg-stat-value">{fmt_marks(r.marks_obtained)}/{r.total_marks}</div>'
             f'<div class="qg-stat-sub">marks</div></div>{donut}'
             f'<div class="qg-card qg-stat"><div class="qg-stat-label">Correct · Partial · Wrong · Skipped</div>'
             f'<div class="qg-stat-value"><span class="qg-ok">{r.correct}</span> · <span class="qg-mid">{r.partial}</span> · '
             f'<span class="qg-bad">{r.incorrect}</span> · {r.unanswered}</div></div>'
             f'<div class="qg-card qg-stat"><div class="qg-stat-label">Time taken</div><div class="qg-stat-value">{fmt_time(r.time_taken_s)}</div>'
             f'<div class="qg-stat-sub">{"auto-submitted when time ran out" if r.auto_submitted else "submitted"}</div></div></div>')
    ai_note = ""
    if r.ai_graded:
        ai_note = (f'<div class="qg-banner">🤖 {r.ai_graded} short answer{"s were" if r.ai_graded != 1 else " was"} scored with AI assistance. '
                   "Those marks are an approximate judgement, not an exact rule-based score; the rest of the quiz is scored exactly.</div>")
    topics = _bars([(t.topic, t.correct, t.answered, f" · {t.total - t.answered} skipped" if t.answered and t.total > t.answered else "")
                    for t in fb.topics])
    diffs = _bars([(d, c, n, "") for d, (c, n) in sorted(_answered_by_difficulty(quiz, r).items(), key=lambda kv: ["Easy", "Medium", "Hard"].index(kv[0]))])
    breakdown = (f'<div class="qg-two"><div class="qg-card"><h3>Topic-wise performance</h3><p>Share of answered questions you got right.</p>{topics}</div>'
                 f'<div class="qg-card"><h3>By difficulty</h3><p>Same measure, split by question difficulty.</p>{diffs or "<p>No answered questions.</p>"}</div></div>')
    return head + cards + ai_note + breakdown + _feedback_html(fb) + _improvement_html(imp)


def _answered_by_difficulty(quiz: Quiz, r: QuizResult) -> dict[str, tuple[int, int]]:
    by_id = {q.id: q for q in quiz.questions}
    out: dict[str, tuple[int, int]] = {}
    for it in r.items:
        if it.status != "unanswered":
            c, n = out.get(by_id[it.question_id].difficulty, (0, 0))
            out[by_id[it.question_id].difficulty] = (c + (it.status == "correct"), n + 1)
    return out


def _li(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>" if items else ""


def _feedback_html(fb: Feedback) -> str:
    rows = []
    if fb.strong:
        rows.append(f'<div class="qg-fb"><b class="qg-ok">Strong topics</b> {escape(", ".join(fb.strong))}</div>')
    if fb.weak:
        rows.append(f'<div class="qg-fb"><b class="qg-bad">Weak topics</b> {escape(", ".join(fb.weak))}</div>')
    if fb.not_attempted:
        rows.append(f'<div class="qg-fb"><b>Not attempted</b> {escape(", ".join(fb.not_attempted))} <span class="qg-muted">(not counted as weak)</span></div>')
    if fb.difficulty_reason:
        nxt = f" Next quiz: <b>{escape(fb.next_difficulty)}</b>." if fb.next_difficulty else ""
        rows.append(f'<div class="qg-fb"><b>Recommended difficulty</b> {escape(fb.difficulty_reason)}{nxt}</div>')
    if fb.revise:
        rows.append(f'<div class="qg-fb"><b>Revise</b>{_li(fb.revise)}</div>')
    if fb.suggestions:
        rows.append(f'<div class="qg-fb"><b>Suggested next steps</b>{_li(fb.suggestions)}</div>')
    return ('<div class="qg-card"><h3>Personalised feedback</h3><p>Based only on the questions you answered in this quiz.</p>'
            + "".join(rows) + "</div>")


def _improvement_html(imp: Improvement | None) -> str:
    if imp is None:
        return ""
    rounds = "".join(f'<div class="qg-row-item"><span>{escape(r.label)}</span><span>{r.correct}/{r.total} correct · '
                     f'{fmt_marks(r.marks)}/{r.total_marks} marks ({r.accuracy:.0f}%)</span></div>' for r in imp.rounds)
    delta = imp.combined_marks - imp.original_marks
    sign = "+" if delta >= 0 else ""
    return ('<div class="qg-card"><h3>Improvement across attempts</h3>'
            f'<p>Your original attempt is kept unchanged. Of the {imp.originally_wrong} question(s) you first missed, '
            f'<b class="qg-ok">{imp.fixed} now correct</b>, <b class="qg-bad">{imp.still_wrong} still wrong</b>'
            + (f", {imp.not_retried} not retried" if imp.not_retried else "") + ".</p>"
            f'<div class="qg-fb">Combined score if you count each question\'s latest result: <b>{fmt_marks(imp.combined_marks)}/{imp.total_marks}</b> '
            f'({imp.combined_pct:.0f}%) vs original <b>{fmt_marks(imp.original_marks)}/{imp.total_marks}</b> ({imp.original_pct:.0f}%) '
            f'— <b class="{"qg-ok" if delta >= 0 else "qg-bad"}">{sign}{fmt_marks(delta)} marks</b></div>{rounds}</div>')


# ---------------------------------------------------------------- per-question review
def _source_line(q: Question) -> str:
    s = q.source
    if not s:
        return '<div class="qg-src">Source: ' + ("generated for this coding topic (no uploaded material)" if q.language else
                                                  "general knowledge (no uploaded material used)") + "</div>"
    page = f" · p.{s.page}" if s.page else ""
    meta = " · ".join(x for x in (s.unit, s.topic) if x)
    return (f'<div class="qg-src">📄 {escape(s.file_name)}{page}' + (f" · {escape(meta)}" if meta else "")
            + f' <span class="qg-muted">({escape(s.chunk_id)})</span></div>')


def _method_badge(method: str, qtype: str) -> str:
    if qtype != "short_answer":
        return ""
    return {"ai": '<span class="qg-pill qg-pill-warn">🤖 AI-assisted · approximate</span>',
            "keyword": '<span class="qg-pill">Keyword match</span>'}.get(method, "")


def _answer_block(q: Question, it) -> str:
    user = it.user_answer
    if q.type == "mcq":
        rows = []
        for i, opt in enumerate(q.options):
            letter = LETTERS[i]
            cls = "qg-opt-right" if letter == q.correct_answer else ("qg-opt-wrong" if letter == user else "")
            tag = " ← correct answer" if letter == q.correct_answer else (" ← your answer" if letter == user else "")
            rows.append(f'<div class="qg-opt {cls}">{letter}. {escape(opt)}<i>{tag}</i></div>')
        return "".join(rows)
    if q.type == "true_false":
        return f'<div class="qg-ans">Your answer: <b>{escape(user) or "—"}</b> · Correct answer: <b>{escape(q.correct_answer)}</b></div>'
    if q.type == "output":
        return (f'<div class="qg-ans">Your output:</div>{code_block(user or "—")}<div class="qg-ans">Correct output:</div>{code_block(q.correct_answer)}')
    if q.type == "fill_blank":
        alts = f" (also accepted: {escape(', '.join(q.accepted_answers))})" if q.accepted_answers else ""
        return (f'<div class="qg-ans">Your answer: <b>{escape(user) or "—"}</b> · Correct answer: '
                f'<b>{escape(q.correct_answer)}</b>{alts}</div>')
    matched = f' Matched: {escape(", ".join(it.matched_points))}.' if it.matched_points else ""
    fb = f'<div class="qg-ans qg-ai-fb">🤖 {escape(it.feedback)}</div>' if it.feedback else ""
    return (f'<div class="qg-ans">Your answer: {escape(user) or "—"}</div><div class="qg-ans">Model answer: {escape(q.correct_answer)}</div>'
            f'<div class="qg-muted">Key points: {escape(", ".join(q.key_points))}.{matched}</div>{fb}')


FILTERS = [("All questions", "all"), ("Incorrect / partial", "wrong"), ("Skipped", "skipped"), ("Correct", "correct")]


def review_html(quiz: Quiz, r: QuizResult, flt: str = "all") -> str:
    by_id = {i.question_id: i for i in r.items}
    keep = {"all": lambda s: True, "wrong": lambda s: s in ("incorrect", "partial"), "skipped": lambda s: s == "unanswered",
            "correct": lambda s: s == "correct"}[flt]
    cards = []
    for n, q in enumerate(quiz.questions, 1):
        it = by_id[q.id]
        if not keep(it.status):
            continue
        icon = {"correct": "✅", "partial": "🟡", "incorrect": "❌", "unanswered": "⚪"}[it.status]
        cls = {"correct": "qg-rev-ok", "partial": "qg-rev-mid", "incorrect": "qg-rev-bad", "unanswered": "qg-rev-skip"}[it.status]
        cards.append(
            f'<div class="qg-card qg-rev {cls}"><div class="qg-qhead"><b>{icon} Question {n}</b><div>'
            f'<span class="qg-pill">{QTYPE_LABELS[q.type]}</span> <span class="qg-pill">{q.difficulty}</span> '
            f'{_method_badge(it.method, q.type)} <span class="qg-pill">{fmt_marks(it.marks_awarded)}/{it.marks_total} marks</span></div></div>'
            f'<div class="qg-qtext">{escape(q.question)}</div>{code_block(q.code, q.language)}{_answer_block(q, it)}'
            f'<div class="qg-expl"><b>Explanation.</b> {escape(q.explanation)}</div>{_source_line(q)}</div>')
    if not cards:
        return '<div class="qg-card"><div class="qg-empty"><b>Nothing to show</b>No questions match this filter.</div></div>'
    return "".join(cards)

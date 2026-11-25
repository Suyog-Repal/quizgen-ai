"""Coding Challenges page: quick coding quizzes (reuse the quiz engine) and a problem / code-completion workspace."""
from __future__ import annotations

from html import escape
from types import SimpleNamespace

import gradio as gr

from backend.coding_analytics import CodingSummary, coding_summary
from backend.coding_evaluator import CodingEvaluator
from backend.coding_generator import MAX_CODING_QUESTIONS, CodingGenerator
from backend.coding_session import (available_languages, current_workspace, record_submission, reset_code, start_workspace,
                                    switch_language)
from backend.llm_loop import QuizGenerationError
from backend.session_manager import SessionData, store as session_store
from backend import quiz_session as qs
from frontend.dashboard import empty_state
from frontend.quiz_render import code_block
from frontend.quiz_ui import NOOP, QuizController, banner
from models.coding_models import BLANK, EDITOR_LANG, LANGUAGES, TOPICS, CodingEvaluation, CodingWorkspace
from models.quiz_models import QuizConfig

KIND_CHOICES = [("Programming MCQ", "programming_mcq"), ("Output prediction", "output_prediction"), ("Debugging", "debugging"), ("Mixed", "mixed")]
PROBLEM_KINDS = [("Programming problem", "problem"), ("Code completion", "completion")]
DIFFICULTIES = ["Easy", "Medium", "Hard"]
WS_KEYS = ["ws_empty", "ws_panel", "problem", "lang", "editor", "output", "sol_group", "sol_code", "sol_note"]
WS_EMPTY = '<div class="qg-card">' + empty_state("💻", "No challenge open", "Generate a programming problem or a code-completion challenge above.") + "</div>"

STATUS_CHIP = {"passed": ("✅ Passed", "qg-t-pass"), "failed": ("❌ Failed", "qg-t-fail"), "timeout": ("⏱ Timed out", "qg-t-fail"),
               "error": ("⚠ Error", "qg-t-fail"), "not_run": ("⏸ Not run", "qg-t-skip")}
VERDICT_TEXT = {
    "passed": ("All tests passed", "ok"), "failed": ("Some tests failed", "bad"), "error": ("Could not run / compile", "bad"),
    "matches_reference": ("Matches a reference completion (text comparison)", "ok"), "likely_correct": ("AI review: likely correct", "mid"),
    "likely_incorrect": ("AI review: likely incorrect", "bad"), "uncertain": ("AI review: uncertain", "mid"),
}


def _lis(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>" if items else ""


# ====================================================================== rendering
def problem_html(ws: CodingWorkspace) -> str:
    p = ws.problem
    ver = {"executed": ('<span class="qg-pill qg-pill-ok">✔ Sample outputs verified by execution</span>'),
           "ai_traced": ('<span class="qg-pill qg-pill-warn">AI-traced samples · not executed</span>'),
           "unverified": ('<span class="qg-pill qg-pill-warn">⚠ Samples not independently verified</span>')}[p.verification]
    kind = "Code completion" if p.kind == "completion" else "Programming problem"
    parts = [f'<div class="qg-card qg-problem"><div class="qg-qhead"><h3>{escape(p.title)}</h3><div><span class="qg-pill">{kind}</span> '
             f'<span class="qg-pill">{p.difficulty}</span> <span class="qg-pill">{escape(p.topic)}</span> {ver}</div></div>',
             f'<div class="qg-qtext">{escape(p.statement)}</div>']
    if p.kind == "completion":
        parts.append(f'<div class="qg-note">Replace <code>{BLANK}</code> in the editor with the missing code, then submit.</div>')
    for label, text in (("Input format", p.input_format), ("Output format", p.output_format), ("Constraints", p.constraints)):
        if text:
            parts.append(f'<div class="qg-fb"><b>{label}</b><br>{escape(text)}</div>')
    parts.append(f'<div class="qg-two"><div><b>Sample input</b>{code_block(p.sample_input or "(empty)")}</div>'
                 f'<div><b>Sample output</b>{code_block(p.sample_output)}</div></div>')
    if p.explanation:
        parts.append(f'<div class="qg-fb"><b>Explanation of the sample</b><br>{escape(p.explanation)}</div>')
    hidden = sum(t.hidden for t in p.tests)
    parts.append(f'<div class="qg-note">{len(p.tests)} test cases ({hidden} hidden). Hidden cases and the reference solution stay on the server.</div>')
    for w in p.warnings:
        parts.append(f'<div class="qg-note qg-note-warn">⚠ {escape(w)}</div>')
    return "".join(parts) + "</div>"


def evaluation_html(ev: CodingEvaluation, ws: CodingWorkspace) -> str:
    text, tone = VERDICT_TEXT[ev.verdict]
    if ev.mode == "sandbox":
        mode = ('<div class="qg-banner ok">✔ <b>Executed</b> in an isolated sandbox (no network, memory/CPU/time limits). '
                "Pass/fail below comes from real runs.</div>")
        score = f'<div class="qg-verdict qg-v-{tone}"><b>{ev.passed}/{ev.total}</b> tests passed — {text}</div>'
    else:
        mode = ('<div class="qg-banner">⚠ <b>Not executed.</b> ' + escape(ev.notes[0] if ev.notes else "") + "</div>")
        score = f'<div class="qg-verdict qg-v-{tone}"><b>{text}</b><br><span class="qg-muted">AI-assisted judgement · no test case was run</span></div>'
    extra = "".join(f'<div class="qg-note">{escape(n)}</div>' for n in ev.notes[1:])
    rows = []
    for t in ev.tests:
        chip, cls = STATUS_CHIP[t.status]
        kind = "hidden" if t.hidden else "sample"
        detail = ""
        if t.status == "failed" and not t.hidden:
            detail = f'<div class="qg-t-detail">expected <code>{escape(t.expected)}</code> · got <code>{escape(t.actual)}</code></div>'
        elif t.detail:
            detail = f'<div class="qg-t-detail">{escape(t.detail)}</div>'
        time = f" · {t.time_s}s" if t.status != "not_run" else ""
        rows.append(f'<div class="qg-t-row"><span>Test {t.index} <span class="qg-muted">({kind}{time})</span></span>'
                    f'<span class="qg-t-chip {cls}">{chip}</span></div>{detail}')
    tests = f'<div class="qg-card"><h3>Test cases</h3>{"".join(rows)}</div>'
    st = ev.static
    syn = ("✅ no syntax problems found" if st.syntax_ok else f"❌ syntax problem: {escape(st.syntax_error)}" if st.syntax_ok is False
           else "balanced brackets (syntax not compiled)")
    static = ('<div class="qg-card"><h3>Static analysis <span class="qg-muted">(parsing only — your code was not run)</span></h3>'
              f"<p>{syn}</p>{_lis(st.issues)}"
              + (f"<b>Signals (heuristic)</b>{_lis(st.signals)}" if st.signals else "")
              + (f'<b class="qg-bad">Risky constructs</b>{_lis(st.risky)}' if st.risky else "") + "</div>")
    ai = ""
    if ev.ai:
        r = ev.ai
        ai = ('<div class="qg-card"><h3>AI review <span class="qg-pill qg-pill-warn">advisory · can be wrong</span></h3>'
              f"<p>{escape(r.summary)}</p>"
              f'<div class="qg-two"><div class="qg-fb"><b>Time complexity</b> <span class="qg-muted">(AI estimate)</span><br>{escape(r.time_complexity) or "—"}</div>'
              f'<div class="qg-fb"><b>Space complexity</b> <span class="qg-muted">(AI estimate)</span><br>{escape(r.space_complexity) or "—"}</div></div>'
              + (f"<b>Logic issues</b>{_lis(r.logic_issues)}" if r.logic_issues else "")
              + (f"<b>Edge cases to handle</b>{_lis(r.edge_cases_missed)}" if r.edge_cases_missed else "")
              + (f"<b>Readability</b><p>{escape(r.readability)}</p>" if r.readability else "")
              + (f"<b>Suggestions</b>{_lis(r.suggestions)}" if r.suggestions else "") + "</div>")
    elif ev.ai_note:
        ai = f'<div class="qg-banner">AI review unavailable: {escape(ev.ai_note)}</div>'
    return f'{mode}<div class="qg-card">{score}</div>{extra}{tests}{static}{ai}'


def performance_html(s: CodingSummary) -> str:
    if not s.has_data:
        return '<div class="qg-card">' + empty_state("📈", "No coding results yet", "Your coding performance appears here after you solve a problem or finish a coding quiz.") + "</div>"
    def stat(label, value, sub=""):
        return (f'<div class="qg-card qg-stat"><div class="qg-stat-label">{label}</div><div class="qg-stat-value">{value}</div>'
                f'<div class="qg-stat-sub">{sub}</div></div>')
    tiles = ('<div class="qg-stats">'
             + stat("Problems attempted", str(s.problems_attempted), f"{s.submissions} submission(s)")
             + stat("Problems completed", str(s.problems_completed), f"{s.completed_verified} verified by execution · {s.completed_ai} AI-assessed")
             + stat("Problem success", f"{s.problem_success_pct:.0f}%" if s.problem_success_pct is not None else "—", "completed / attempted")
             + stat("Coding quiz accuracy", f"{s.quiz_accuracy_pct:.0f}%" if s.quiz_accuracy_pct is not None else "—",
                    f"{s.quiz_correct}/{s.quiz_answered} answered correctly") + "</div>")

    def bars(table):
        rows = []
        for k, st in sorted(table.items(), key=lambda kv: (kv[1].success_pct is None, kv[1].success_pct or 0)):
            pct = st.success_pct
            cls = "qg-bar-good" if pct is not None and pct >= 80 else ("qg-bar-mid" if pct is not None and pct >= 60 else "qg-bar-bad")
            n = st.attempted + st.quiz_answered
            rows.append(f'<div class="qg-bar-row"><span class="qg-bar-label">{escape(k)}</span><div class="qg-bar"><div class="{cls}" style="width:{pct or 0}%"></div></div>'
                        f'<span class="qg-bar-val">{pct:.0f}% <span class="qg-muted">({n} item{"s" if n != 1 else ""})</span></span></div>')
        return "".join(rows) or "<p>No data yet.</p>"
    mistakes = _lis([f"{t.replace('_', ' ')} ({n}×)" for t, n in s.common_mistakes]) or "<p>None recorded.</p>"
    return (tiles + f'<div class="qg-two"><div class="qg-card"><h3>By topic</h3>{bars(s.by_topic)}</div>'
            f'<div class="qg-card"><h3>By difficulty</h3>{bars(s.by_difficulty)}</div></div>'
            f'<div class="qg-two"><div class="qg-card"><h3>Common mistakes</h3><p>From AI reviews of your submissions.</p>{mistakes}</div>'
            f'<div class="qg-card"><h3>Suggested next challenges</h3>{_lis(s.suggestions)}</div></div>')


# ====================================================================== controller
class CodingController:
    def __init__(self, quiz_ctl: QuizController, generator: CodingGenerator, evaluator: CodingEvaluator):
        self.quiz = quiz_ctl
        self.gen = generator
        self.ev = evaluator
        quiz_ctl.coding_gen = generator  # lets "Practise weak topics" work on coding quizzes

    def exec_banner(self) -> str:
        if self.ev.sandbox is not None:
            return banner("✔ <b>Code execution is enabled</b> through an isolated Docker sandbox (no network, memory/CPU/time limits). "
                          "Test results come from real runs.", True)
        return banner("⚠ <b>Code execution is disabled on this server</b> (no isolated sandbox is available). Submissions get static analysis "
                      "and an AI review, clearly labelled as such. <b>No test case is ever run or reported as passed.</b>")

    # ---- coding quizzes (flow into the Practice Quiz page)
    def generate_quiz(self, sid, kind, language, topic, difficulty, n, time_limit, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        try:
            cfg = QuizConfig(domain="coding", language=language or "", topic=topic or "", n_questions=int(n) if n is not None else 5,
                             difficulty=difficulty, question_type="mixed" if kind == "mixed" else "mcq", coding_kind=kind,
                             time_limit_min=max(0, int(time_limit or 0)), mode="Practice", grounded=False, subject=f"{language} {topic}")
            quiz = self.gen.generate_quiz(sess, cfg, progress)
        except QuizGenerationError as exc:
            return banner(escape(exc.user_message)), False, *self.quiz.view(sess)
        except ValueError as exc:
            return banner(f"Invalid settings: {escape(str(exc)[:200])}"), False, *self.quiz.view(sess)
        qs.start_attempt(sess, quiz)
        note = f" {'; '.join(quiz.warnings)}" if quiz.warnings else ""
        return banner(f"Coding quiz ready: {len(quiz.questions)} questions.{escape(note)}", True), True, *self.quiz.view(sess)

    # ---- workspace
    def _pack(self, d: dict) -> tuple:
        return tuple(d.get(k, NOOP()) for k in WS_KEYS)

    def ws_view(self, sess: SessionData, output: str = "") -> tuple:
        ws = current_workspace(sess)
        if ws is None:
            return self._pack(dict(ws_empty=NOOP(visible=True, value=WS_EMPTY), ws_panel=NOOP(visible=False), output=NOOP(value=""),
                                   sol_group=NOOP(visible=False)))
        langs = available_languages(ws)
        out = output or (evaluation_html(ws.last, ws) if ws.last else "")
        # The reference solution is put into the page ONLY after the student asks for it (and has submitted); until then the
        # component is empty, so it never reaches the browser, not even inside a hidden element.
        shown = ws.solution_unlocked and bool(sess.indexes.get("solution_shown"))
        return self._pack(dict(
            ws_empty=NOOP(visible=False), ws_panel=NOOP(visible=True), problem=problem_html(ws),
            lang=NOOP(choices=langs, value=ws.language, interactive=len(langs) > 1),
            editor=NOOP(value=ws.drafts.get(ws.language) or ws.problem.starter_code.get(ws.language, ""), language=EDITOR_LANG[ws.language]),
            output=NOOP(value=out), sol_group=NOOP(visible=shown),
            sol_code=NOOP(value=ws.problem.solution if shown else "", language=EDITOR_LANG[ws.problem.language]), sol_note=""))

    def open_page(self, sid):
        sess = session_store.get(sid)
        return (*self.ws_view(sess), performance_html(coding_summary(sess)))

    def generate_problem(self, sid, kind, language, topic, difficulty, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        try:
            problem = self.gen.generate_problem(sess, kind, language, topic, difficulty, progress=progress)
        except QuizGenerationError as exc:
            return (banner(escape(exc.user_message)), *self.ws_view(sess), performance_html(coding_summary(sess)))
        start_workspace(sess, problem)
        sess.indexes["solution_shown"] = False
        note = (" " + " ".join(problem.warnings)) if problem.warnings else ""
        return (banner(f"Challenge ready: {escape(problem.title)}.{escape(note)}", not problem.warnings), *self.ws_view(sess),
                performance_html(coding_summary(sess)))

    def change_language(self, sid, new_lang, code):
        sess = session_store.get(sid)
        ws = current_workspace(sess)
        if ws is None:
            return self.ws_view(sess)
        switch_language(ws, new_lang, code or "")
        return self.ws_view(sess)

    def save_draft(self, sid, language, code):
        ws = current_workspace(session_store.get(sid))
        if ws is not None and language == ws.language:
            ws.drafts[ws.language] = code or ""

    def reset(self, sid):
        sess = session_store.get(sid)
        ws = current_workspace(sess)
        if ws is not None:
            reset_code(ws)
        return self.ws_view(sess)

    def submit(self, sid, language, code, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        ws = current_workspace(sess)
        if ws is None:
            return (banner("Generate a challenge first."), *self.ws_view(sess), performance_html(coding_summary(sess)))
        if language in available_languages(ws):
            ws.language = language
        progress(0.2, "Analysing and evaluating your code")
        try:
            ev = self.ev.evaluate(ws.problem, ws.language, code or "")
        except ValueError as exc:
            return (banner(escape(str(exc))), *self.ws_view(sess), performance_html(coding_summary(sess)))
        record_submission(sess, ws, ev, code)
        return (banner("Submission evaluated. Reference solution unlocked below.", True), *self.ws_view(sess), performance_html(coding_summary(sess)))

    def show_solution(self, sid):
        sess = session_store.get(sid)
        ws = current_workspace(sess)
        if ws is None or not ws.solution_unlocked:
            return (banner("Submit an attempt first — the reference solution unlocks after your first submission."), *self._solution_updates(None))
        sess.indexes["solution_shown"] = True
        return (banner(f"Reference solution ({escape(ws.problem.language)}). Compare it with your own approach.", True), *self._solution_updates(ws))

    @staticmethod
    def _solution_updates(ws: CodingWorkspace | None):
        if ws is None:
            return NOOP(visible=False), NOOP(value="")
        return NOOP(visible=True), NOOP(value=ws.problem.solution, language=EDITOR_LANG[ws.problem.language])


# ====================================================================== Gradio builders
def build_coding_page(sid: gr.State, ctl: CodingController) -> SimpleNamespace:
    c = SimpleNamespace()
    c.banner = gr.HTML(ctl.exec_banner())
    with gr.Tabs():
        with gr.Tab("Quick quizzes"):
            gr.HTML('<div class="qg-card"><h3>Coding quizzes</h3><p>Programming MCQs, output prediction and debugging questions. '
                    "They open in the Practice Quiz page, with scoring, review, retry and feedback. Expected outputs are independently checked "
                    "(by execution when a sandbox is available, otherwise by an AI hand-trace).</p></div>")
            with gr.Row():
                c.q_kind = gr.Dropdown(label="Question kind", choices=KIND_CHOICES, value="mixed")
                c.q_lang = gr.Dropdown(label="Language", choices=LANGUAGES, value="Python")
                c.q_topic = gr.Dropdown(label="Topic", choices=TOPICS, value="Arrays")
            with gr.Row():
                c.q_diff = gr.Dropdown(label="Difficulty", choices=["Easy", "Medium", "Hard", "Mixed"], value="Mixed")
                c.q_n = gr.Slider(1, MAX_CODING_QUESTIONS, value=5, step=1, label="Number of questions")
                c.q_time = gr.Number(label="Time limit (minutes, 0 = untimed)", value=0, precision=0, minimum=0, maximum=240)
            c.q_button = gr.Button("✨ Generate coding quiz", variant="primary")
            c.q_status = gr.HTML()
            c.q_flag = gr.State(False)
        with gr.Tab("Problems & code completion"):
            gr.HTML('<div class="qg-card"><h3>Coding workspace</h3><p>Solve a full programming problem or complete missing code. '
                    "Your reference solution and hidden tests stay on the server; the reference unlocks after your first submission.</p></div>")
            with gr.Row():
                c.p_kind = gr.Dropdown(label="Challenge type", choices=PROBLEM_KINDS, value="problem")
                c.p_lang = gr.Dropdown(label="Language", choices=LANGUAGES, value="Python")
                c.p_topic = gr.Dropdown(label="Topic", choices=TOPICS, value="Arrays")
                c.p_diff = gr.Dropdown(label="Difficulty", choices=DIFFICULTIES, value="Easy")
            c.p_button = gr.Button("✨ Generate challenge", variant="primary")
            c.p_status = gr.HTML()
            c.ws_empty = gr.HTML(WS_EMPTY)
            with gr.Row(visible=False, equal_height=False) as c.ws_panel:
                with gr.Column(scale=5):
                    c.problem = gr.HTML()
                with gr.Column(scale=6):
                    c.lang = gr.Dropdown(label="Language", choices=LANGUAGES, value="Python")
                    c.editor = gr.Code(label="Your code", language="python", lines=22, interactive=True)
                    with gr.Row():
                        c.submit = gr.Button("▶ Submit solution", variant="primary")
                        c.reset = gr.Button("↺ Reset code")
                        c.solution_btn = gr.Button("🔓 Show reference solution")
            c.output = gr.HTML()
            with gr.Column(visible=False) as c.sol_group:
                c.sol_note = gr.HTML()
                c.sol_code = gr.Code(label="Reference solution (server-side until you submit)", language="python", interactive=False, lines=14)
    gr.HTML('<div class="qg-card"><h3>My coding performance</h3><p>Built from your real submissions and coding quizzes in this session.</p></div>')
    c.perf = gr.HTML()
    return c


def wire_coding(sid: gr.State, ctl: CodingController, c: SimpleNamespace, quiz_view_outputs: list):
    """Attach events. Returns the quiz-generation event so the shell can open the Practice Quiz page afterwards."""
    ws_out = [getattr(c, k) for k in ["ws_empty", "ws_panel", "problem", "lang", "editor", "output", "sol_group", "sol_code", "sol_note"]]

    def with_progress(fn):
        def run(*args, progress=gr.Progress()):
            return fn(*args, progress=lambda f, d="": progress(f, desc=d))
        return run

    quiz_event = c.q_button.click(with_progress(ctl.generate_quiz), [sid, c.q_kind, c.q_lang, c.q_topic, c.q_diff, c.q_n, c.q_time],
                                  [c.q_status, c.q_flag, *quiz_view_outputs], show_progress="full", api_name="coding_quiz_generate")
    c.p_button.click(with_progress(ctl.generate_problem), [sid, c.p_kind, c.p_lang, c.p_topic, c.p_diff],
                     [c.p_status, *ws_out, c.perf], show_progress="full", api_name="coding_problem_generate")
    c.lang.input(ctl.change_language, [sid, c.lang, c.editor], ws_out, api_name="coding_language", show_progress="hidden")
    c.reset.click(ctl.reset, sid, ws_out, api_name="coding_reset", show_progress="hidden")
    c.editor.blur(ctl.save_draft, [sid, c.lang, c.editor], None, api_name=False, show_progress="hidden")
    c.submit.click(with_progress(ctl.submit), [sid, c.lang, c.editor], [c.p_status, *ws_out, c.perf], show_progress="full",
                   api_name="coding_submit")
    c.solution_btn.click(ctl.show_solution, sid, [c.p_status, c.sol_group, c.sol_code], api_name="coding_solution", show_progress="hidden")
    return SimpleNamespace(quiz_event=quiz_event, refresh=(ctl.open_page, [*ws_out, c.perf]))

"""Generate Quiz form + Practice Quiz (quiz-taking) page, and the controller that backs them."""
from __future__ import annotations

from html import escape
from types import SimpleNamespace

import gradio as gr
from pydantic import ValidationError

from backend import quiz_session as qs
from backend.feedback import build_feedback
from backend.quiz_evaluator import Grader
from backend.quiz_generator import QuizGenerationError, QuizGenerator
from backend.quiz_retry import build_retry_quiz, improvement, retry_candidates
from backend.rag_pipeline import RAGPipeline
from backend.session_manager import SessionData, store as session_store
from config import settings
from frontend.dashboard import empty_state
from frontend.quiz_render import (FILTERS, confirm_html, header_html, palette_html, question_card_html, results_summary_html,
                                  review_html, timer_html)
from models.coding_models import TOPICS
from models.quiz_models import QTYPE_CHOICES, QuizConfig

GENERAL = "__general__"
MODES = ["Practice", "Exam Simulation", "Topic-wise", "Unit-wise", "Revision"]
VIEW_MODES = [("One question at a time", "single"), ("All questions on one page", "all")]
FORMAT_TO_TYPE = {label: value for label, value in QTYPE_CHOICES}
EMPTY_HTML = '<div class="qg-card">' + empty_state("📝", "No quiz in progress", "Generate a quiz on the “Generate Quiz” page and it will open here.") + "</div>"
NOOP = gr.update

# Order of the outputs every quiz-taking handler returns.
VIEW_KEYS = ["empty", "panel", "header", "palette", "timer_html", "mode", "question", "radio", "text", "jump", "mark",
             "single", "all", "confirm_row", "confirm_msg", "results_group", "results", "filter", "review", "retry_btn",
             "weak_btn", "action_msg", "timer", "rev"]


def banner(msg: str, ok: bool = False) -> str:
    return f'<div class="qg-banner{" ok" if ok else ""}">{msg}</div>'


class QuizController:
    def __init__(self, rag: RAGPipeline, generator: QuizGenerator | None = None, grader: Grader | None = None, coding_generator=None):
        self.rag = rag
        self.gen = generator or QuizGenerator(rag)
        self.grader = grader  # AI-assisted short-answer grading (None = deterministic scoring only)
        self.coding_gen = coding_generator

    # ------------------------------------------------------------------ form
    def _materials(self, sess: SessionData):
        return [("All indexed material", "")] + self.rag.scope_options(sess)["materials"] + [("General knowledge (no uploaded material)", GENERAL)]

    @staticmethod
    def _providers():
        have = [p for p in ("groq", "gemini") if settings.key_for(p)] or ["groq", "gemini"]
        return [(f"{p.title()} · {settings.model_for(p)}", p) for p in have]

    def form_refresh(self, sid):
        sess = session_store.get(sid)
        first = not sess.indexes.get("quiz_form_init")
        sess.indexes["quiz_form_init"] = True
        p = sess.profile
        has_material = len(self.rag.store(sess)) > 0
        # switch the material choice when study material first appears (or all of it goes), otherwise keep the student's choice
        changed = first or has_material != sess.indexes.get("quiz_form_material")
        sess.indexes["quiz_form_material"] = has_material
        providers = self._providers()
        default_provider = settings.llm_provider if settings.llm_provider in dict((v, l) for l, v in providers) else providers[0][1]
        return (
            NOOP(value=p.subject) if (first and p.subject) else NOOP(),
            NOOP(choices=self._materials(sess), value=("" if has_material else GENERAL)) if changed else NOOP(choices=self._materials(sess)),
            NOOP(choices=[("All units", "")], value="") if first else NOOP(),
            NOOP(choices=[("All topics", "")], value="") if first else NOOP(),
            NOOP(value=p.difficulty) if first else NOOP(),
            NOOP(value=FORMAT_TO_TYPE.get(p.question_format, "mcq")) if first else NOOP(),
            NOOP(choices=providers, value=default_provider) if first else NOOP(choices=providers),
        )

    def units_update(self, sid, material):
        sess = session_store.get(sid)
        units = [] if material == GENERAL else self.rag.units_for(sess, material or "")
        return NOOP(choices=[("All units", "")] + [(u, u) for u in units], value=""), NOOP(choices=[("All topics", "")], value="")

    def topics_update(self, sid, material, unit):
        sess = session_store.get(sid)
        topics = [] if material == GENERAL else self.rag.topics_for(sess, material or "", unit or "")
        return NOOP(choices=[("All topics", "")] + [(t, t) for t in topics], value="")

    def generate(self, sid, subject, material, unit, topic, n, difficulty, qtype, time_limit, objective, mode, provider,
                 progress=lambda f, d="": None):
        sess = session_store.get(sid)
        grounded = material != GENERAL
        try:
            cfg = QuizConfig(subject=(subject or "").strip()[:80], material_doc_id=material if grounded else "",
                             unit=(unit or "") if grounded else "", topic=(topic or "") if grounded else "",
                             n_questions=int(n) if n is not None else 5, difficulty=difficulty, question_type=qtype,
                             time_limit_min=max(0, int(time_limit or 0)), objective=(objective or "").strip()[:300], mode=mode,
                             grounded=grounded, provider=provider or "")
            quiz = self.gen.generate(sess, cfg, progress)
        except QuizGenerationError as exc:
            return banner(escape(exc.user_message)), False, *self.view(sess)
        except (ValidationError, ValueError) as exc:
            return banner(f"Invalid quiz settings: {escape(str(exc)[:200])}"), False, *self.view(sess)
        qs.start_attempt(sess, quiz)
        timed = sess.current_quiz.time_limit_s
        note = f" Time limit: {timed // 60} min." if timed else ""
        got = len(quiz.questions)
        if got < cfg.n_questions:  # say it plainly; the reason is shown with the quiz
            return banner(f"Quiz ready with {got} of the {cfg.n_questions} questions you asked for. "
                          f"{escape(' '.join(quiz.warnings))}{note}"), True, *self.view(sess)
        return banner(f"Quiz ready: {got} questions.{note}", True), True, *self.view(sess)

    # ------------------------------------------------------------------ quiz view
    def view(self, sess: SessionData, confirm: bool = False, msg: str = "") -> tuple:
        a = qs.current(sess)
        d: dict = {}
        if a is None:
            d.update(empty=NOOP(visible=True, value=EMPTY_HTML), panel=NOOP(visible=False), results_group=NOOP(visible=False),
                     timer=NOOP(active=False), confirm_row=NOOP(visible=False), rev="")
            return self._pack(d)
        qs.enforce_deadline(sess, a, grader=self.grader)
        rev = f"{a.quiz.quiz_id}:{a.view_mode}:{int(a.submitted)}"
        if a.submitted:
            fb = build_feedback(a.result, a.quiz)
            imp = improvement(sess.quiz_history, a.quiz.root_quiz_id)
            n_retry = len(retry_candidates(a))
            flt = sess.indexes.get("review_filter", "all")
            d.update(empty=NOOP(visible=False), panel=NOOP(visible=False), results_group=NOOP(visible=True),
                     results=results_summary_html(a.quiz, a, a.result, fb, imp), filter=NOOP(value=flt),
                     review=review_html(a.quiz, a.result, flt),
                     retry_btn=NOOP(value=f"↻ Retry incorrect questions ({n_retry})" if n_retry else "No incorrect questions to retry",
                                    interactive=n_retry > 0),
                     weak_btn=NOOP(visible=bool(fb.weak)), action_msg=msg, timer=NOOP(active=False), confirm_row=NOOP(visible=False), rev=rev)
            return self._pack(d)
        q = qs.question_at(a)
        saved = a.answers.get(q.id)
        choice_q = q.type in ("mcq", "true_false")
        choices = ([(f"{'ABCD'[i]}. {o}", 'ABCD'[i]) for i, o in enumerate(q.options)] if q.type == "mcq"
                   else [("True", "True"), ("False", "False")])
        text_label = {"fill_blank": "Your answer (fill in the blank)", "output": "Your answer (the exact output the program prints)"}.get(q.type, "Your answer")
        d.update(
            empty=NOOP(visible=False), panel=NOOP(visible=True), results_group=NOOP(visible=False),
            header=header_html(a), palette=palette_html(a), timer_html=timer_html(qs.remaining_seconds(a)),
            mode=NOOP(value=a.view_mode),
            question=question_card_html(q, a.index, len(a.quiz.questions)),
            radio=NOOP(visible=choice_q, choices=choices if choice_q else [], value=saved if choice_q else None,
                       label="Choose one answer"),
            text=NOOP(visible=not choice_q, value="" if choice_q else (saved or ""),
                      lines={"fill_blank": 1, "output": 4}.get(q.type, 5), label=text_label),
            jump=NOOP(choices=self._jump_choices(a), value=a.index),
            mark=NOOP(value="🚩 Unmark" if q.id in a.marked else "🚩 Mark for review"),
            single=NOOP(visible=a.view_mode == "single"), all=NOOP(visible=a.view_mode == "all"),
            confirm_row=NOOP(visible=confirm),
            confirm_msg=confirm_html(qs.unanswered_count(a), len(a.marked)) if confirm else "",
            timer=NOOP(active=bool(a.time_limit_s)), rev=rev)
        return self._pack(d)

    @staticmethod
    def _jump_choices(a) -> list:
        return [(f"{i + 1}. " + ("✓" if x.id in a.answers else "·") + (" 🚩" if x.id in a.marked else ""), i)
                for i, x in enumerate(a.quiz.questions)]

    @staticmethod
    def _pack(d: dict) -> tuple:
        return tuple(d.get(k, NOOP()) for k in VIEW_KEYS)

    # ------------------------------------------------------------------ attempt handlers
    def _save_current(self, sess, a, radio, text) -> None:
        if a.submitted or a.view_mode != "single":
            return
        q = qs.question_at(a)
        qs.save_answer(sess, a, q.id, radio if q.type in ("mcq", "true_false") else text, grader=self.grader)

    def _act(self, sid, radio, text, fn=None, confirm=False):
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is not None:
            self._save_current(sess, a, radio, text)
            if fn and not a.submitted:
                fn(sess, a)
        return self.view(sess, confirm=confirm and a is not None and not a.submitted)

    def open_page(self, sid):
        return self.view(session_store.get(sid))

    def prev(self, sid, radio, text):
        return self._act(sid, radio, text, lambda s, a: qs.goto(a, a.index - 1))

    def next(self, sid, radio, text):
        return self._act(sid, radio, text, lambda s, a: qs.goto(a, a.index + 1))

    def jump(self, sid, index, radio, text):
        return self._act(sid, radio, text, lambda s, a: qs.goto(a, int(index)) if index is not None else None)

    def mark(self, sid, radio, text):
        return self._act(sid, radio, text, lambda s, a: qs.toggle_mark(a, qs.question_at(a).id))

    def set_mode(self, sid, mode, radio, text):
        def apply(s, a):
            a.view_mode = "all" if mode == "all" else "single"
        return self._act(sid, radio, text, apply)

    def ask_submit(self, sid, radio, text):
        return self._act(sid, radio, text, confirm=True)

    def confirm_submit(self, sid, radio, text):
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is not None:
            self._save_current(sess, a, radio, text)
            qs.submit(sess, a, grader=self.grader)  # idempotent: repeated clicks never record a second result
            sess.indexes["review_filter"] = "all"
        return self.view(sess)

    def cancel_submit(self, sid):
        return self.view(session_store.get(sid))

    def tick(self, sid):
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is None or a.submitted or not a.time_limit_s:
            return self.view(sess)
        if qs.enforce_deadline(sess, a, grader=self.grader):
            return self.view(sess)  # time is up: show results
        return self._pack({"timer_html": timer_html(qs.remaining_seconds(a))})

    # light-weight updates (no full re-render, so typing is never interrupted)
    def on_answer(self, sid, radio, text):
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is None or a.submitted:
            return NOOP(), NOOP(), NOOP()
        self._save_current(sess, a, radio, text)
        return header_html(a), palette_html(a), NOOP(choices=self._jump_choices(a), value=a.index)

    def save_one(self, sid, question_id, value):
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is None:
            return NOOP(), NOOP()
        qs.save_answer(sess, a, question_id, value, grader=self.grader)
        return header_html(a), palette_html(a)

    def mark_one(self, sid, question_id, flag):
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is None:
            return NOOP(), NOOP()
        qs.toggle_mark(a, question_id, bool(flag))
        return header_html(a), palette_html(a)

    # ------------------------------------------------------------------ results actions
    def set_filter(self, sid, flt):
        sess = session_store.get(sid)
        a = qs.current(sess)
        flt = flt if flt in {v for _, v in FILTERS} else "all"
        sess.indexes["review_filter"] = flt
        return review_html(a.quiz, a.result, flt) if a is not None and a.submitted else NOOP()

    def retry(self, sid):
        """Start a new attempt with only the questions answered wrongly. The original attempt and its score are untouched."""
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is None or not a.submitted:
            return self.view(sess, msg=banner("Submit the quiz first."))
        quiz = build_retry_quiz(a)
        if quiz is None:
            return self.view(sess, msg=banner("There are no incorrect questions to retry."))
        qs.start_attempt(sess, quiz)
        sess.indexes["review_filter"] = "all"
        return self.view(sess)

    def practise_weak(self, sid, progress=lambda f, d="": None):
        """Generate a fresh quiz aimed at the weak topics of the quiz just finished, at the recommended difficulty."""
        sess = session_store.get(sid)
        a = qs.current(sess)
        if a is None or not a.submitted:
            return self.view(sess, msg=banner("Submit the quiz first."))
        fb = build_feedback(a.result, a.quiz)
        if not fb.weak:
            return self.view(sess, msg=banner("No weak topics were found in this quiz.", True))
        base = a.quiz.config
        try:
            if base.domain == "coding":
                if self.coding_gen is None:
                    return self.view(sess, msg=banner("Coding practice is not available."))
                topic = next((t for t in fb.weak if t in TOPICS), base.topic)
                cfg = base.model_copy(update={"topic": topic, "difficulty": fb.next_difficulty or "Mixed", "mode": "Practice",
                                              "time_limit_min": 0, "n_questions": min(max(base.n_questions, 3), 6)})
                quiz = self.coding_gen.generate_quiz(sess, cfg, progress)
            else:
                cfg = base.model_copy(update={"objective": "Weak topics to practise: " + ", ".join(fb.weak[:4]), "unit": "", "topic": "",
                                              "difficulty": fb.next_difficulty or "Mixed", "mode": "Practice", "time_limit_min": 0,
                                              "n_questions": min(max(len(fb.weak) * 2, 3), 8)})
                quiz = self.gen.generate(sess, cfg, progress)
        except QuizGenerationError as exc:
            return self.view(sess, msg=banner(escape(exc.user_message)))
        qs.start_attempt(sess, quiz)
        return self.view(sess)


# ====================================================================== Gradio builders
def build_generate_form() -> SimpleNamespace:
    gr.HTML('<div class="qg-card"><h3>Generate a quiz</h3><p>Choose your material and settings. Questions are generated from the '
            'passages retrieved from your uploaded PDFs and syllabus, and every question keeps its source and page reference.</p></div>')
    g = SimpleNamespace()
    with gr.Row():
        g.subject = gr.Textbox(label="Subject", placeholder="e.g. Data Structures", max_lines=1)
        g.material = gr.Dropdown(label="Study material", choices=[("All indexed material", ""), ("General knowledge (no uploaded material)", GENERAL)], value=GENERAL)
        g.provider = gr.Dropdown(label="AI provider", choices=QuizController._providers(), value=QuizController._providers()[0][1])
    with gr.Row():
        g.unit = gr.Dropdown(label="Unit", choices=[("All units", "")], value="")
        g.topic = gr.Dropdown(label="Topic", choices=[("All topics", "")], value="")
        g.objective = gr.Textbox(label="Learning objective (optional)", placeholder="e.g. time complexity of searching", max_lines=1)
    with gr.Row():
        g.n = gr.Slider(1, 20, value=5, step=1, label="Number of questions")
        g.qtype = gr.Dropdown(label="Question type", choices=QTYPE_CHOICES, value="mcq")
        g.difficulty = gr.Dropdown(label="Difficulty", choices=["Easy", "Medium", "Hard", "Mixed"], value="Mixed")
    with gr.Row():
        g.mode = gr.Dropdown(label="Quiz mode", choices=MODES, value="Practice",
                             info="Exam Simulation is always timed (1.5 min per question if no limit is set).")
        g.time_limit = gr.Number(label="Time limit (minutes, 0 = untimed)", value=0, precision=0, minimum=0, maximum=240)
    g.button = gr.Button("✨ Generate quiz", variant="primary")
    g.status = gr.HTML()
    g.flag = gr.State(False)
    return g


def build_practice_view(sid: gr.State, ctl: QuizController) -> SimpleNamespace:
    p = SimpleNamespace()
    p.rev = gr.State("")
    p.empty = gr.HTML(EMPTY_HTML)
    with gr.Column(visible=False) as p.panel:
        with gr.Row():
            p.header = gr.HTML()
            p.timer_html = gr.HTML()
        p.palette = gr.HTML()
        p.mode = gr.Radio(VIEW_MODES, value="single", label="View", container=False)
        with gr.Column() as p.single:
            p.question = gr.HTML()
            p.radio = gr.Radio(choices=[], label="Choose one answer", visible=False)
            p.text = gr.Textbox(label="Your answer", visible=False, lines=1)
            p.jump = gr.Dropdown(label="Jump to question", choices=[], value=None)
            with gr.Row():
                p.prev = gr.Button("← Previous")
                p.mark = gr.Button("🚩 Mark for review")
                p.next = gr.Button("Next →")
        with gr.Column(visible=False) as p.all:
            @gr.render(inputs=[sid, p.rev])
            def render_all(session_id, _rev):
                """Dynamic one-card-per-question view; rebuilt whenever the quiz or view mode changes."""
                sess = session_store.get(session_id)
                a = qs.current(sess)
                if a is None or a.submitted or a.view_mode != "all":
                    return
                total = len(a.quiz.questions)
                for i, q in enumerate(a.quiz.questions):
                    gr.HTML(question_card_html(q, i, total))
                    if q.type in ("mcq", "true_false"):
                        opts = ([(f"{'ABCD'[k]}. {o}", "ABCD"[k]) for k, o in enumerate(q.options)] if q.type == "mcq"
                                else [("True", "True"), ("False", "False")])
                        inp = gr.Radio(opts, value=a.answers.get(q.id), label="Choose one answer")
                        inp.input(lambda v, _s=session_id, _q=q.id: ctl.save_one(_s, _q, v), inp, [p.header, p.palette],
                                  show_progress="hidden", api_name=False)
                    else:
                        inp = gr.Textbox(value=a.answers.get(q.id, ""), lines=1 if q.type == "fill_blank" else 4,
                                         label="Your answer (fill in the blank)" if q.type == "fill_blank" else "Your answer")
                        inp.blur(lambda v, _s=session_id, _q=q.id: ctl.save_one(_s, _q, v), inp, [p.header, p.palette],
                                 show_progress="hidden", api_name=False)
                    flag = gr.Checkbox(label="Mark for review", value=q.id in a.marked)
                    flag.input(lambda v, _s=session_id, _q=q.id: ctl.mark_one(_s, _q, v), flag, [p.header, p.palette],
                               show_progress="hidden", api_name=False)
        p.submit = gr.Button("Submit quiz", variant="primary")
        with gr.Column(visible=False) as p.confirm_row:
            p.confirm_msg = gr.HTML()
            with gr.Row():
                p.confirm = gr.Button("Yes, submit my answers", variant="primary")
                p.cancel = gr.Button("Keep working")
    with gr.Column(visible=False) as p.results_group:
        p.results = gr.HTML()
        with gr.Row():
            p.retry_btn = gr.Button("↻ Retry incorrect questions", variant="primary")
            p.weak_btn = gr.Button("🎯 Practise weak topics", visible=False)
        p.action_msg = gr.HTML()
        p.filter = gr.Radio(FILTERS, value="all", label="Review", container=False)
        p.review = gr.HTML()
    p.timer = gr.Timer(1.0, active=False)
    return p


def view_outputs(p: SimpleNamespace) -> list:
    return [getattr(p, k) for k in VIEW_KEYS]


def wire_quiz(sid: gr.State, ctl: QuizController, g: SimpleNamespace, p: SimpleNamespace):
    """Attach all events. Returns the generate event so the shell can chain navigation to the quiz page."""
    out = view_outputs(p)

    def with_progress(fn):
        def run(*args, progress=gr.Progress()):
            return fn(*args, progress=lambda f, d="": progress(f, desc=d))
        return run

    # --- form
    form_outputs = [g.subject, g.material, g.unit, g.topic, g.difficulty, g.qtype, g.provider]
    refresh_form = lambda session_id: ctl.form_refresh(session_id)  # noqa: E731
    g.material.change(ctl.units_update, [sid, g.material], [g.unit, g.topic], api_name="quiz_units")
    g.unit.change(ctl.topics_update, [sid, g.material, g.unit], g.topic, api_name="quiz_topics")
    gen_event = g.button.click(
        with_progress(ctl.generate),
        [sid, g.subject, g.material, g.unit, g.topic, g.n, g.difficulty, g.qtype, g.time_limit, g.objective, g.mode, g.provider],
        [g.status, g.flag, *out], show_progress="full", api_name="quiz_generate")

    # --- quiz taking
    answer_in = [sid, p.radio, p.text]
    p.prev.click(ctl.prev, answer_in, out, api_name="quiz_prev", show_progress="hidden")
    p.next.click(ctl.next, answer_in, out, api_name="quiz_next", show_progress="hidden")
    p.jump.input(ctl.jump, [sid, p.jump, p.radio, p.text], out, api_name="quiz_jump", show_progress="hidden")
    p.mark.click(ctl.mark, answer_in, out, api_name="quiz_mark", show_progress="hidden")
    p.mode.input(ctl.set_mode, [sid, p.mode, p.radio, p.text], out, api_name="quiz_mode", show_progress="hidden")
    p.radio.input(ctl.on_answer, answer_in, [p.header, p.palette, p.jump], api_name=False, show_progress="hidden")
    p.text.blur(ctl.on_answer, answer_in, [p.header, p.palette, p.jump], api_name=False, show_progress="hidden")
    p.submit.click(ctl.ask_submit, answer_in, out, api_name="quiz_ask_submit", show_progress="hidden")
    p.confirm.click(ctl.confirm_submit, answer_in, out, api_name="quiz_submit", show_progress="minimal")
    p.cancel.click(ctl.cancel_submit, sid, out, api_name="quiz_cancel_submit", show_progress="hidden")
    p.timer.tick(ctl.tick, sid, out, api_name="quiz_tick", show_progress="hidden")
    p.retry_btn.click(ctl.retry, sid, out, api_name="quiz_retry", show_progress="hidden")
    p.weak_btn.click(with_progress(ctl.practise_weak), sid, out, api_name="quiz_practise_weak", show_progress="full")
    p.filter.input(ctl.set_filter, [sid, p.filter], p.review, api_name="quiz_filter", show_progress="hidden")
    return SimpleNamespace(generate=gen_event, refresh_form=(refresh_form, form_outputs), refresh_view=(ctl.open_page, out))

"""Application shell: sidebar, topbar, page switching, and the Settings page."""
from __future__ import annotations

from html import escape

import gradio as gr

from backend import exporter
from backend.assistant import StudyAssistant
from backend.profile_manager import update_profile
from backend.session_manager import store
from config import settings
from frontend.dashboard import render_dashboard
from backend.coding_evaluator import CodingEvaluator
from backend.coding_generator import CodingGenerator
from backend.quiz_generator import QuizGenerator
from backend.rag_pipeline import RAGPipeline
from backend.short_answer_grader import ShortAnswerGrader
from frontend.analytics_ui import AnalyticsController, build_analytics_page, wire_analytics
from frontend.assistant_ui import AssistantController, build_assistant_page, wire_assistant
from frontend.coding_ui import CodingController, build_coding_page, wire_coding
from frontend.material_ui import build_material_page
from frontend.quiz_ui import QuizController, build_generate_form, build_practice_view, view_outputs, wire_quiz
from models.profile_models import LearnerProfile
from providers import check_connection, get_provider

PAGES = [
    ("dashboard", "🏠", "Dashboard"),
    ("generate", "✨", "Generate Quiz"),
    ("material", "📚", "My Study Material"),
    ("practice", "📝", "Practice Quiz"),
    ("coding", "💻", "Coding Challenges"),
    ("analytics", "📊", "Performance Analytics"),
    ("assistant", "🤖", "AI Study Assistant"),
    ("settings", "⚙️", "Settings"),
]
TITLES = {key: label for key, _, label in PAGES}


def topbar_html(page: str, name: str) -> str:
    initial = escape((name or "S")[0].upper())
    return (f'<div class="qg-topbar"><div><div class="qg-crumb">QuizGen AI</div><h2>{escape(TITLES[page])}</h2></div>'
            f'<div class="qg-profile"><span class="qg-pill">Session only</span>{escape(name)}'
            f'<div class="qg-avatar">{initial}</div></div></div>')


def provider_status_html() -> str:
    prov = settings.llm_provider
    has_llm = bool(settings.key_for(prov))
    has_emb = bool(settings.gemini_api_key)
    parts = [
        f"LLM provider: <b>{escape(prov)}</b> ({escape(settings.model_for(prov))}) — "
        + ("API key found" if has_llm else "<b>no API key set</b>"),
        f"Embeddings: <b>{escape(settings.embedding_provider)}</b> ({escape(settings.gemini_embedding_model)}) — "
        + ("API key found" if has_emb else "<b>no GEMINI_API_KEY set</b>"),
    ]
    cls = "qg-banner ok" if has_llm and has_emb else "qg-banner"
    return f'<div class="{cls}">' + "<br>".join(parts) + "</div>"


def build_app(pipeline: RAGPipeline | None = None, generator: QuizGenerator | None = None, grader=None,
              coding_generator: CodingGenerator | None = None, coding_evaluator: CodingEvaluator | None = None,
              assistant: StudyAssistant | None = None) -> gr.Blocks:
    pipeline = pipeline or RAGPipeline()
    if grader is None and settings.ai_short_answer_grading:  # approximate AI grading only for short answers keywords cannot settle
        grader = ShortAnswerGrader(lambda: get_provider(None))
    coding_generator = coding_generator or CodingGenerator()
    coding_evaluator = coding_evaluator or CodingEvaluator(lambda name: get_provider(name), coding_generator.sandbox)
    quiz_ctl = QuizController(pipeline, generator, grader)
    coding_ctl = CodingController(quiz_ctl, coding_generator, coding_evaluator)
    analytics_ctl = AnalyticsController()
    assistant_ctl = AssistantController(assistant or StudyAssistant(pipeline))
    # uploaded files and generated exports held by Gradio are deleted once a session could no longer be alive
    with gr.Blocks(title="QuizGen AI", delete_cache=(1800, settings.session_ttl_minutes * 60)) as demo:
        sid = gr.State(None, delete_callback=store.delete)  # closing the tab eventually frees the session's data

        with gr.Row(elem_id="qg-shell", equal_height=False):
            # ---------------- sidebar ----------------
            with gr.Column(elem_id="qg-sidebar", scale=0):
                gr.HTML('<div class="qg-brand"><div class="qg-logo">Q</div><div><div class="qg-brand-name">QuizGen AI</div>'
                        '<div class="qg-brand-sub">Learn. Practise. Improve.</div></div></div>')
                nav_buttons = {}
                for key, icon, label in PAGES:
                    nav_buttons[key] = gr.Button(f"{icon}  {label}", elem_classes=["qg-nav"] + (["qg-nav-active"] if key == "dashboard" else []))
                gr.HTML('<div class="qg-side-note">Your data lives only in this session and is lost when it ends.</div>')

            # ---------------- main ----------------
            with gr.Column(elem_id="qg-main", scale=1):
                topbar = gr.HTML(topbar_html("dashboard", LearnerProfile().name))
                with gr.Column(elem_id="qg-content"):
                    pages: dict[str, gr.Column] = {}

                    # Dashboard
                    with gr.Column(visible=True) as pages["dashboard"]:
                        welcome = gr.HTML()
                        with gr.Row():
                            qa_gen = gr.Button("✨ Generate a quiz", variant="primary")
                            qa_up = gr.Button("📚 Upload study material")
                            qa_code = gr.Button("💻 Start coding practice")
                        with gr.Row():
                            qa_stats = gr.Button("📊 View my analytics")
                            qa_chat = gr.Button("🤖 Ask the study assistant")
                        stats = gr.HTML()
                        recent = gr.HTML()

                    # Generate quiz + Practice quiz (quiz taking)
                    with gr.Column(visible=False) as pages["generate"]:
                        gen_form = build_generate_form()
                    with gr.Column(visible=False) as pages["practice"]:
                        practice = build_practice_view(sid, quiz_ctl)

                    # Coding challenges
                    with gr.Column(visible=False) as pages["coding"]:
                        coding = build_coding_page(sid, coding_ctl)

                    # Performance analytics
                    with gr.Column(visible=False) as pages["analytics"]:
                        analytics = build_analytics_page(sid, analytics_ctl)

                    # AI study assistant
                    with gr.Column(visible=False) as pages["assistant"]:
                        chat = build_assistant_page(sid, assistant_ctl)

                    # Study material (PDF upload, syllabus, RAG explorer)
                    with gr.Column(visible=False) as pages["material"]:
                        material_outputs, material_refresh = build_material_page(sid, pipeline)

                    # Settings
                    with gr.Column(visible=False) as pages["settings"]:
                        gr.HTML('<div class="qg-card"><h3>Learner profile</h3><p>These preferences shape every quiz and explanation.</p></div>')
                        with gr.Row():
                            p_name = gr.Textbox(label="Name", value="Student", max_lines=1)
                            p_level = gr.Dropdown(["Beginner", "Intermediate", "Advanced"], value="Intermediate", label="Student level")
                            p_lang = gr.Dropdown(["English", "Hindi", "Marathi", "Spanish", "French", "German"], value="English",
                                                 label="Preferred language", allow_custom_value=True)
                        with gr.Row():
                            p_diff = gr.Dropdown(["Easy", "Medium", "Hard", "Mixed"], value="Mixed", label="Preferred difficulty")
                            p_fmt = gr.Dropdown(["MCQ", "True / False", "Fill in the Blanks", "Short Answer", "Mixed"], value="MCQ",
                                                label="Preferred question format")
                            p_goal = gr.Dropdown(["University Exams", "Competitive Exams", "Interview Preparation", "General Learning"],
                                                 value="University Exams", label="Learning goal")
                        with gr.Row():
                            p_expl = gr.Dropdown(["Short", "Detailed", "Step-by-step"], value="Short", label="Explanation style")
                            p_subj = gr.Textbox(label="Preferred subject", placeholder="e.g. Data Structures", max_lines=1)
                        save_btn = gr.Button("Save profile", variant="primary")
                        save_msg = gr.HTML()

                        gr.HTML('<div class="qg-card"><h3>AI providers</h3><p>Configured through environment variables — keys are never shown here.</p></div>')
                        prov_status = gr.HTML(provider_status_html())
                        with gr.Row():
                            test_llm = gr.Button("Test LLM connection")
                            test_gemini = gr.Button("Test Gemini connection")
                        test_msg = gr.HTML()

                        gr.HTML('<div class="qg-card"><h3>Session</h3><p>Clears your uploaded material, quizzes, results and chat from this session.</p></div>')
                        reset_btn = gr.Button("Reset session data", variant="stop")
                        reset_msg = gr.HTML()

        # ---------------- wiring ----------------
        keys = [k for k, _, _ in PAGES]

        def go(page: str, session_id):
            sess = store.get(session_id)
            w, s, r = render_dashboard(sess)
            nav = [gr.update(elem_classes=["qg-nav"] + (["qg-nav-active"] if k == page else [])) for k in keys]
            vis = [gr.update(visible=(k == page)) for k in keys]
            return [sess.session_id, topbar_html(page, sess.profile.name), w, s, r, *nav, *vis]

        outputs = [sid, topbar, welcome, stats, recent,
                   *[nav_buttons[k] for k in keys], *[pages[k] for k in keys]]
        nav_events = {k: nav_buttons[k].click(lambda s, k=k: go(k, s), inputs=sid, outputs=outputs, api_name=f"nav_{k}")
                      for k in keys}
        quick = {"generate": qa_gen, "material": qa_up, "coding": qa_code, "analytics": qa_stats, "assistant": qa_chat}
        opened = {}  # page -> the navigation events (sidebar button and dashboard shortcut) that open it
        for target, btn in quick.items():
            opened[target] = [btn.click(lambda s, t=target: go(t, s), inputs=sid, outputs=outputs, api_name=False)]
        demo.load(lambda s: go("dashboard", s), inputs=sid, outputs=outputs)
        quiz = wire_quiz(sid, quiz_ctl, gen_form, practice)

        def after_generate(ok, session_id):
            """Open the quiz page after a successful generation; otherwise stay on the form (status shows why)."""
            if ok:
                return go("practice", session_id)
            return [session_id] + [gr.update() for _ in outputs[1:]]

        quiz.generate.then(after_generate, [gen_form.flag, sid], outputs, api_name=False)
        coding_wired = wire_coding(sid, coding_ctl, coding, view_outputs(practice))
        coding_wired.quiz_event.then(after_generate, [coding.q_flag, sid], outputs, api_name=False)
        for trigger in (nav_buttons["coding"], qa_code):  # show the current workspace and performance when the page opens
            trigger.click(coding_wired.refresh[0], inputs=sid, outputs=coding_wired.refresh[1], api_name=False)
        for trigger in (nav_buttons["generate"], qa_gen):  # refresh material choices when the form opens
            trigger.click(quiz.refresh_form[0], inputs=sid, outputs=quiz.refresh_form[1], api_name=False)
        for trigger in (nav_buttons["practice"],):
            trigger.click(quiz.refresh_view[0], inputs=sid, outputs=quiz.refresh_view[1], api_name=False)
        for trigger in (nav_buttons["material"], qa_up):  # show current documents/syllabus when the page opens
            trigger.click(material_refresh, inputs=sid, outputs=material_outputs, api_name=False)
        # analytics and the assistant refresh after navigation, so they read the session id that navigation just confirmed
        for page, wired in (("analytics", wire_analytics(sid, analytics_ctl, analytics)),
                            ("assistant", wire_assistant(sid, assistant_ctl, chat))):
            fn, inputs, outs = wired.refresh
            for event in (nav_events[page], *opened[page]):
                event.then(fn, inputs=inputs, outputs=outs, api_name=False, show_progress="minimal")

        def save_profile(session_id, name, level, lang, diff, fmt, goal, expl, subj):
            sess = store.get(session_id)
            try:
                sess.profile = update_profile(sess.profile, name=name, level=level, language=lang, difficulty=diff,
                                              question_format=fmt, goal=goal, explanation_style=expl, subject=(subj or "").strip())
            except ValueError as exc:
                return f'<div class="qg-banner">Could not save: {escape(str(exc))}</div>', gr.update()
            sess.indexes.pop("quiz_form_init", None)  # the quiz form picks up the new defaults next time it opens
            return '<div class="qg-banner ok">Profile saved for this session.</div>', topbar_html("settings", sess.profile.name)

        save_btn.click(save_profile, [sid, p_name, p_level, p_lang, p_diff, p_fmt, p_goal, p_expl, p_subj], [save_msg, topbar])

        def run_test(provider: str | None):
            ok, msg = check_connection(provider or settings.llm_provider)
            return f'<div class="qg-banner{" ok" if ok else ""}">{escape(msg)}</div>'

        test_llm.click(lambda: run_test(None), outputs=test_msg)
        test_gemini.click(lambda: run_test("gemini"), outputs=test_msg)

        def reset(session_id):
            sess = store.get(session_id)
            exporter.discard_exports(sess)
            assistant_ctl.assistant.clear(sess)  # also discards an answer that is still being written
            sess.reset_all()
            p = sess.profile  # show the defaults again, not the values that were just cleared
            return ('<div class="qg-banner ok">Session data cleared.</div>', topbar_html("settings", p.name), "", p.name, p.level,
                    p.language, p.difficulty, p.question_format, p.goal, p.explanation_style, p.subject)

        reset_btn.click(reset, inputs=sid, outputs=[reset_msg, topbar, save_msg, p_name, p_level, p_lang, p_diff, p_fmt, p_goal,
                                                    p_expl, p_subj])

    return demo

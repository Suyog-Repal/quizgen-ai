"""AI Study Assistant page: chat window, suggestion cards, follow-up chips, answer settings and source citations."""
from __future__ import annotations

import logging
import re
import time
import uuid
from html import escape
from types import SimpleNamespace

import gradio as gr

from backend import chat_context as cc
from backend.assistant import MAX_MESSAGE_CHARS, AssistantError, StudyAssistant, followup_prompts, starter_prompts
from backend.chat_safety import safe_markdown
from backend.rag_pipeline import RAGPipeline
from backend.session_manager import SessionData, store as session_store
from config import settings
from frontend.quiz_ui import QuizController, banner
from models.chat_models import ChatMessage, ChatOptions

log = logging.getLogger(__name__)

N_SUGGESTIONS, N_FOLLOWUPS = 4, 3
PENDING_STALE_S = 180
KNOWLEDGE_CHOICES = [("Auto: use my material when relevant", "auto"), ("My study material only", "material"),
                     ("General knowledge (ignore material)", "general")]
BADGES = {
    "material": "🟢 **From your study material**",
    "partial": "🟡 **Partly from your material**, partly general knowledge",
    "unverified": "🟠 **Not source-verified**",
    "not_found": "🔴 **Not found in your material**",
    "general": "⚪ **General knowledge** · not taken from your uploaded material",
    "record": "🔵 **Based on your quiz / coding record**",
}
VIEW_KEYS = (["welcome", "sugg_row", *[f"s{i}" for i in range(N_SUGGESTIONS)], "chat", "status", "follow_row",
              *[f"f{i}" for i in range(N_FOLLOWUPS)], "box", "send", "sources"])
LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "\\[", "right": "\\]", "display": True},
         {"left": "\\(", "right": "\\)", "display": False}]


def _md(text: str) -> str:
    """Plain data (file names, topics) shown inside Markdown. Square brackets become entities: a backslash before them would be
    read by the page's maths renderer as the start of a formula."""
    escaped = re.sub(r"([\\`*_<>#|~$])", r"\\\1", " ".join(str(text).split()))
    return escaped.replace("[", "&#91;").replace("]", "&#93;")


def _page(s) -> str:
    if not s.page:
        return ""
    return f"p.{s.page}" + (f"–{s.page_end}" if s.page_end and s.page_end != s.page else "")


def message_markdown(m: ChatMessage) -> str:
    if m.role == "user":
        return safe_markdown(m.content)
    parts = []
    badge = BADGES.get(m.grounding)
    if badge:
        parts.append(badge)
    parts.append(m.content)
    if m.sources:
        lines = ["📄 **Sources**"]
        for s in m.sources:
            meta = " · ".join(_md(x) for x in (s.file_name, _page(s), s.unit, s.topic) if x)
            flag = " ⚠️ *check this one*" if s.check == "weak" else ""
            lines.append(f"- **[{s.label}]** {meta}{flag}")
        parts.append("\n".join(lines))
    parts += [f"> ℹ️ {_md(n)}" for n in m.notices]
    if m.provider:
        parts.append(f"<sub>{escape(m.provider)} · {escape(m.model)}</sub>")
    return "\n\n".join(parts)


def sources_html(history: list[ChatMessage]) -> str:
    head = '<div class="qg-card qg-sources"><h3>Sources</h3>'
    last = next((m for m in reversed(history) if m.role == "assistant"), None)
    if last is None:
        return head + "<p>Passages cited by an answer appear here with their document, page, unit and topic.</p></div>"
    if not last.sources:
        why = {"general": "The latest answer is general knowledge: no passage from your material is cited.",
               "not_found": "Your material does not cover the latest question.",
               "record": "The latest answer is based on your quiz or coding record; no passage is cited.",
               "unverified": "The latest answer cites no passage, so it is not verified against your material."}.get(
                   last.grounding, "The latest reply has no sources.")
        return head + f"<p>{why}</p></div>"
    cards = []
    for s in last.sources:
        meta = " · ".join(escape(x) for x in (_page(s), s.unit, s.topic) if x)
        check = {"match": '<em class="qg-check-ok">✓ wording matches the passage</em>',
                 "weak": '<em class="qg-check-weak">⚠ wording does not clearly match: read it</em>',
                 "unchecked": '<em class="qg-check-none">not wording-checked</em>'}.get(s.check, "")
        cards.append(f'<details class="qg-source"><summary><b>[{s.label}] {escape(s.file_name)}</b><span>{meta}</span>{check}</summary>'
                     f"<p>{escape(s.excerpt)}{'…' if len(s.excerpt) >= 600 else ''}</p></details>")
    return head + "<p>Cited by the latest answer. Open one to check the passage.</p>" + "".join(cards) + "</div>"


def welcome_html(sess: SessionData) -> str:
    n_docs = len(sess.documents)
    have = (f"{n_docs} document{'s' if n_docs != 1 else ''} loaded" if n_docs else
            ("syllabus added" if sess.syllabus else "no study material yet, so answers use general knowledge"))
    return ('<div class="qg-card qg-chat-welcome"><div class="qg-chat-orb">🤖</div>'
            f"<h3>Hi {escape(sess.profile.name)}, what are we learning today?</h3>"
            "<p>Ask me to explain a topic, summarise your notes, go through your quiz mistakes or coach you on a coding problem.</p>"
            f'<div class="qg-chat-meta"><span class="qg-pill">{escape(sess.profile.level)}</span>'
            f'<span class="qg-pill">{escape(sess.profile.explanation_style)} explanations</span>'
            f'<span class="qg-pill">{escape(sess.profile.language)}</span><span class="qg-pill">{have}</span></div></div>')


class AssistantController:
    def __init__(self, assistant: StudyAssistant):
        self.assistant = assistant
        self.rag: RAGPipeline = assistant.rag

    # ------------------------------------------------------------------ view
    def view(self, sess: SessionData, status: str = "", box=None, pending: str = "") -> tuple:
        history = list(sess.chat_history)
        messages = [{"role": m.role, "content": message_markdown(m)} for m in history]
        if pending:
            messages += [{"role": "user", "content": safe_markdown(pending)},
                         {"role": "assistant", "content": '<span class="qg-typing">⏳ Thinking… searching your material and writing an answer</span>'}]
        empty = not messages
        d = {"welcome": gr.update(visible=empty, value=welcome_html(sess) if empty else ""),
             "sugg_row": gr.update(visible=empty), "chat": gr.update(value=messages, visible=not empty), "status": status,
             "sources": sources_html(history)}
        prompts = starter_prompts(sess, self.rag) if empty else []
        sess.indexes["chat_suggestions"] = [p for _, p in prompts]
        for i in range(N_SUGGESTIONS):
            d[f"s{i}"] = gr.update(value=prompts[i][0], visible=True) if i < len(prompts) else gr.update(visible=False)
        last = history[-1] if history and not pending else None
        follow = followup_prompts(last) if last else []
        sess.indexes["chat_followups"] = follow
        d["follow_row"] = gr.update(visible=bool(follow))
        for i in range(N_FOLLOWUPS):
            d[f"f{i}"] = gr.update(value=follow[i], visible=True) if i < len(follow) else gr.update(visible=False)
        busy = bool(pending)
        d["box"] = gr.update(interactive=not busy, value="" if busy else box) if (busy or box is not None) else gr.update(interactive=True)
        d["send"] = gr.update(interactive=not busy, value="Sending…" if busy else "Send ➤")
        return tuple(d[k] for k in VIEW_KEYS)

    def options_refresh(self, sess: SessionData, doc_id: str = "", unit: str = "", topic: str = "", focus: str = "auto",
                        provider: str = "") -> tuple:
        providers = QuizController._providers()
        valid = [v for _, v in providers]
        docs = [("All material", "")] + self.rag.scope_options(sess)["materials"]
        doc_id = doc_id if doc_id in [v for _, v in docs] else ""
        units = [("All units", "")] + [(u, u) for u in self.rag.units_for(sess, doc_id)]
        unit = unit if unit in [v for _, v in units] else ""
        topics = [("All topics", "")] + [(t, t) for t in self.rag.topics_for(sess, doc_id, unit)]
        focuses = cc.focus_choices(sess)
        default = provider if provider in valid else (settings.llm_provider if settings.llm_provider in valid else valid[0])
        return (gr.update(choices=providers, value=default), gr.update(choices=docs, value=doc_id),
                gr.update(choices=units, value=unit), gr.update(choices=topics, value=topic if topic in [v for _, v in topics] else ""),
                gr.update(choices=focuses, value=focus if focus in [v for _, v in focuses] else "auto"))

    def open_page(self, sid, provider="", doc_id="", unit="", topic="", focus="auto"):
        sess = session_store.get(sid)
        waiting = sess.indexes.get("chat_pending")  # coming back while an answer is still being written
        return (sess.session_id, *self.view(sess, pending=waiting["text"] if waiting else ""),
                *self.options_refresh(sess, doc_id, unit, topic, focus, provider))

    def units_update(self, sid, doc_id):
        sess = session_store.get(sid)
        return (gr.update(choices=[("All units", "")] + [(u, u) for u in self.rag.units_for(sess, doc_id or "")], value=""),
                gr.update(choices=[("All topics", "")] + [(t, t) for t in self.rag.topics_for(sess, doc_id or "")], value=""))

    def topics_update(self, sid, doc_id, unit):
        sess = session_store.get(sid)
        return gr.update(choices=[("All topics", "")] + [(t, t) for t in self.rag.topics_for(sess, doc_id or "", unit or "")], value="")

    # ------------------------------------------------------------------ sending (two steps so the loading state shows at once)
    def begin(self, sid, message):
        sess = session_store.get(sid)
        message = (message or "").strip()
        pending = sess.indexes.get("chat_pending")
        if pending and time.time() - pending["since"] < PENDING_STALE_S:  # a second click while an answer is on its way
            return (sess.session_id, *self.view(sess, pending=pending["text"]))
        if not message:
            return (sess.session_id, *self.view(sess, status=banner("Type a question first.")))
        if len(message) > MAX_MESSAGE_CHARS:
            return (sess.session_id, *self.view(sess, box=message, status=banner(
                f"That message is too long ({len(message)} characters; the limit is {MAX_MESSAGE_CHARS}).")))
        sess.indexes["chat_pending"] = {"id": uuid.uuid4().hex, "text": message, "since": time.time(), "running": False}
        return (sess.session_id, *self.view(sess, pending=message))

    def begin_suggestion(self, sid, index: int):
        return self._begin_stored(sid, "chat_suggestions", index)

    def begin_followup(self, sid, index: int):
        return self._begin_stored(sid, "chat_followups", index)

    def _begin_stored(self, sid, key: str, index: int):
        sess = session_store.get(sid)
        prompts = sess.indexes.get(key) or []
        if index >= len(prompts):
            return (sess.session_id, *self.view(sess))
        return self.begin(sess.session_id, prompts[index])

    def respond(self, sid, provider="", knowledge="auto", doc_id="", unit="", topic="", focus="auto"):
        sess = session_store.get(sid)
        pending = sess.indexes.get("chat_pending")
        if not pending or pending["running"]:  # nothing queued (empty input, cleared chat) or already being answered
            return self.view(sess, pending=pending["text"]) if pending else self._unchanged()
        pending["running"] = True
        status, box = "", None
        try:
            options = ChatOptions(provider=provider or "", knowledge=knowledge or "auto", doc_id=doc_id or "", unit=unit or "",
                                  topic=topic or "", focus=focus or "auto")
            self.assistant.ask(sess, pending["text"], options)
        except AssistantError as exc:
            status, box = banner(escape(exc.user_message) + " Your message is still in the box so you can try again."), pending["text"]
        except Exception:  # noqa: BLE001 - the chat must never be left stuck on "thinking"
            log.exception("Assistant failed")
            status, box = banner("Something went wrong while answering. Please try again."), pending["text"]
        current = sess.indexes.get("chat_pending")
        if current is pending:
            sess.indexes.pop("chat_pending", None)
        else:  # the conversation was cleared (and possibly a new message sent) while this one was being answered
            return self.view(sess, pending=current["text"]) if current else self.view(sess)
        return self.view(sess, status=status, box=box)

    @staticmethod
    def _unchanged() -> tuple:
        return tuple(gr.update() for _ in VIEW_KEYS)

    def clear(self, sid):
        sess = session_store.get(sid)
        self.assistant.clear(sess)
        return (sess.session_id, *self.view(sess, box="", status=banner("Conversation cleared.", True)))


# ---------------------------------------------------------------------- builders
def build_assistant_page(sid: gr.State, ctl: AssistantController) -> SimpleNamespace:
    a = SimpleNamespace()
    v: dict = {}
    providers = QuizController._providers()
    with gr.Row(equal_height=False, elem_id="qg-chat-layout"):
        with gr.Column(scale=7, min_width=440, elem_classes=["qg-chat-main"]):
            v["welcome"] = gr.HTML()
            with gr.Row(elem_classes=["qg-suggestions"]) as v["sugg_row"]:
                for i in range(N_SUGGESTIONS):
                    v[f"s{i}"] = gr.Button(f"Suggestion {i + 1}", elem_classes=["qg-suggestion"], min_width=190, visible=False)
            v["chat"] = gr.Chatbot(value=[], elem_id="qg-chat", show_label=False, height=520, visible=False, sanitize_html=True,
                                   allow_tags=False, latex_delimiters=LATEX, buttons=["copy"], layout="bubble",
                                   allow_file_downloads=False)
            v["status"] = gr.HTML()
            with gr.Row(elem_classes=["qg-followups"], visible=False) as v["follow_row"]:
                for i in range(N_FOLLOWUPS):
                    v[f"f{i}"] = gr.Button(f"Follow-up {i + 1}", elem_classes=["qg-followup"], size="sm", min_width=150, visible=False)
            with gr.Row(equal_height=True, elem_classes=["qg-composer"]):
                v["box"] = gr.Textbox(show_label=False, placeholder="Ask about your notes, a quiz question or your code…  (Shift+Enter for a new line)",
                                      lines=1, max_lines=8, scale=8, container=False, elem_id="qg-chat-input")
                v["send"] = gr.Button("Send ➤", variant="primary", scale=0, min_width=110)
                a.clear = gr.Button("🗑 Clear chat", scale=0, min_width=120)
        with gr.Column(scale=3, min_width=270, elem_classes=["qg-chat-side"]):
            gr.HTML('<div class="qg-card"><h3>Answer settings</h3><p>Explanations follow your learner profile (Settings).</p></div>')
            a.provider = gr.Dropdown(label="AI provider", choices=providers, value=providers[0][1])
            a.knowledge = gr.Dropdown(label="Knowledge source", choices=KNOWLEDGE_CHOICES, value="auto")
            a.focus = gr.Dropdown(label="Quiz / code context", choices=[("Auto-detect from my message", "auto"),
                                  ("No quiz or code context", "none")], value="auto")
            with gr.Accordion("Search scope: document, unit, topic", open=False):
                a.doc = gr.Dropdown(label="Document", choices=[("All material", "")], value="")
                a.unit = gr.Dropdown(label="Unit", choices=[("All units", "")], value="")
                a.topic = gr.Dropdown(label="Topic", choices=[("All topics", "")], value="")
            v["sources"] = gr.HTML(sources_html([]))
    a.view = v
    a.outputs = [v[k] for k in VIEW_KEYS]
    return a


def wire_assistant(sid: gr.State, ctl: AssistantController, a: SimpleNamespace) -> SimpleNamespace:
    v, out = a.view, a.outputs
    options = [a.provider, a.knowledge, a.doc, a.unit, a.topic, a.focus]

    def respond(session_id, provider, knowledge, doc, unit, topic, focus):
        return ctl.respond(session_id, provider, knowledge, doc, unit, topic, focus)

    def then_answer(event, api_name=False):
        event.then(respond, [sid, *options], out, api_name=api_name, show_progress="hidden")

    then_answer(v["send"].click(ctl.begin, [sid, v["box"]], [sid, *out], api_name="chat_begin", show_progress="hidden"),
                api_name="chat_respond")
    then_answer(v["box"].submit(ctl.begin, [sid, v["box"]], [sid, *out], api_name=False, show_progress="hidden"))
    for i in range(N_SUGGESTIONS):
        then_answer(v[f"s{i}"].click(lambda s, i=i: ctl.begin_suggestion(s, i), sid, [sid, *out], api_name=f"chat_suggestion_{i}",
                                     show_progress="hidden"))
    for i in range(N_FOLLOWUPS):
        then_answer(v[f"f{i}"].click(lambda s, i=i: ctl.begin_followup(s, i), sid, [sid, *out], api_name=f"chat_followup_{i}",
                                     show_progress="hidden"))
    a.clear.click(ctl.clear, sid, [sid, *out], api_name="chat_clear", show_progress="hidden")
    # the chat window's own bin icon must clear the server-side history too, not just what is on screen
    v["chat"].clear(ctl.clear, sid, [sid, *out], api_name=False, show_progress="hidden")
    a.doc.input(ctl.units_update, [sid, a.doc], [a.unit, a.topic], api_name="chat_units", show_progress="hidden")
    a.unit.input(ctl.topics_update, [sid, a.doc, a.unit], a.topic, api_name="chat_topics", show_progress="hidden")
    refresh_in = [sid, a.provider, a.doc, a.unit, a.topic, a.focus]
    refresh_out = [sid, *out, a.provider, a.doc, a.unit, a.topic, a.focus]
    return SimpleNamespace(refresh=(ctl.open_page, refresh_in, refresh_out))

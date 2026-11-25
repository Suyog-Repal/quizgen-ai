"""Phase 9 UI layer: the chat controller, rendering, session isolation, reset, and the real Gradio server over HTTP."""
import dataclasses
import json

import pytest

from analytics_helpers import WRONG, take_quiz
from backend.assistant import StudyAssistant
from backend.rag_pipeline import RAGPipeline
from backend.session_manager import store as session_store
from config import load_settings
from conftest import HashEmbedder, SAMPLE_PAGES, make_pdf
from frontend.assistant_ui import VIEW_KEYS, AssistantController, message_markdown, sources_html
from models.chat_models import ChatMessage, ChatSource
from providers.base_provider import RateLimitError
from quiz_helpers import StubProvider

CFG = dataclasses.replace(load_settings(), groq_api_key="gsk_TESTKEYTESTKEYTESTKEY123", gemini_api_key="g-test-secret-123456")
ANSWER = "GROUNDING: material\n\nBinary search halves the range [S1]."


def v(view):
    return dict(zip(VIEW_KEYS, view))


def make(outputs=(ANSWER,), upload=True):
    rag = RAGPipeline(embedder_factory=HashEmbedder, cfg=CFG)
    stub = StubProvider(list(outputs))
    ctl = AssistantController(StudyAssistant(rag, lambda n: stub, CFG, sleep=lambda s: None))
    sid = session_store.create()
    if upload:
        rag.add_pdfs(session_store.get(sid), [("algorithms.pdf", make_pdf(SAMPLE_PAGES))])
    return ctl, sid, stub


def say(ctl, sid, text, **kw):
    ctl.begin(sid, text)
    return v(ctl.respond(sid, **kw))


def test_empty_state_shows_welcome_and_four_suggestion_cards():
    ctl, sid, _ = make(upload=False)
    out = v(ctl.open_page(sid)[1:1 + len(VIEW_KEYS)])
    assert out["welcome"]["visible"] and "what are we learning today" in out["welcome"]["value"] and out["chat"]["visible"] is False
    assert all(out[f"s{i}"]["visible"] and out[f"s{i}"]["value"] for i in range(4)) and out["follow_row"]["visible"] is False
    assert "Passages cited by an answer appear here" in out["sources"]


def test_begin_shows_message_and_loading_then_respond_shows_answer_and_sources():
    ctl, sid, _ = make()
    first = v(ctl.begin(sid, "How does binary search work?")[1:])
    chat = first["chat"]["value"]
    assert [m["role"] for m in chat] == ["user", "assistant"] and "Thinking" in chat[1]["content"]
    assert first["send"]["interactive"] is False and first["box"]["value"] == "" and first["welcome"]["visible"] is False
    out = v(ctl.respond(sid))
    chat = out["chat"]["value"]
    assert len(chat) == 2 and "From your study material" in chat[1]["content"] and "algorithms.pdf" in chat[1]["content"]
    assert "p.1" in chat[1]["content"] and "Binary Search" in chat[1]["content"] and "Thinking" not in chat[1]["content"]
    assert "[S1] algorithms.pdf" in out["sources"] and "p.1" in out["sources"] and out["send"]["interactive"]
    assert out["follow_row"]["visible"] and out["f0"]["value"] == "Make it simpler"


def test_suggestion_and_follow_up_buttons_send_their_prompt():
    ctl, sid, stub = make()
    view = v(ctl.open_page(sid)[1:1 + len(VIEW_KEYS)])
    assert "Summarise" in view["s0"]["value"]
    ctl.begin_suggestion(sid, 0)
    ctl.respond(sid)
    assert "Summarise the topic Binary Search" in stub.calls[-1]["prompt"]
    ctl.begin_followup(sid, 0)
    ctl.respond(sid)
    history = session_store.get(sid).chat_history
    assert [m.content for m in history if m.role == "user"][-1] == "Make it simpler" and len(history) == 4
    ctl.begin_suggestion(sid, 99)
    assert len(history) == 4


def test_double_send_is_ignored_while_answering():
    ctl, sid, stub = make()
    ctl.begin(sid, "first question about binary search")
    again = v(ctl.begin(sid, "second")[1:])
    assert "first question" in again["chat"]["value"][0]["content"]
    ctl.respond(sid)
    ctl.respond(sid)                                                    # nothing pending: no second model call
    assert len(stub.calls) == 1


def test_error_keeps_the_message_for_retry_and_stores_nothing():
    ctl, sid, stub = make([RateLimitError("429")])
    out = say(ctl, sid, "binary search?")
    assert "rate limit" in out["status"] and out["box"]["value"] == "binary search?" and out["send"]["interactive"]
    assert session_store.get(sid).chat_history == [] and "chat_pending" not in session_store.get(sid).indexes
    stub.outputs = [ANSWER]
    assert len(say(ctl, sid, "binary search?")["chat"]["value"]) == 2


def test_unexpected_failure_never_leaves_the_chat_stuck():
    ctl, sid, _ = make([RuntimeError("boom secret trace")])
    out = say(ctl, sid, "binary search?")
    assert "Something went wrong" in out["status"] and "boom" not in out["status"] and out["send"]["interactive"]


def test_clear_conversation_resets_everything_visible():
    ctl, sid, _ = make()
    say(ctl, sid, "binary search?")
    out = v(ctl.clear(sid)[1:])
    assert session_store.get(sid).chat_history == [] and out["chat"]["value"] == [] and out["welcome"]["visible"]
    assert "Conversation cleared" in out["status"] and "Passages cited by an answer" in out["sources"] and not out["follow_row"]["visible"]
    assert session_store.get(sid).documents                              # clearing chat keeps the study material


def test_clear_during_an_answer_discards_it():
    ctl, sid, stub = make()
    original = stub.generate

    def slow(*a, **k):
        ctl.clear(sid)
        return original(*a, **k)

    stub.generate = slow
    out = say(ctl, sid, "binary search?")
    assert session_store.get(sid).chat_history == [] and out["chat"]["value"] == []


def test_two_students_never_see_each_other():
    ctl, a, stub = make()
    b = session_store.create()
    say(ctl, a, "my private note: pineapple binary search")
    other = v(ctl.open_page(b)[1:1 + len(VIEW_KEYS)])
    assert other["chat"]["value"] == [] and "algorithms.pdf" not in json.dumps(other, default=str)
    stub.outputs = ["GROUNDING: general\n\nok"]
    say(ctl, b, "recursion")
    assert "pineapple" not in stub.calls[-1]["prompt"] and "algorithms.pdf" not in stub.calls[-1]["prompt"]


def test_selectors_follow_the_session_and_reset_stale_values():
    ctl, sid, _ = make()
    take_quiz(session_store.get(sid), [("Arrays", "Easy", WRONG)])
    doc_id = next(iter(session_store.get(sid).documents))
    provider, doc, unit, topic, focus = ctl.options_refresh(session_store.get(sid), doc_id, "Unit 2: Sorting", "Quick Sort", "auto")
    assert doc["value"] == doc_id and unit["value"] == "Unit 2: Sorting" and topic["value"] == "Quick Sort"
    assert any(val.startswith("q:") for _, val in focus["choices"]) and {val for _, val in provider["choices"]} == {"groq", "gemini"}
    stale = ctl.options_refresh(session_store.get(sid), "gone", "Unit 9", "x", "q:gone:q1")
    assert [u["value"] for u in stale[1:]] == ["", "", "", "auto"]


def test_rendering_escapes_untrusted_names_and_labels_every_answer():
    src = ChatSource(label="S1", chunk_id="c", file_name="<img src=x>_[a](http://e).pdf", page=2, unit="U", topic="T", excerpt="<script>x</script>")
    msg = ChatMessage(role="assistant", content="Answer [S1].", grounding="general", sources=[src], notices=["note"], provider="groq", model="m")
    md = message_markdown(msg)
    assert "General knowledge" in md and "\\<img" in md and "&#91;a&#93;(http" in md and "**[S1]**" in md and "\\[S1" not in md
    panel = sources_html([msg])
    assert "<img" not in panel and "<script>" not in panel and "&lt;script&gt;" in panel
    assert "<img" not in message_markdown(ChatMessage(role="user", content="<img src=x onerror=1>"))


def test_returning_to_the_page_mid_answer_keeps_the_loading_state():
    ctl, sid, _ = make()
    ctl.begin(sid, "binary search?")
    out = v(ctl.open_page(sid)[1:1 + len(VIEW_KEYS)])
    assert "Thinking" in out["chat"]["value"][-1]["content"] and out["send"]["interactive"] is False
    assert len(v(ctl.respond(sid))["chat"]["value"]) == 2


def test_session_reset_mid_answer_leaves_a_clean_chat():
    ctl, sid, stub = make()
    original = stub.generate

    def slow(*a, **k):
        session_store.get(sid).reset_all()
        return original(*a, **k)

    stub.generate = slow
    out = say(ctl, sid, "binary search?")
    assert session_store.get(sid).chat_history == [] and out["chat"]["value"] == [] and out["welcome"]["visible"]


# ====================================================================== the real server
def test_http_chat_flow_with_sources_isolation_reset_and_analytics(tmp_path):
    """Drive the running Gradio app like two browsers: chat over uploaded material, follow up, reset, export."""
    import app as app_module
    from frontend.layout import build_app
    from gradio_client import Client, handle_file

    rag = RAGPipeline(embedder_factory=HashEmbedder, cfg=CFG)
    stub = StubProvider([ANSWER])
    demo = build_app(rag, assistant=StudyAssistant(rag, lambda n: stub, CFG))
    _, url, _ = demo.launch(server_port=7913, prevent_thread_lock=True, quiet=True, theme=app_module.THEME, css=app_module.CSS)
    pdf = tmp_path / "http_flow_notes.pdf"
    pdf.write_bytes(make_pdf(SAMPLE_PAGES))
    try:
        c = Client(url, verbose=False, download_files=str(tmp_path / "dl"))
        names = set(c.view_api(return_format="dict")["named_endpoints"])
        for ep in ("/chat_begin", "/chat_respond", "/chat_clear", "/chat_units", "/chat_topics", "/chat_suggestion_0",
                   "/chat_followup_0", "/analytics_refresh", "/export_quiz", "/export_coding", "/export_topics", "/export_pdf",
                   "/nav_analytics", "/nav_assistant"):
            assert ep in names, ep
        c.predict(api_name="/nav_assistant")
        c.predict([handle_file(str(pdf))], api_name="/material_upload")
        pending = json.dumps(c.predict("How does binary search work?", api_name="/chat_begin"), default=str)
        assert "Thinking" in pending
        answer = json.dumps(c.predict("groq", "auto", "", "", "", "auto", api_name="/chat_respond"), default=str, ensure_ascii=False)
        assert "From your study material" in answer and "http_flow_notes.pdf" in answer and "p.1" in answer
        assert CFG.groq_api_key not in answer and "You are the QuizGen AI Study Assistant" not in answer
        other = Client(url, verbose=False)
        other.predict(api_name="/nav_assistant")
        assert "http_flow_notes.pdf" not in json.dumps(other.predict(api_name="/chat_clear"), default=str)
        assert "Conversation cleared" in json.dumps(c.predict(api_name="/chat_clear"), default=str)

        # analytics + export through the server, using a quiz recorded in the first browser's session
        mine, = [s for s in session_store._sessions.values()  # the first browser's server-side session
                 if any(d.file_name == "http_flow_notes.pdf" for d in s.documents.values())]
        take_quiz(mine, [("Arrays", "Easy", WRONG)], title="Server quiz")
        refreshed = json.dumps(c.predict(api_name="/analytics_refresh"), default=str)
        assert "Original quizzes" in refreshed and "Server quiz" in refreshed
        file, message = c.predict(api_name="/export_quiz")
        path = file["value"] if isinstance(file, dict) else file
        assert "ready" in message and "Server quiz" in open(path, encoding="utf-8-sig").read()
        file, message = c.predict(api_name="/export_pdf")
        path = file["value"] if isinstance(file, dict) else file
        assert open(path, "rb").read(5) == b"%PDF-"
        assert "No quiz history yet" in other.predict(api_name="/export_quiz")[1]
    finally:
        demo.close()

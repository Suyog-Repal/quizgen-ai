"""'My Study Material' page: PDF upload, syllabus editor, and a retrieval explorer."""
from __future__ import annotations

import os
import tempfile
from html import escape
from pathlib import Path

import gradio as gr

from backend.rag_pipeline import RAGPipeline
from backend.retriever import Scope
from backend.session_manager import store as session_store
from backend.syllabus_processor import SyllabusError, build_unit, upsert_unit
from frontend.dashboard import empty_state
from providers.base_provider import ProviderError

DOC_HEADERS = ["Document", "Pages", "Size", "Chunks", "Units found", "Index"]
SYL_HEADERS = ["Subject", "Unit", "Topics", "Subtopics"]


def banner(msg: str, ok: bool = False) -> str:
    return f'<div class="qg-banner{" ok" if ok else ""}">{msg}</div>'


def discard_upload(path: str) -> None:
    """Delete the web server's temporary copy of an upload once it has been read. Other files are never touched."""
    root = Path(os.getenv("GRADIO_TEMP_DIR") or Path(tempfile.gettempdir()) / "gradio").resolve()
    target = Path(path).resolve()
    if root in target.parents:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass  # the periodic cache purge removes it later


def _size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


class MaterialController:
    """UI-facing logic with no Gradio dependency in its methods, so it is directly testable."""

    def __init__(self, pipeline: RAGPipeline):
        self.rag = pipeline

    # ---- view model ----
    def view(self, sess):
        docs = [[d.file_name, d.page_count, _size(d.size_bytes), len(d.chunks), len(d.units),
                 {"indexed": "✅ Indexed", "failed": "⚠️ Failed", "pending": "⏳ Pending"}[d.index_status]]
                for d in sess.documents.values()]
        doc_choices = [(d.file_name, i) for i, d in sess.documents.items()]
        syl = [[u.subject, u.label, ", ".join(u.topics), ", ".join(u.subtopics)] for u in sess.syllabus]
        unit_choices = [(f"{u.subject} – {u.label}", f"{u.subject}|{u.number}") for u in sess.syllabus]
        mats = [("All material", "")] + self.rag.scope_options(sess)["materials"]
        return (docs, gr.update(choices=doc_choices, value=None), syl, gr.update(choices=unit_choices, value=None),
                gr.update(choices=mats, value=""), gr.update(choices=[("All units", "")], value=""),
                gr.update(choices=[("All topics", "")], value=""))

    # ---- PDF handlers ----
    def upload(self, sid, paths, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        if not paths:
            return (banner("Choose one or more PDF files first."), *self.view(sess))
        files, rejected = [], []
        for p in paths:
            name = os.path.basename(p)
            if not name.lower().endswith(".pdf"):
                rejected.append(f"{escape(name)}: only PDF files are supported.")
                continue
            try:
                with open(p, "rb") as fh:
                    files.append((name, fh.read()))
            except OSError:
                rejected.append(f"{escape(name)}: the uploaded file could not be read. Please upload it again.")
                continue
            discard_upload(p)
        results = self.rag.add_pdfs(sess, files, progress)
        lines = [f"{'✅' if r.ok else '❌'} {escape(r.message)}" for r in results] + [f"❌ {m}" for m in rejected]
        all_ok = all(r.ok for r in results) and not rejected and all(
            sess.documents[r.doc_id].index_status == "indexed" for r in results if r.ok and r.doc_id in sess.documents)
        return (banner("<br>".join(lines), all_ok), *self.view(sess))

    def retry(self, sid, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        ok, total = self.rag.retry_failed(sess, progress)
        synced = True
        if sess.syllabus and sess.indexes.get("syllabus_error"):
            synced = self.rag.index_syllabus(sess, progress)
        if total == 0 and synced:
            msg, good = "Everything is already indexed.", True
        elif ok == total and synced:
            msg, good = f"Indexed {ok} document(s).", True
        else:
            err = next((d.index_error for d in sess.documents.values() if d.index_error), "") or sess.indexes.get("syllabus_error", "")
            msg, good = f"Indexing is still failing: {escape(err)}", False
        return (banner(msg, good), *self.view(sess))

    def remove_doc(self, sid, doc_id):
        sess = session_store.get(sid)
        if not doc_id or not self.rag.remove_document(sess, doc_id):
            return (banner("Select a document to remove."), *self.view(sess))
        return (banner("Document and its indexed chunks were removed.", True), *self.view(sess))

    # ---- syllabus handlers ----
    def add_unit(self, sid, subject, number, title, topics, subtopics, instructions, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        try:
            unit = build_unit(subject, number, title, topics, subtopics, instructions)
        except SyllabusError as exc:
            return (banner(escape(str(exc))), *self.view(sess))
        replaced = upsert_unit(sess.syllabus, unit)
        indexed = self.rag.index_syllabus(sess, progress)
        msg = f"{unit.subject} – {unit.label} {'updated' if replaced else 'added'} ({len(unit.topics)} topics)."
        if not indexed:
            return (banner(msg + f" Saved, but not yet searchable: {escape(sess.indexes.get('syllabus_error', ''))} Use “Retry indexing”."),
                    *self.view(sess))
        return (banner(msg + " Indexed for retrieval.", True), *self.view(sess))

    def remove_unit(self, sid, key, progress=lambda f, d="": None):
        sess = session_store.get(sid)
        if not key:
            return (banner("Select a unit to remove."), *self.view(sess))
        subject, num = key.rsplit("|", 1)
        sess.syllabus[:] = [u for u in sess.syllabus if not (u.subject == subject and str(u.number) == num)]
        self.rag.index_syllabus(sess, progress)
        return (banner("Unit removed.", True), *self.view(sess))

    # ---- scope selectors + search ----
    def units_update(self, sid, material):
        sess = session_store.get(sid)
        units = self.rag.units_for(sess, material or "")
        return gr.update(choices=[("All units", "")] + [(u, u) for u in units], value=""), gr.update(choices=[("All topics", "")], value="")

    def topics_update(self, sid, material, unit):
        sess = session_store.get(sid)
        topics = self.rag.topics_for(sess, material or "", unit or "")
        return gr.update(choices=[("All topics", "")] + [(t, t) for t in topics], value="")

    def search(self, sid, query, material, unit, topic, top_k):
        sess = session_store.get(sid)
        if not (query or "").strip():
            return banner("Type a question or topic to search for.")
        if len(self.rag.store(sess)) == 0:
            return banner("Nothing is indexed yet. Upload a PDF or add a syllabus unit first.")
        try:
            results = self.rag.retrieve(sess, query, Scope(material or "", unit or "", topic or ""), int(top_k))
        except ProviderError as exc:
            return banner(escape(exc.user_message))
        except ValueError as exc:
            return banner(escape(str(exc)))
        if not results:
            return banner("No passages matched that scope.")
        cards = []
        for i, r in enumerate(results, 1):
            c = r.chunk
            page = f" · p.{c.page_start}" + (f"–{c.page_end}" if c.page_end != c.page_start else "") if c.page_start else ""
            meta = escape(f"{c.file_name}{page}" + (f" · {c.unit}" if c.unit else "") + (f" · {c.topic}" if c.topic else ""))
            excerpt = escape(c.text[:700]) + ("…" if len(c.text) > 700 else "")
            cards.append(f'<div class="qg-card" style="margin-bottom:12px"><div class="qg-row-item" style="border:0;padding-top:0">'
                         f'<b>[S{i}] {meta}</b><span class="qg-pill">similarity {r.score:.2f}</span></div><p>{excerpt}</p></div>')
        return "".join(cards)


def build_material_page(sid: gr.State, pipeline: RAGPipeline | None = None):
    """Create the page's components inside the current layout context and wire all events.

    Returns (view_outputs, refresh_fn) so the shell can refresh the page when it is opened.
    """
    ctl = MaterialController(pipeline or RAGPipeline())

    gr.HTML('<div class="qg-card"><h3>Upload PDFs</h3><p>Text-based PDFs only (scanned/image PDFs are detected and rejected). '
            'Each file is cleaned, split into overlapping chunks with page, unit and topic metadata, embedded with Gemini and '
            'indexed for this session.</p></div>')
    files = gr.File(label="Academic PDFs", file_count="multiple", file_types=[".pdf"], type="filepath")
    with gr.Row():
        up_btn = gr.Button("Process & index", variant="primary")
        retry_btn = gr.Button("Retry indexing")
    status = gr.HTML()
    docs_df = gr.Dataframe(headers=DOC_HEADERS, value=[], interactive=False, label="Loaded documents", wrap=True)
    with gr.Row():
        rm_doc_dd = gr.Dropdown(label="Document to remove", choices=[], value=None, scale=3)
        rm_doc_btn = gr.Button("Remove document", variant="stop", scale=1)

    gr.HTML('<div class="qg-card"><h3>Manual syllabus</h3><p>Add units one at a time. Topics are indexed so quizzes can be '
            'generated from your syllabus even without a PDF. Re-adding the same unit number replaces it.</p></div>')
    with gr.Row():
        s_subject = gr.Textbox(label="Subject name", placeholder="Data Structures", max_lines=1)
        s_num = gr.Number(label="Unit number", value=1, precision=0, minimum=1, maximum=99)
        s_title = gr.Textbox(label="Unit title", placeholder="Trees and Graphs", max_lines=1)
    with gr.Row():
        s_topics = gr.Textbox(label="Topics (one per line or comma-separated)", lines=4)
        s_sub = gr.Textbox(label="Subtopics (optional)", lines=4)
        s_instr = gr.Textbox(label="Additional instructions (optional)", lines=4, placeholder="e.g. focus on time complexity")
    add_btn = gr.Button("Add / update unit", variant="primary")
    syl_status = gr.HTML()
    syl_df = gr.Dataframe(headers=SYL_HEADERS, value=[], interactive=False, label="Syllabus units", wrap=True)
    with gr.Row():
        rm_unit_dd = gr.Dropdown(label="Unit to remove", choices=[], value=None, scale=3)
        rm_unit_btn = gr.Button("Remove unit", variant="stop", scale=1)

    gr.HTML('<div class="qg-card"><h3>Retrieval explorer</h3><p>See exactly which passages the RAG pipeline retrieves for a query, '
            'with their source and page. The same retrieval feeds quiz generation and the study assistant.</p></div>')
    with gr.Row():
        sc_mat = gr.Dropdown(label="Material", choices=[("All material", "")], value="")
        sc_unit = gr.Dropdown(label="Unit", choices=[("All units", "")], value="")
        sc_topic = gr.Dropdown(label="Topic", choices=[("All topics", "")], value="")
        sc_k = gr.Slider(1, 10, value=5, step=1, label="Passages (top-k)")
    with gr.Row():
        q_box = gr.Textbox(label="Query", placeholder="e.g. How does binary search work?", scale=4, max_lines=1)
        q_btn = gr.Button("Search", variant="primary", scale=1)
    results = gr.HTML(empty_state("🔎", "No search yet", "Results will show here with source and page references."))

    view_out = [docs_df, rm_doc_dd, syl_df, rm_unit_dd, sc_mat, sc_unit, sc_topic]

    def with_progress(fn):
        def run(*args, progress=gr.Progress()):
            return fn(*args, progress=lambda f, d="": progress(f, desc=d))
        return run

    up_btn.click(with_progress(ctl.upload), [sid, files], [status, *view_out], show_progress="full", api_name="material_upload").then(
        lambda: None, None, files, api_name=False, show_progress="hidden")  # the server copy is gone, so clear the picker
    retry_btn.click(with_progress(ctl.retry), [sid], [status, *view_out], show_progress="full", api_name="material_retry")
    rm_doc_btn.click(ctl.remove_doc, [sid, rm_doc_dd], [status, *view_out], api_name="material_remove_doc")
    add_btn.click(with_progress(ctl.add_unit), [sid, s_subject, s_num, s_title, s_topics, s_sub, s_instr],
                  [syl_status, *view_out], show_progress="full", api_name="material_add_unit")
    rm_unit_btn.click(with_progress(ctl.remove_unit), [sid, rm_unit_dd], [syl_status, *view_out], api_name="material_remove_unit")
    sc_mat.change(ctl.units_update, [sid, sc_mat], [sc_unit, sc_topic], api_name="material_units")
    sc_unit.change(ctl.topics_update, [sid, sc_mat, sc_unit], [sc_topic], api_name="material_topics")
    q_btn.click(ctl.search, [sid, q_box, sc_mat, sc_unit, sc_topic, sc_k], results, show_progress="full", api_name="material_search")
    q_box.submit(ctl.search, [sid, q_box, sc_mat, sc_unit, sc_topic, sc_k], results, show_progress="full", api_name=False)

    # Refresh hook so navigating to the page shows the current session state (e.g. after a session reset).
    return view_out, (lambda session_id: ctl.view(session_store.get(session_id)))

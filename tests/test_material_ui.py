"""UI-layer tests: the controller directly, plus the real Gradio app driven over HTTP."""
import dataclasses
import re

import pytest

from backend.rag_pipeline import RAGPipeline
from backend.session_manager import store as session_store
from config import load_settings
from conftest import HashEmbedder, SAMPLE_PAGES, make_pdf
from frontend.material_ui import MaterialController


@pytest.fixture
def ctl(embedder):
    return MaterialController(RAGPipeline(embedder_factory=lambda: embedder))


@pytest.fixture
def pdf_path(tmp_path):
    p = tmp_path / "notes.pdf"
    p.write_bytes(make_pdf(SAMPLE_PAGES))
    return str(p)


def _sid():
    return session_store.create()


def test_upload_populates_table_and_choices(ctl, pdf_path):
    sid = _sid()
    msg, docs, rm_dd, *_rest = ctl.upload(sid, [pdf_path])
    assert "indexed" in msg and "qg-banner ok" in msg
    assert docs[0][0] == "notes.pdf" and docs[0][1] == 4 and docs[0][5] == "✅ Indexed"
    assert len(rm_dd["choices"]) == 1


def test_upload_rejects_non_pdf_and_nothing_selected(ctl, tmp_path):
    sid = _sid()
    assert "Choose one or more" in ctl.upload(sid, [])[0]
    txt = tmp_path / "a.txt"; txt.write_text("hello")
    assert "only PDF" in ctl.upload(sid, [str(txt)])[0]


def test_remove_document_updates_view(ctl, pdf_path):
    sid = _sid()
    ctl.upload(sid, [pdf_path])
    doc_id = next(iter(session_store.get(sid).documents))
    msg, docs, *_ = ctl.remove_doc(sid, doc_id)
    assert "removed" in msg and docs == []
    assert "Select a document" in ctl.remove_doc(sid, None)[0]


def test_syllabus_add_update_remove(ctl):
    sid = _sid()
    msg, _, _, syl, rm_unit, mats, *_ = ctl.add_unit(sid, "DSA", 1, "Trees", "BST, AVL", "", "")
    assert "added" in msg and "Indexed" in msg and syl[0][0] == "DSA"
    assert ("Manual syllabus", "syllabus") in mats["choices"]
    assert "updated" in ctl.add_unit(sid, "DSA", 1, "Trees", "BST", "", "")[0]
    assert "Add at least one topic" in ctl.add_unit(sid, "DSA", 2, "", "", "", "")[0]
    key = rm_unit["choices"][0][1]
    assert ctl.remove_unit(sid, key)[3] == []


def test_search_end_to_end_shows_source_and_page(ctl, pdf_path):
    sid = _sid()
    ctl.upload(sid, [pdf_path])
    html = ctl.search(sid, "merge sort divides and merges halves", "", "", "", 3)
    assert "[S1] notes.pdf · p.3" in html and "Merge Sort" in html and "similarity" in html
    assert "Type a question" in ctl.search(sid, "  ", "", "", "", 3)
    assert "Nothing is indexed" in ctl.search(_sid(), "x", "", "", "", 3)


def test_cascading_scope_selectors(ctl, pdf_path):
    sid = _sid()
    ctl.upload(sid, [pdf_path])
    units, _ = ctl.units_update(sid, "")
    assert ("Unit 2: Sorting", "Unit 2: Sorting") in units["choices"]
    assert ("Quick Sort", "Quick Sort") in ctl.topics_update(sid, "", "Unit 2: Sorting")["choices"]


def test_html_in_filenames_and_messages_is_escaped(ctl, tmp_path):
    sid = _sid()
    bad = tmp_path / "<img src=x onerror=alert(1)>.pdf"
    try:
        bad.write_bytes(b"junk")
    except OSError:
        pytest.skip("filesystem disallows these characters")
    assert "<img" not in ctl.upload(sid, [str(bad)])[0]


def test_real_service_without_key_degrades_gracefully(pdf_path, monkeypatch):
    """No fake embedder: the real Gemini service must fail with a clear message, never crash."""
    cfg = dataclasses.replace(load_settings(), gemini_api_key="")
    ctl = MaterialController(RAGPipeline(cfg=cfg))
    sid = _sid()
    msg, docs, *_ = ctl.upload(sid, [pdf_path])
    assert "indexing failed" in msg and "API key" in msg and docs[0][5] == "⚠️ Failed"
    assert "API key" in ctl.search(sid, "binary search", "", "", "", 3) or "Nothing is indexed" in ctl.search(sid, "binary search", "", "", "", 3)
    assert "API key" in ctl.add_unit(sid, "DSA", 1, "", "Arrays", "", "")[0]


def test_gradio_app_end_to_end_over_http(pdf_path):
    """Drive the real Gradio server like a browser: open session, upload, search, add syllabus, remove."""
    import app as app_module
    from frontend.layout import build_app
    from gradio_client import Client, handle_file

    demo = build_app(RAGPipeline(embedder_factory=HashEmbedder))
    _, url, _ = demo.launch(server_port=7911, prevent_thread_lock=True, quiet=True, theme=app_module.THEME, css=app_module.CSS)
    try:
        c = Client(url, verbose=False)
        names = list(c.view_api(return_format="dict")["named_endpoints"])
        for expected in ("/material_upload", "/material_retry", "/material_remove_doc", "/material_add_unit",
                         "/material_remove_unit", "/material_search", "/material_units", "/material_topics", "/nav_material"):
            assert expected in names, expected
        c.predict(api_name="/nav_material")  # opens the session (what page load does in a browser)
        status, docs, *_ = c.predict([handle_file(pdf_path)], api_name="/material_upload")
        assert "indexed" in status and docs["data"][0][0] == "notes.pdf"
        html = c.predict("quick sort pivot partition", "", "", "", 3, api_name="/material_search")
        assert "Quick Sort" in html and "p.4" in html
        status, *_ = c.predict("Data Structures", 1, "Trees", "BST, AVL", "", "", api_name="/material_add_unit")
        assert "Indexed for retrieval" in status
        # a second, separate client must not see the first client's material
        other = Client(url, verbose=False)
        other.predict(api_name="/nav_material")
        assert "Nothing is indexed" in other.predict("sort", "", "", "", 3, api_name="/material_search")
    finally:
        demo.close()

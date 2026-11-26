"""Cycle 5: secrecy of hidden tests, execution off by default, session and upload cleanup, log redaction, server settings."""
import dataclasses
import logging
import os
import re
import sys
import tempfile
import types
from pathlib import Path

import pytest
import yaml

import config
from analytics_helpers import RIGHT, problem, take_quiz
from backend import exporter
from backend.code_sandbox import RunResult
from backend.coding_evaluator import CodingEvaluator
from backend.rag_pipeline import RAGPipeline
from backend.session_manager import SessionData, SessionStore, store
from coding_helpers import FakeSandbox
from conftest import SAMPLE_PAGES, HashEmbedder, make_pdf
from frontend.material_ui import MaterialController, discard_upload
from hf_space import register_zerogpu_placeholder
from quiz_helpers import StubProvider

ROOT = Path(__file__).resolve().parent.parent
REVIEW = {"verdict": "uncertain", "summary": "ok"}


# ====================================================================== coding secrecy
def test_ai_review_never_receives_hidden_tests():
    stub = StubProvider([REVIEW])
    CodingEvaluator(lambda n: stub, None).evaluate(problem(), "Python", "print(int(input())*2)")
    sent = stub.calls[0]["prompt"]
    assert "stdin='2' => stdout='4'" in sent and "7777" not in sent and "15554" not in sent


def test_runtime_errors_on_hidden_tests_cannot_echo_their_input():
    leak = FakeSandbox(lambda lang, code, stdin: RunResult(stderr=f"Traceback: input was {stdin}", exit_code=1))
    ev = CodingEvaluator(None, leak).evaluate(problem(), "Python", "print(input())")
    visible, hidden = ev.tests
    assert "input was 2" in visible.detail and hidden.detail == "Runtime error on a hidden test."
    assert "7777" not in ev.model_dump_json()


def test_code_execution_is_off_unless_explicitly_enabled(monkeypatch):
    monkeypatch.delenv("CODE_EXECUTION", raising=False)
    cfg = config.load_settings()
    assert cfg.code_execution == "off" and "CODE_EXECUTION=off" in (ROOT / ".env.example").read_text(encoding="utf-8")
    from backend.code_sandbox import get_sandbox
    monkeypatch.setattr("backend.code_sandbox.shutil.which", lambda name: "/usr/bin/docker")
    assert get_sandbox(cfg) is None


# ====================================================================== sessions
def test_expired_session_id_is_reused_empty_so_an_open_tab_stays_consistent():
    s = SessionStore(ttl_minutes=1)
    old = s.get(None)
    sid = old.session_id
    old.documents["d"] = 1
    old.last_seen -= 3600
    fresh = s.get(sid)
    assert fresh is not old and fresh.session_id == sid and fresh.documents == {} and s.get(sid) is fresh
    assert s.get("../../etc/passwd").session_id != "../../etc/passwd"


def test_session_limit_evicts_the_least_recently_used():
    s = SessionStore(max_sessions=3)
    removed = []
    s.on_remove.append(lambda sess: removed.append(sess.session_id))
    ids = [s.create() for _ in range(3)]
    s.get(ids[0]).last_seen += 10
    extra = s.create()
    assert len(s) == 3 and removed == [ids[1]] and s.get(extra).session_id == extra


@pytest.mark.parametrize("how", ["delete", "expire"])
def test_removed_sessions_take_their_exports_with_them(how):
    sess = store.get(store.create())
    take_quiz(sess, [("Arrays", "Easy", RIGHT)])
    path = Path(exporter.export_file(sess, "quiz")[0])
    if how == "delete":
        store.delete(sess.session_id)          # what Gradio's state delete callback calls when a tab is gone
    else:
        sess.last_seen = 0
        store.cleanup()
    assert not path.exists()
    store.delete(None)


def test_the_app_wires_state_deletion_to_the_session_store():
    from frontend.layout import build_app
    demo = build_app(RAGPipeline(embedder_factory=HashEmbedder))
    states = [b for b in demo.blocks.values() if type(b).__name__ == "State" and b.delete_callback == store.delete]
    assert len(states) == 1


# ====================================================================== uploads and limits
def test_server_copy_of_an_upload_is_deleted_but_other_files_are_not(tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "abc"
    cache.mkdir(parents=True)
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "cache"))
    upload = cache / "notes.pdf"
    upload.write_bytes(make_pdf(SAMPLE_PAGES))
    keep = tmp_path / "mine.pdf"
    keep.write_bytes(upload.read_bytes())
    ctl = MaterialController(RAGPipeline(embedder_factory=HashEmbedder))
    sid = store.create()
    assert "indexed" in ctl.upload(sid, [str(upload)])[0] and not upload.exists()
    discard_upload(str(keep))
    discard_upload(str(tmp_path / "cache" / ".." / "mine.pdf"))
    assert keep.exists()
    assert "could not be read" in ctl.upload(sid, [str(upload)])[0]


def test_document_and_passage_limits():
    cfg = dataclasses.replace(config.settings, max_session_documents=2)
    rag = RAGPipeline(embedder_factory=HashEmbedder, cfg=cfg)
    sess = SessionData("lim")
    files = [(f"d{i}.pdf", make_pdf([SAMPLE_PAGES[0] + f" variant {i}"])) for i in range(3)]
    results = rag.add_pdfs(sess, files)
    assert [r.ok for r in results] == [True, True, False] and "at most 2 documents" in results[2].message
    tight = RAGPipeline(embedder_factory=HashEmbedder, cfg=dataclasses.replace(config.settings, max_session_chunks=1))
    other = SessionData("lim2")
    assert "limit of 1 text passages" in tight.add_pdfs(other, [("big.pdf", make_pdf(SAMPLE_PAGES))])[0].message
    assert other.documents == {}


# ====================================================================== secrets in logs
def test_log_lines_and_tracebacks_are_redacted(monkeypatch):
    monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, groq_api_key="plain-configured-secret-123"))
    redact = config.RedactSecrets()
    try:
        raise RuntimeError("auth failed for gsk_ABCDEFGHIJKLMNOPQRSTUVWX")
    except RuntimeError:
        record = logging.LogRecord("x", logging.ERROR, "f", 1, "key %s rejected", ("plain-configured-secret-123",), sys.exc_info())
    assert redact.filter(record)
    out = logging.Formatter().format(record)
    assert "plain-configured-secret" not in out and "gsk_ABC" not in out and "[redacted]" in out and "RuntimeError" in out


# ====================================================================== hosting configuration
def test_zerogpu_placeholder_is_opt_in(monkeypatch):
    calls = []
    fake = types.ModuleType("spaces")
    fake.GPU = lambda duration: (lambda fn: calls.append((duration, fn.__name__)) or fn)
    monkeypatch.setitem(sys.modules, "spaces", fake)
    assert register_zerogpu_placeholder({}) is False and register_zerogpu_placeholder({"ZEROGPU_PLACEHOLDER": "false"}) is False
    assert calls == []
    assert register_zerogpu_placeholder({"ZEROGPU_PLACEHOLDER": "true"}) is True and calls == [(1, "zerogpu_placeholder")]
    monkeypatch.setitem(sys.modules, "spaces", None)              # package missing: warn, do not crash
    assert register_zerogpu_placeholder({"ZEROGPU_PLACEHOLDER": "1"}) is False


def test_space_metadata_and_pinned_requirements():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    meta = yaml.safe_load(readme.split("---")[1])
    import gradio
    assert meta["sdk"] == "gradio" and meta["app_file"] == "app.py" and (ROOT / meta["app_file"]).is_file()
    assert meta["sdk_version"] == gradio.__version__ and meta["python_version"].startswith("3.12")
    assert len(meta["short_description"]) <= 60 and "hf_oauth" not in meta
    reqs = [l.split("#")[0].strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    reqs = [r for r in reqs if r]
    assert f"gradio=={meta['sdk_version']}" in reqs and all("==" in r for r in reqs)
    assert not any(r.startswith(("pytest", "reportlab", "torch", "spaces")) for r in reqs)


def test_gitignore_protects_secrets_and_generated_files():
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    for rule in (".env", ".env.*", "!.env.example", ".venv/", "__pycache__/", ".pytest_cache/", "uploads/", "exports/", "*.faiss",
                 ".gradio/", "*.log"):
        assert rule in rules, rule


def test_application_code_has_no_machine_specific_paths_or_keys():
    for path in ROOT.rglob("*"):
        if path.suffix not in (".py", ".txt", ".css", ".md") or {"tests", "__pycache__", ".pytest_cache", "docs"} & set(path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:\\+(Users|Suyog)|/home/[a-z]+/|gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}", text), path


def test_server_starts_with_hosting_settings_and_refuses_oversized_uploads_and_monitoring():
    import urllib.error
    import urllib.request

    import app as app_module
    from frontend.layout import build_app

    demo = build_app(RAGPipeline(embedder_factory=HashEmbedder))
    options = dict(app_module.SERVER_OPTIONS, max_file_size="1kb")
    _, url, _ = demo.launch(server_port=7914, prevent_thread_lock=True, quiet=True, theme=app_module.THEME, css=app_module.CSS, **options)

    def status(path, data=None, headers=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers or {}), timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as exc:
            return exc.code

    try:
        assert status("/") == 200
        assert status("/monitoring") in (403, 404)
        for target in (str(ROOT / "config.py"), str(ROOT / ".env"), ".env", "../../.env"):
            assert status("/gradio_api/file=" + urllib.request.quote(target, safe="")) in (403, 404), target
        body = (b'--b\r\nContent-Disposition: form-data; name="files"; filename="x.pdf"\r\nContent-Type: application/pdf'
                b'\r\n\r\n' + b"0" * 5000 + b"\r\n--b--\r\n")
        assert status("/gradio_api/upload", body, {"Content-Type": "multipart/form-data; boundary=b"}) == 413
        assert app_module.SERVER_OPTIONS["enable_monitoring"] is False and app_module.SERVER_OPTIONS["ssr_mode"] is False
    finally:
        demo.close()

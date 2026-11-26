import dataclasses

import numpy as np
import pytest
from google.genai import errors as genai_errors

from backend.document_processor import Block
from backend.embedding_service import GeminiEmbeddingService, get_embedding_service
from backend.retriever import Scope, build_context, scope_chunks
from backend.session_manager import SessionData
from backend.syllabus_processor import build_unit, upsert_unit
from backend.text_chunker import chunk_blocks, estimate_tokens
from backend.vector_store import VectorStore
from config import load_settings
from conftest import HashEmbedder, SAMPLE_PAGES, make_pdf
from models.document_models import Chunk
from providers.base_provider import AuthError, MissingKeyError, ProviderError, RateLimitError


# ---------------- chunker ----------------
def _blocks(n, unit="Unit 1", topic="T", words=80):
    return [Block(page=1 + i // 3, unit=unit, topic=topic, text=("Sentence number %d talks about arrays. " % i) * (words // 6)) for i in range(n)]


def test_chunks_respect_size_overlap_and_pages():
    chunks = chunk_blocks(_blocks(30), "d", "f.pdf", chunk_size=100, overlap=20)  # 400 chars / 80 chars overlap
    assert len(chunks) > 3
    assert all(estimate_tokens(c.text) <= 100 + 5 for c in chunks)
    # overlap: end of chunk i reappears at the start of chunk i+1
    shared = sum(1 for a, b in zip(chunks, chunks[1:]) if a.text[-40:] in b.text)
    assert shared >= len(chunks) - 2
    assert chunks[0].page_start == 1 and chunks[-1].page_end >= 10
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_never_span_units():
    blocks = _blocks(5, "Unit 1", "A") + _blocks(5, "Unit 2", "B")
    for c in chunk_blocks(blocks, "d", "f", 200, 20):
        assert (c.unit, c.topic) in {("Unit 1", "A"), ("Unit 2", "B")}


def test_tiny_sections_merge_forward_within_unit():
    blocks = [Block(1, "Unit 1", "", "Unit 1: Intro"), Block(1, "Unit 1", "Arrays", "Arrays store items. " * 40)]
    chunks = chunk_blocks(blocks, "d", "f", 1000, 100)
    assert len(chunks) == 1 and chunks[0].text.startswith("Unit 1: Intro") and chunks[0].topic == "Arrays"


def test_a_short_titled_section_keeps_its_own_topic_and_page():
    body = "Round robin gives every ready process a fixed time slice called a quantum of twelve milliseconds in this lab. " * 2
    blocks = [Block(1, "Unit 3", "", "Unit 3: Scheduling"), Block(1, "Unit 3", "Round Robin", "3.1 Round Robin"),
              Block(1, "Unit 3", "Round Robin", body), Block(2, "Unit 3", "Shortest Job First", "Shortest job first picks it. " * 20)]
    chunks = chunk_blocks(blocks, "d", "f", 1000, 100)
    assert [(c.topic, c.page_start, c.page_end) for c in chunks] == [("Round Robin", 1, 1), ("Shortest Job First", 2, 2)]
    assert "quantum" in chunks[0].text and "quantum" not in chunks[1].text


def test_a_bare_heading_still_merges_into_the_content_after_it():
    blocks = [Block(1, "Unit 1", "Overview", "1.1 Overview"), Block(1, "Unit 1", "Arrays", "Arrays store items in order. " * 20)]
    chunks = chunk_blocks(blocks, "d", "f", 1000, 100)
    assert len(chunks) == 1 and chunks[0].topic == "Arrays"


def test_oversized_single_sentence_is_split():
    chunks = chunk_blocks([Block(1, "", "", "word " * 3000)], "d", "f", 100, 10)
    assert len(chunks) > 5 and all(len(c.text) <= 420 for c in chunks)


def test_degenerate_overlap_config_does_not_loop():
    assert chunk_blocks(_blocks(10), "d", "f", chunk_size=50, overlap=500)


# ---------------- vector store ----------------
def _chunk(i, doc="d1", unit="U1", topic="t"):
    return Chunk(chunk_id=f"{doc}-{i}", doc_id=doc, file_name=f"{doc}.pdf", unit=unit, topic=topic, text=f"text {i}")


def test_store_search_ranks_and_filters():
    s = VectorStore()
    vecs = np.eye(4, dtype="float32")
    s.add([_chunk(0, "a", "U1", "x"), _chunk(1, "a", "U2", "y"), _chunk(2, "b", "U1", "x"), _chunk(3, "b", "U2", "y")], vecs)
    q = np.array([0.9, 0.1, 0.2, 0.05], dtype="float32")
    assert s.search(q, 1)[0][0].chunk_id == "a-0"
    assert [c.chunk_id for c, _ in s.search(q, 5, doc_id="b")] == ["b-2", "b-3"]
    assert {c.doc_id for c, _ in s.search(q, 5, doc_id="b")} == {"b"}
    assert [c.chunk_id for c, _ in s.search(q, 5, unit="u2", topic="Y")] == ["a-1", "b-3"]  # case-insensitive
    assert s.search(q, 5, topic="nope") == []


def test_store_remove_doc_and_dimension_guard():
    s = VectorStore()
    s.add([_chunk(0, "a"), _chunk(1, "b")], np.eye(2, dtype="float32"))
    assert s.remove_doc("a") == 1 and len(s) == 1 and not s.has_doc("a")
    assert [c.chunk_id for c, _ in s.search(np.array([1, 1], dtype="float32"), 5)] == ["b-1"]
    with pytest.raises(ValueError):
        s.add([_chunk(9, "c")], np.ones((1, 3), dtype="float32"))
    assert s.remove_doc("b") == 1 and len(s) == 0 and s.search(np.ones(2, dtype="float32"), 3) == []


# ---------------- pipeline (ingest -> index -> retrieve) ----------------
def test_full_pipeline_ingest_and_retrieval_with_source_refs(pipeline, sess, sample_pdf):
    res = pipeline.add_pdfs(sess, [("notes.pdf", sample_pdf)])
    assert res[0].ok and "indexed" in res[0].message
    doc = next(iter(sess.documents.values()))
    assert doc.index_status == "indexed" and len(pipeline.store(sess)) == len(doc.chunks)

    hits = pipeline.retrieve(sess, "how does merge sort merge halves in n log n", top_k=3)
    assert hits[0].chunk.topic == "Merge Sort" and hits[0].chunk.page_start == 3
    ctx, refs = pipeline.context(hits)
    assert "[S1] notes.pdf, p.3, Unit 2: Sorting, Merge Sort" in ctx
    assert refs[0].page == 3 and refs[0].chunk_id == hits[0].chunk.chunk_id


def test_scope_filtering_by_unit_topic_and_document(pipeline, sess, sample_pdf):
    other = make_pdf(["Unit 1: Graphs\n1.1 BFS\n" + "Breadth first search explores neighbours level by level. " * 6])
    pipeline.add_pdfs(sess, [("a.pdf", sample_pdf), ("b.pdf", other)])
    a_id = next(i for i, d in sess.documents.items() if d.file_name == "a.pdf")
    only_a = pipeline.retrieve(sess, "search", Scope(doc_id=a_id), 10)
    assert {r.chunk.doc_id for r in only_a} == {a_id}
    unit2 = pipeline.retrieve(sess, "sort", Scope(doc_id=a_id, unit="Unit 2: Sorting"), 10)
    assert unit2 and {r.chunk.unit for r in unit2} == {"Unit 2: Sorting"}
    topic = pipeline.retrieve(sess, "sort", Scope(topic="Quick Sort"), 10)
    assert {r.chunk.topic for r in topic} == {"Quick Sort"}
    assert pipeline.units_for(sess, a_id) == ["Unit 1: Searching", "Unit 2: Sorting"]
    assert "Quick Sort" in pipeline.topics_for(sess, a_id, "Unit 2: Sorting")


def test_same_file_not_reprocessed_and_embeddings_reused(pipeline, embedder, sess, sample_pdf):
    pipeline.add_pdfs(sess, [("a.pdf", sample_pdf)])
    calls, n = embedder.doc_calls, embedder.texts_embedded
    dup = pipeline.add_pdfs(sess, [("copy.pdf", sample_pdf)])
    assert not dup[0].ok and "already loaded" in dup[0].message
    assert embedder.doc_calls == calls
    # re-indexing the same document reuses cached vectors: no new embedding calls
    doc_id = next(iter(sess.documents))
    assert pipeline.index_document(sess, doc_id) and embedder.texts_embedded == n
    assert len(pipeline.store(sess)) == len(sess.documents[doc_id].chunks)  # no duplicates


def test_remove_document_removes_its_chunks(pipeline, sess, sample_pdf):
    pipeline.add_pdfs(sess, [("a.pdf", sample_pdf)])
    doc_id = next(iter(sess.documents))
    assert pipeline.remove_document(sess, doc_id)
    assert not sess.documents and len(pipeline.store(sess)) == 0
    assert pipeline.retrieve(sess, "binary search") == []
    assert not pipeline.remove_document(sess, doc_id)


def test_embedding_failure_keeps_text_and_retry_recovers(pipeline, embedder, sess, sample_pdf):
    embedder.fail = RateLimitError("429")
    res = pipeline.add_pdfs(sess, [("a.pdf", sample_pdf)])
    doc = next(iter(sess.documents.values()))
    assert res[0].ok and doc.index_status == "failed" and "rate limit" in doc.index_error.lower()
    assert "Retry indexing" in res[0].message and len(pipeline.store(sess)) == 0
    assert pipeline.scope_options(sess)["materials"] == []  # failed docs are not selectable
    embedder.fail = None
    assert pipeline.retry_failed(sess) == (1, 1)
    assert doc.index_status == "indexed" and len(pipeline.store(sess)) == len(doc.chunks)


def test_bad_documents_reported_without_breaking_batch(pipeline, sess, sample_pdf):
    res = pipeline.add_pdfs(sess, [("junk.pdf", b"nope"), ("good.pdf", sample_pdf)])
    assert [r.ok for r in res] == [False, True] and len(sess.documents) == 1


def test_syllabus_is_indexed_and_retrievable(pipeline, sess):
    upsert_unit(sess.syllabus, build_unit("Data Structures", 3, "Trees", "Binary Trees, AVL Trees", "rotations", ""))
    upsert_unit(sess.syllabus, build_unit("Data Structures", 4, "Graphs", "BFS, DFS", "", ""))
    assert pipeline.index_syllabus(sess)
    hits = pipeline.retrieve(sess, "AVL tree rotations", top_k=1)
    assert hits[0].chunk.topic == "AVL Trees" and hits[0].chunk.source_type == "syllabus"
    assert ("Manual syllabus", "syllabus") in pipeline.scope_options(sess)["materials"]
    sess.syllabus.pop()
    assert pipeline.index_syllabus(sess) and not pipeline.retrieve(sess, "BFS", Scope(topic="BFS"))


def test_syllabus_embedding_failure_keeps_previous_index(pipeline, embedder, sess):
    upsert_unit(sess.syllabus, build_unit("DS", 1, "", "Arrays", "", ""))
    pipeline.index_syllabus(sess)
    upsert_unit(sess.syllabus, build_unit("DS", 2, "", "Heaps", "", ""))
    embedder.fail = AuthError("bad key")
    assert not pipeline.index_syllabus(sess) and "API key" in sess.indexes["syllabus_error"]
    assert len(pipeline.store(sess)) == 1


def test_scope_chunks_without_api_call_covers_scope_evenly(pipeline, embedder, sess, sample_pdf):
    pipeline.add_pdfs(sess, [("a.pdf", sample_pdf)])
    before = embedder.doc_calls
    got = scope_chunks(pipeline.store(sess), Scope(unit="Unit 1: Searching"), 10)
    assert got and {g.chunk.unit for g in got} == {"Unit 1: Searching"} and embedder.doc_calls == before


def test_context_respects_budget_and_labels():
    chunks = [Chunk(chunk_id=f"c{i}", doc_id="d", file_name="f.pdf", page_start=i + 1, page_end=i + 1, unit="U", topic="T", text="word " * 400)
              for i in range(5)]
    from backend.retriever import RetrievedChunk
    ctx, refs = build_context([RetrievedChunk(c, 1) for c in chunks], max_chars=3000)
    assert len(ctx) <= 3200 and 1 <= len(refs) < 5 and refs[0].label == "S1" and "[S1] f.pdf, p.1" in ctx


def test_sessions_do_not_share_documents_or_index(pipeline, sample_pdf):
    a, b = SessionData("a"), SessionData("b")
    pipeline.add_pdfs(a, [("a.pdf", sample_pdf)])
    assert not b.documents and len(pipeline.store(b)) == 0
    assert pipeline.retrieve(b, "binary search") == []


def test_reset_all_clears_index(pipeline, sess, sample_pdf):
    pipeline.add_pdfs(sess, [("a.pdf", sample_pdf)])
    sess.reset_all()
    assert not sess.documents and len(pipeline.store(sess)) == 0


# ---------------- Gemini embedding service (real client class, faked transport) ----------------
class _FakeModels:
    def __init__(self, behaviours):
        self.behaviours, self.calls = list(behaviours), 0

    def embed_content(self, model, contents, config):
        self.calls += 1
        b = self.behaviours.pop(0)
        if isinstance(b, Exception):
            raise b
        return type("R", (), {"embeddings": [type("E", (), {"values": [0.1, 0.2, 0.3]})() for _ in contents]})()


def _svc(behaviours, sleeps):
    svc = GeminiEmbeddingService("fake-key", "m", dim=3, sleep=sleeps.append)
    svc._client = type("C", (), {"models": _FakeModels(behaviours)})()
    return svc


def test_gemini_embedding_retries_rate_limit_then_succeeds():
    sleeps = []
    svc = _svc([genai_errors.ClientError(429, {"error": {"message": "quota"}}), "ok"], sleeps)
    out = svc.embed_documents(["a", "b"])
    assert out.shape == (2, 3) and len(sleeps) == 1 and svc._client.models.calls == 2


def test_gemini_embedding_gives_up_after_max_attempts_with_friendly_error():
    sleeps = []
    err = genai_errors.ClientError(429, {"error": {"message": "quota"}})
    svc = _svc([err] * 4, sleeps)
    with pytest.raises(RateLimitError) as e:
        svc.embed_query("x")
    assert "rate limit" in e.value.user_message.lower() and len(sleeps) == 3


def test_gemini_embedding_auth_error_not_retried():
    sleeps = []
    svc = _svc([genai_errors.ClientError(403, {"error": {"message": "API key not valid"}})], sleeps)
    with pytest.raises(AuthError):
        svc.embed_query("x")
    assert sleeps == []


def test_gemini_embedding_batches_large_inputs():
    svc = _svc(["ok", "ok", "ok"], [])
    assert svc.embed_documents([f"t{i}" for i in range(120)]).shape == (120, 3) and svc._client.models.calls == 3


def test_missing_embedding_key_and_unsupported_provider():
    cfg = load_settings()
    with pytest.raises(MissingKeyError):
        get_embedding_service(dataclasses.replace(cfg, gemini_api_key="", embedding_provider="gemini"))
    with pytest.raises(ProviderError):
        get_embedding_service(dataclasses.replace(cfg, embedding_provider="other"))

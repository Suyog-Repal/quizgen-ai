"""RAG orchestration over a session: ingest -> chunk -> embed -> index -> retrieve -> context."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from backend import retriever
from backend.document_processor import DocumentError, chunk_document, process_pdf
from backend.embedding_service import EmbeddingService, get_embedding_service
from backend.retriever import RetrievedChunk, Scope
from backend.session_manager import SessionData
from backend.syllabus_processor import syllabus_chunks
from backend.vector_store import VectorStore
from config import Settings, settings as default_settings
from models.document_models import SYLLABUS_DOC_ID, SourceRef
from providers.base_provider import ProviderError

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]


def _noop(_f: float, _d: str = "") -> None:
    return None


@dataclass
class IngestResult:
    file_name: str
    ok: bool
    message: str
    doc_id: str = ""


class RAGPipeline:
    def __init__(self, embedder_factory: Callable[[], EmbeddingService] | None = None, cfg: Settings | None = None):
        self.cfg = cfg or default_settings
        self._factory = embedder_factory or (lambda: get_embedding_service(self.cfg))

    # ---------- session plumbing ----------
    @staticmethod
    def store(sess: SessionData) -> VectorStore:
        if "store" not in sess.indexes:
            sess.indexes["store"] = VectorStore()
        return sess.indexes["store"]

    def _embed_chunks(self, store: VectorStore, chunks, progress: Progress, label: str):
        """Embed only texts not already cached in this session; return vectors aligned with chunks."""
        embedder = self._factory()
        missing = list(dict.fromkeys(c.text for c in chunks if store.cache_get(c.text) is None))
        if missing:
            vecs = embedder.embed_documents(missing, lambda f: progress(f, label))
            for t, v in zip(missing, vecs):
                store.cache_put(t, v)
        return [store.cache_get(c.text) for c in chunks]

    # ---------- documents ----------
    def add_pdfs(self, sess: SessionData, files: list[tuple[str, bytes]], progress: Progress = _noop) -> list[IngestResult]:
        results = []
        for i, (name, data) in enumerate(files):
            base = i / max(len(files), 1)
            progress(base, f"Reading {name}")
            try:
                doc, blocks = process_pdf(data, name, self.cfg)
            except DocumentError as exc:
                results.append(IngestResult(name, False, str(exc)))
                continue
            if doc.doc_id in sess.documents:
                results.append(IngestResult(name, False, f"'{name}' is already loaded (identical content).", doc.doc_id))
                continue
            if len(sess.documents) >= self.cfg.max_session_documents:
                results.append(IngestResult(name, False, f"'{name}' was not added: a session can hold at most "
                                            f"{self.cfg.max_session_documents} documents. Remove one first."))
                continue
            doc.chunks = chunk_document(doc, blocks, self.cfg)
            if not doc.chunks:
                results.append(IngestResult(name, False, f"'{name}' produced no usable text chunks."))
                continue
            loaded = sum(len(d.chunks) for d in sess.documents.values())
            if loaded + len(doc.chunks) > self.cfg.max_session_chunks:
                results.append(IngestResult(name, False, f"'{name}' was not added: it would exceed this session's limit of "
                                            f"{self.cfg.max_session_chunks} text passages. Remove a document or upload a shorter one."))
                continue
            sess.documents[doc.doc_id] = doc
            progress(base, f"Embedding {name}")
            self.index_document(sess, doc.doc_id, lambda f, d, base=base, n=len(files): progress(base + f / n, d))
            ok_idx = doc.index_status == "indexed"
            msg = f"{name}: {doc.page_count} pages, {len(doc.chunks)} chunks" + (", indexed." if ok_idx else
                  f". Text extracted, but indexing failed: {doc.index_error} Use “Retry indexing”.")
            if doc.warnings:
                msg += " Note: " + " ".join(doc.warnings)
            results.append(IngestResult(name, True, msg, doc.doc_id))
        progress(1.0, "Done")
        return results

    def index_document(self, sess: SessionData, doc_id: str, progress: Progress = _noop) -> bool:
        doc = sess.documents[doc_id]
        store = self.store(sess)
        try:
            vecs = self._embed_chunks(store, doc.chunks, progress, f"Embedding {doc.file_name}")
        except ProviderError as exc:
            doc.index_status, doc.index_error = "failed", exc.user_message
            return False
        store.remove_doc(doc_id)  # idempotent re-index
        store.add(doc.chunks, vecs)
        doc.index_status, doc.index_error = "indexed", ""
        return True

    def retry_failed(self, sess: SessionData, progress: Progress = _noop) -> tuple[int, int]:
        failed = [d for d, doc in sess.documents.items() if doc.index_status != "indexed"]
        ok = sum(self.index_document(sess, d, progress) for d in failed)
        return ok, len(failed)

    def remove_document(self, sess: SessionData, doc_id: str) -> bool:
        if doc_id not in sess.documents:
            return False
        del sess.documents[doc_id]
        self.store(sess).remove_doc(doc_id)
        return True

    # ---------- syllabus ----------
    def index_syllabus(self, sess: SessionData, progress: Progress = _noop) -> bool:
        """(Re)index all syllabus units. Embedding failure leaves the previous syllabus index untouched."""
        store = self.store(sess)
        chunks = syllabus_chunks(sess.syllabus)
        try:
            vecs = self._embed_chunks(store, chunks, progress, "Embedding syllabus") if chunks else []
        except ProviderError as exc:
            sess.indexes["syllabus_error"] = exc.user_message
            return False
        store.remove_doc(SYLLABUS_DOC_ID)
        if chunks:
            store.add(chunks, vecs)
        sess.indexes["syllabus_error"] = ""
        return True

    # ---------- retrieval ----------
    def retrieve(self, sess: SessionData, query: str, scope: Scope | None = None, top_k: int | None = None) -> list[RetrievedChunk]:
        return retriever.retrieve(self.store(sess), self._factory(), query, scope or Scope(), top_k or self.cfg.top_k)

    def context(self, results: list[RetrievedChunk]) -> tuple[str, list[SourceRef]]:
        return retriever.build_context(results, self.cfg.max_context_chars)

    def scope_options(self, sess: SessionData) -> dict:
        """Choices for the material/unit/topic selectors, derived from what is actually indexed."""
        store = self.store(sess)
        materials = [(doc.file_name, doc_id) for doc_id, doc in sess.documents.items() if doc.index_status == "indexed"]
        if store.has_doc(SYLLABUS_DOC_ID):
            materials.append(("Manual syllabus", SYLLABUS_DOC_ID))
        return {"materials": materials}

    def units_for(self, sess: SessionData, doc_id: str = "") -> list[str]:
        out: list[str] = []
        for c in self.store(sess).filter_chunks(doc_id=doc_id):
            if c.unit and c.unit not in out:
                out.append(c.unit)
        return out

    def topics_for(self, sess: SessionData, doc_id: str = "", unit: str = "") -> list[str]:
        out: list[str] = []
        for c in self.store(sess).filter_chunks(doc_id=doc_id, unit=unit):
            if c.topic and c.topic not in out:
                out.append(c.topic)
        return out

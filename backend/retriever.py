"""Retrieval + context preparation. Pure functions over a VectorStore and an EmbeddingService."""
from __future__ import annotations

from dataclasses import dataclass

from backend.chat_safety import strip_instructions
from backend.embedding_service import EmbeddingService
from backend.vector_store import VectorStore
from models.document_models import Chunk, SourceRef


@dataclass(frozen=True)
class Scope:
    """Which material to search. Empty fields mean 'all'."""
    doc_id: str = ""
    unit: str = ""
    topic: str = ""

    def filters(self) -> dict:
        return {"doc_id": self.doc_id, "unit": self.unit, "topic": self.topic}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def retrieve(store: VectorStore, embedder: EmbeddingService, query: str, scope: Scope, top_k: int) -> list[RetrievedChunk]:
    """Semantic search within the scope. One embedding call (the query)."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Enter a search query.")
    if len(store) == 0:
        return []
    qvec = embedder.embed_query(query)
    return [RetrievedChunk(c, s) for c, s in store.search(qvec, top_k, **scope.filters())]


def scope_chunks(store: VectorStore, scope: Scope, limit: int) -> list[RetrievedChunk]:
    """Chunks for a scope without a query (no API call): evenly spaced to cover the whole scope."""
    chunks = store.filter_chunks(**scope.filters())
    if limit <= 0 or not chunks:
        return []
    if len(chunks) > limit:
        step = len(chunks) / limit
        chunks = [chunks[int(i * step)] for i in range(limit)]
    return [RetrievedChunk(c, 1.0) for c in chunks]


def build_context(results: list[RetrievedChunk], max_chars: int) -> tuple[str, list[SourceRef]]:
    """Format passages as labelled sources [S1], [S2]… within a character budget."""
    parts: list[str] = []
    refs: list[SourceRef] = []
    used = 0
    for r in results:
        c = r.chunk
        label = f"S{len(refs) + 1}"
        page = f"p.{c.page_start}" + (f"-{c.page_end}" if c.page_end and c.page_end != c.page_start else "") if c.page_start else ""
        header = f"[{label}] {c.file_name}" + (f", {page}" if page else "") + (f", {c.unit}" if c.unit else "") + (f", {c.topic}" if c.topic else "")
        remaining = max_chars - used - len(header) - 2
        if remaining < 200 and parts:
            break
        text, _ = strip_instructions(c.text)  # documents are data: sentences that command an AI are not passed to a model
        body = text if len(text) <= remaining else text[:max(remaining, 0)].rsplit(" ", 1)[0] + " …"
        parts.append(f"{header}\n{body}")
        used += len(header) + len(body) + 2
        refs.append(SourceRef(label=label, chunk_id=c.chunk_id, file_name=c.file_name, page=c.page_start, unit=c.unit, topic=c.topic))
    return "\n\n".join(parts), refs

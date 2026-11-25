"""Session-scoped FAISS store: cosine similarity via inner product over L2-normalised vectors."""
from __future__ import annotations

import hashlib

import faiss
import numpy as np

from models.document_models import Chunk


def _norm(v) -> np.ndarray:
    v = np.ascontiguousarray(np.asarray(v, dtype="float32"))
    if v.ndim == 1:
        v = v[None, :]
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def _match(chunk: Chunk, filters: dict) -> bool:
    for key, want in filters.items():
        if want in (None, ""):
            continue
        have = getattr(chunk, key, None)
        if str(have or "").strip().lower() != str(want).strip().lower():
            return False
    return True


class VectorStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vecs: np.ndarray | None = None
        self._index: faiss.Index | None = None
        self._cache: dict[str, np.ndarray] = {}  # sha1(text) -> normalised vector (embedding reuse)

    # ---- embedding cache ----
    @staticmethod
    def text_key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def cache_get(self, text: str) -> np.ndarray | None:
        return self._cache.get(self.text_key(text))

    def cache_put(self, text: str, vec) -> None:
        self._cache[self.text_key(text)] = _norm(vec)[0]

    # ---- content ----
    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    @property
    def dim(self) -> int | None:
        return None if self._vecs is None else self._vecs.shape[1]

    def _rebuild(self) -> None:
        if not self._chunks:
            self._vecs, self._index = None, None
            return
        self._index = faiss.IndexFlatIP(self._vecs.shape[1])
        self._index.add(self._vecs)

    def add(self, chunks: list[Chunk], vectors) -> None:
        if not chunks:
            return
        v = _norm(vectors)
        if v.shape[0] != len(chunks):
            raise ValueError("chunks and vectors must have the same length")
        if self._vecs is not None and v.shape[1] != self._vecs.shape[1]:
            raise ValueError("embedding dimension mismatch with existing index")
        self._chunks.extend(chunks)
        self._vecs = v if self._vecs is None else np.vstack([self._vecs, v])
        self._rebuild()

    def remove_doc(self, doc_id: str) -> int:
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        removed = len(self._chunks) - len(keep)
        if removed:
            self._chunks = [self._chunks[i] for i in keep]
            self._vecs = self._vecs[keep] if keep else None
            self._rebuild()
        return removed

    def has_doc(self, doc_id: str) -> bool:
        return any(c.doc_id == doc_id for c in self._chunks)

    def clear(self) -> None:
        self._chunks, self._vecs, self._index, self._cache = [], None, None, {}

    # ---- queries ----
    def filter_chunks(self, **filters) -> list[Chunk]:
        return [c for c in self._chunks if _match(c, filters)]

    def search(self, query_vec, k: int, **filters) -> list[tuple[Chunk, float]]:
        """Top-k most similar chunks, optionally restricted by doc_id / unit / topic / source_type."""
        if self._index is None or k <= 0:
            return []
        active = {key: v for key, v in filters.items() if v not in (None, "")}
        n = len(self._chunks)
        q = _norm(query_vec)
        if q.shape[1] != self._vecs.shape[1]:
            raise ValueError("query embedding dimension does not match the index")
        scores, ids = self._index.search(q, n if active else min(k, n))
        out = []
        for score, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            chunk = self._chunks[i]
            if active and not _match(chunk, active):
                continue
            out.append((chunk, float(score)))
            if len(out) == k:
                break
        return out

"""Shared test helpers.

HashEmbedder is a *test double* for the EmbeddingService interface (deterministic bag-of-words hashing)
so retrieval logic can be tested offline. The application itself only ever uses the real Gemini service.
"""
import hashlib
import os
import re
import sys
from pathlib import Path

import fitz
import numpy as np
import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # tests never phone home

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.embedding_service import EmbeddingService  # noqa: E402
from backend.rag_pipeline import RAGPipeline  # noqa: E402
from backend.session_manager import SessionData  # noqa: E402
from providers.base_provider import RateLimitError  # noqa: E402


class HashEmbedder(EmbeddingService):
    model = "test-hash"

    def __init__(self, dim=256):
        self.dim, self.doc_calls, self.texts_embedded, self.fail = dim, 0, 0, None

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        return v

    def embed_documents(self, texts, progress=None):
        if self.fail:
            raise self.fail
        self.doc_calls += 1
        self.texts_embedded += len(texts)
        if progress:
            progress(1.0)
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype="float32")

    def embed_query(self, text):
        if self.fail:
            raise self.fail
        return self._vec(text)


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def pipeline(embedder):
    return RAGPipeline(embedder_factory=lambda: embedder)


@pytest.fixture
def sess():
    return SessionData("test-session")


def make_pdf(pages: list[str], toc=None) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(40, 60, 555, 780), text, fontsize=10)
    if toc:
        doc.set_toc(toc)
    data = doc.tobytes()
    doc.close()
    return data


LONG = ("Binary search repeatedly halves a sorted array to locate a target value. It compares the middle element "
        "with the target and discards half of the remaining range each step. ") * 6

SAMPLE_PAGES = [
    "Course Notes Header\nUnit 1: Searching\n1.1 Binary Search\n" + LONG + "\nPage 1",
    "Course Notes Header\n1.2 Linear Search\nLinear search scans each element in order until the target is found. "
    "It runs in O(n) time and needs no sorted input.\nPage 2",
    "Course Notes Header\nUnit 2: Sorting\n2.1 Merge Sort\n" + ("Merge sort divides the array, sorts each half, and merges the results in "
    "O(n log n) time. ") * 8 + "\nPage 3",
    "Course Notes Header\n2.2 Quick Sort\nQuick sort picks a pivot and partitions the array around it; average O(n log n). "
    "An algo-\nrithm detail follows.\nPage 4",
]


@pytest.fixture
def sample_pdf():
    return make_pdf(SAMPLE_PAGES)

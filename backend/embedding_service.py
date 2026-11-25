"""Embedding abstraction. Gemini is the implemented provider; add another by subclassing EmbeddingService."""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from config import Settings, settings as default_settings
from providers.base_provider import MissingKeyError, ProviderError, RateLimitError
from providers.gemini_provider import translate_gemini_error

log = logging.getLogger(__name__)
BATCH_SIZE = 50


class EmbeddingService(ABC):
    model: str

    @abstractmethod
    def embed_documents(self, texts: list[str], progress: Callable[[float], None] | None = None) -> np.ndarray:
        """Return an (n, d) float32 array, one row per text."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return a (d,) float32 vector."""


class GeminiEmbeddingService(EmbeddingService):
    def __init__(self, api_key: str, model: str, dim: int = 768, max_attempts: int = 4,
                 sleep: Callable[[float], None] = time.sleep):
        if not api_key:
            raise MissingKeyError("Gemini embeddings: API key missing")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model, self.dim, self._max_attempts, self._sleep = model, dim, max_attempts, sleep

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        for attempt in range(1, self._max_attempts + 1):
            try:
                resp = self._client.models.embed_content(model=self.model, contents=texts, config=config)
                vecs = np.asarray([e.values for e in resp.embeddings], dtype="float32")
                if vecs.shape[0] != len(texts):
                    raise ProviderError(f"Expected {len(texts)} embeddings, got {vecs.shape[0]}",
                                        "The embedding service returned an unexpected response.")
                return vecs
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                err = translate_gemini_error(exc)
                if isinstance(err, RateLimitError) and attempt < self._max_attempts:
                    delay = 2 ** attempt
                    log.warning("Embedding rate-limited; retry %d in %ss", attempt, delay)
                    self._sleep(delay)
                    continue
                raise err from exc
        raise RateLimitError("exhausted retries")  # pragma: no cover

    def embed_documents(self, texts, progress=None):
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        parts = []
        for i in range(0, len(texts), BATCH_SIZE):
            parts.append(self._embed(texts[i:i + BATCH_SIZE], "RETRIEVAL_DOCUMENT"))
            if progress:
                progress(min(1.0, (i + BATCH_SIZE) / len(texts)))
        return np.vstack(parts)

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def get_embedding_service(cfg: Settings | None = None) -> EmbeddingService:
    cfg = cfg or default_settings
    if cfg.embedding_provider != "gemini":
        raise ProviderError(f"Unsupported embedding provider {cfg.embedding_provider!r}",
                            f"Embedding provider '{cfg.embedding_provider}' is not supported. Use 'gemini'.")
    return GeminiEmbeddingService(cfg.gemini_api_key, cfg.gemini_embedding_model, cfg.embedding_dim)

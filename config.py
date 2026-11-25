"""Central configuration, loaded from environment variables (and .env if present)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    groq_api_key: str
    gemini_api_key: str
    groq_model: str
    gemini_model: str
    embedding_provider: str
    gemini_embedding_model: str
    top_k: int
    chunk_size: int
    chunk_overlap: int
    max_llm_retries: int
    session_ttl_minutes: int
    log_level: str
    embedding_dim: int
    max_pdf_mb: int
    max_pdf_pages: int
    max_context_chars: int
    quiz_review: bool
    ai_short_answer_grading: bool
    code_execution: str
    sandbox_memory_mb: int
    sandbox_image_python: str
    sandbox_image_cpp: str
    sandbox_image_java: str
    chat_history_messages: int
    chat_history_chars: int
    chat_context_chars: int
    chat_max_tokens: int

    def key_for(self, provider: str) -> str:
        return {"groq": self.groq_api_key, "gemini": self.gemini_api_key}.get(provider, "")

    def model_for(self, provider: str) -> str:
        return {"groq": self.groq_model, "gemini": self.gemini_model}.get(provider, "")


def load_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip(),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "gemini").strip().lower(),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        top_k=_int("TOP_K", 5),
        chunk_size=_int("CHUNK_SIZE", 1000),
        chunk_overlap=_int("CHUNK_OVERLAP", 120),
        max_llm_retries=_int("MAX_LLM_RETRIES", 2),
        session_ttl_minutes=_int("SESSION_TTL_MINUTES", 120),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        embedding_dim=_int("EMBEDDING_DIM", 768),
        max_pdf_mb=_int("MAX_PDF_MB", 25),
        max_pdf_pages=_int("MAX_PDF_PAGES", 400),
        max_context_chars=_int("MAX_CONTEXT_CHARS", 12000),
        quiz_review=_bool("QUIZ_REVIEW", True),
        ai_short_answer_grading=_bool("AI_SHORT_ANSWER_GRADING", True),
        code_execution=os.getenv("CODE_EXECUTION", "auto").strip().lower(),
        sandbox_memory_mb=_int("SANDBOX_MEMORY_MB", 128),
        sandbox_image_python=os.getenv("SANDBOX_IMAGE_PYTHON", "python:3.12-alpine").strip(),
        sandbox_image_cpp=os.getenv("SANDBOX_IMAGE_CPP", "gcc:13").strip(),
        sandbox_image_java=os.getenv("SANDBOX_IMAGE_JAVA", "eclipse-temurin:21-jdk").strip(),
        chat_history_messages=_int("CHAT_HISTORY_MESSAGES", 8),
        chat_history_chars=_int("CHAT_HISTORY_CHARS", 5000),
        chat_context_chars=_int("CHAT_CONTEXT_CHARS", 8000),
        chat_max_tokens=_int("CHAT_MAX_TOKENS", 2500),
    )


settings = load_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

"""Shared generate -> validate -> repair loop used by the quiz and coding generators."""
from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

from backend import prompt_manager
from backend.quiz_validator import QuizValidationError
from providers.base_provider import (BaseProvider, NetworkError, ProviderError, RateLimitError, UnavailableError)

log = logging.getLogger(__name__)
T = TypeVar("T")
Progress = Callable[[float, str], None]


class QuizGenerationError(Exception):
    """Carries a message that is safe to show to the student."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


def call_llm(provider: BaseProvider, prompt: str, system: str, max_tokens: int, sleep: Callable[[float], None] = time.sleep,
             temperature: float = 0.4, json_mode: bool = True) -> str:
    """One model call, retrying only on temporary unavailability (503)."""
    for attempt in range(3):
        try:
            return provider.generate(prompt, system=system, json_mode=json_mode, temperature=temperature, max_tokens=max_tokens)
        except UnavailableError:
            if attempt == 2:
                raise
            sleep(2 * (attempt + 1))
        except (RateLimitError, NetworkError):
            raise
    raise AssertionError("unreachable")  # pragma: no cover


def run_validated(provider: BaseProvider, prompt: str, system: str, validate: Callable[[str, bool], T], *, n: int, max_tokens: int,
                  attempts: int, noun: str = "quiz", sleep: Callable[[float], None] = time.sleep,
                  progress: Progress = lambda f, d="": None) -> T:
    """Call the model, validate, and on failure send the exact errors back for a bounded number of repairs.

    `validate(raw, is_last_attempt)` returns the result or raises QuizValidationError(errors).
    """
    raw, errors = "", []
    for attempt in range(1, attempts + 1):
        progress(0.2 + 0.7 * (attempt - 1) / attempts, "Generating" if attempt == 1 else f"Fixing problems (attempt {attempt})")
        call_prompt = prompt if attempt == 1 else prompt_manager.render(
            "repair_prompt", errors="\n".join(f"- {e}" for e in errors[:12]), n=n, previous=raw[:6000])
        try:
            raw = call_llm(provider, call_prompt, system, max_tokens, sleep)
        except (RateLimitError, NetworkError, UnavailableError) as exc:
            raise QuizGenerationError(exc.user_message) from exc
        except ProviderError as exc:
            if type(exc) is not ProviderError:  # auth / invalid model / missing key: retrying cannot help
                raise QuizGenerationError(exc.user_message) from exc
            errors, raw = ["The model failed to produce valid JSON."], ""
            log.warning("Provider error on attempt %d: %s", attempt, exc)
            continue
        try:
            return validate(raw, attempt == attempts)
        except QuizValidationError as exc:
            errors = exc.errors
            log.warning("Validation failed (attempt %d): %s", attempt, exc.errors[:3])
    raise QuizGenerationError(f"The AI could not produce a valid {noun} after several attempts. Please try again, "
                              "or reduce the number of questions. (" + "; ".join(errors[:2]) + ")")

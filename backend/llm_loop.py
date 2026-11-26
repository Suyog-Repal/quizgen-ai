"""Shared model-call loops used by the quiz and coding generators."""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from backend import prompt_manager
from backend.quiz_validator import QuizValidationError
from providers.base_provider import (BaseProvider, NetworkError, ProviderError, RateLimitError, UnavailableError)

log = logging.getLogger(__name__)
T = TypeVar("T")
Progress = Callable[[float, str], None]

BATCH_SIZE = 5  # questions requested per call: keeps each request inside free-tier per-minute token limits
RATE_LIMIT_WAIT_S = 20
MAX_RATE_LIMIT_WAITS = 2  # only used once some questions have already been accepted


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


def _failure(noun: str, errors: list[str]) -> QuizGenerationError:
    advice = "Please try again, ask for fewer questions, pick a specific unit or topic, or add more study material."
    if noun != "quiz":
        advice = "Please try again, or choose a different topic or difficulty."
    detail = "; ".join(errors[:2])
    return QuizGenerationError(f"The AI could not produce a valid {noun} after several attempts. {advice}"
                               + (f" (Last problem: {detail})" if detail else ""))


def run_validated(provider: BaseProvider, prompt: str, system: str, validate: Callable[[str, bool], T], *, n: int, max_tokens: int,
                  attempts: int, noun: str = "quiz", sleep: Callable[[float], None] = time.sleep,
                  progress: Progress = lambda f, d="": None) -> T:
    """Call the model for one indivisible item, and on failure send the exact errors back for a bounded number of repairs.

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
    raise _failure(noun, errors)


# ---------------------------------------------------------------- collecting a set of questions
@dataclass
class Batch:
    """What one model response contributed: questions that passed every check, and why others did not."""
    accepted: list = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    flagged: int = 0  # rejected by a second opinion (AI review / output trace), as opposed to a format problem


@dataclass
class Collected:
    questions: list
    had_problems: bool = False
    flagged: int = 0
    stopped: str = ""  # provider message if generation ended early


def collect_questions(provider: BaseProvider, system: str, *, n: int, prompt_for: Callable[[int], str],
                      check: Callable[[str, list, int], Batch], tokens_for: Callable[[int], int], retries: int, noun: str = "quiz",
                      sleep: Callable[[float], None] = time.sleep, progress: Progress = lambda f, d="": None) -> Collected:
    """Gather `n` valid questions over several calls, keeping every question that passed.

    Only questions returned by `check` are ever kept, so running out of attempts yields a shorter set (the caller must say so),
    never an unverified one. Raises QuizGenerationError if nothing at all passed.
    """
    budget = math.ceil(n / BATCH_SIZE) + max(0, retries)
    out = Collected([])
    errors: list[str] = []
    raw, calls, waits = "", 0, 0
    while len(out.questions) < n and calls < budget:
        need = min(n - len(out.questions), BATCH_SIZE)
        progress(0.15 + 0.8 * len(out.questions) / n,
                 "Generating" if not calls else f"Writing questions ({len(out.questions)} of {n} ready)")
        if errors and not out.questions:  # nothing usable yet: send the exact problems back with the previous answer
            prompt = prompt_for(need) + "\n\n" + prompt_manager.render(
                "repair_prompt", errors="\n".join(f"- {e}" for e in errors[:12]), n=need, previous=raw[:4000])
        elif calls:
            prompt = prompt_for(need) + "\n\n" + prompt_manager.render(
                "topup_prompt", n=need, errors="\n".join(f"- {e}" for e in errors[:8]) or "- none",
                accepted="\n".join(f"- {q.question[:160]}" for q in out.questions) or "- none yet")
        else:
            prompt = prompt_for(need)
        try:
            raw = call_llm(provider, prompt, system, tokens_for(need), sleep)
        except (RateLimitError, NetworkError, UnavailableError) as exc:
            if not out.questions:
                raise QuizGenerationError(exc.user_message) from exc
            if isinstance(exc, RateLimitError) and not exc.daily and waits < MAX_RATE_LIMIT_WAITS:
                waits += 1
                progress(0.15 + 0.8 * len(out.questions) / n, "Waiting for the provider's rate limit")
                sleep(RATE_LIMIT_WAIT_S)
                continue
            out.stopped = exc.user_message
            break
        except ProviderError as exc:
            if type(exc) is not ProviderError:
                if not out.questions:
                    raise QuizGenerationError(exc.user_message) from exc
                out.stopped = exc.user_message
                break
            calls += 1
            errors, raw, out.had_problems = ["The model failed to produce valid JSON."], "", True
            log.warning("Provider error on call %d: %s", calls, exc)
            continue
        calls += 1
        try:
            batch = check(raw, out.questions, need)
        except QuizValidationError as exc:
            batch = Batch(errors=exc.errors)
        out.questions += batch.accepted[:need]
        out.flagged += batch.flagged
        errors = batch.errors
        if errors:
            out.had_problems = True
            log.warning("Call %d: %d question(s) accepted, problems: %s", calls, len(batch.accepted), errors[:3])
    if not out.questions:
        raise _failure(noun, errors)
    return out


def shortfall_warnings(collected: Collected, n: int) -> list[str]:
    """Student-facing explanation when fewer questions than requested passed. Never quotes questions or answers."""
    missing = n - len(collected.questions)
    if missing <= 0:
        return []
    if collected.flagged:
        text = (f"{missing} question(s) were removed because the AI consistency review found a possible problem; this quiz has "
                "fewer questions than requested.")
    else:
        text = (f"Only {len(collected.questions)} of {n} questions passed the checks, so this quiz has fewer questions than "
                "requested.")
    if collected.stopped:
        text += f" Generation stopped early: {collected.stopped}"
    return [text]

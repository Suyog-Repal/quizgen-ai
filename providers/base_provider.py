"""Provider abstraction: quiz logic depends only on this interface."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod


class ProviderError(Exception):
    """Base error. `user_message` is safe to show in the UI; details go to logs."""

    user_message = "The AI provider returned an error. Please try again."

    def __init__(self, detail: str = "", user_message: str | None = None):
        super().__init__(detail or self.user_message)
        if user_message:
            self.user_message = user_message


class MissingKeyError(ProviderError):
    user_message = "No API key is configured for the selected provider. Add it to your environment (see .env.example)."


class AuthError(ProviderError):
    user_message = "The API key was rejected by the provider. Check that it is valid and active."


_DAILY_LIMIT = re.compile(r"per day|PerDay|\((?:TPD|RPD)\)|retry in \d+h", re.I)


class RateLimitError(ProviderError):
    user_message = "The provider's rate limit was reached. Please wait a moment and try again."
    daily_message = ("This AI provider's free daily limit (a rate limit) is used up. Switch to the other AI provider, or try "
                     "again later (it can take up to a day).")

    def __init__(self, detail: str = "", user_message: str | None = None):
        self.daily = bool(_DAILY_LIMIT.search(detail or ""))
        super().__init__(detail, user_message or (self.daily_message if self.daily else None))


class NetworkError(ProviderError):
    user_message = "Could not reach the AI provider. Check your internet connection and try again."


class UnavailableError(ProviderError):
    user_message = "The AI provider is temporarily busy. Please try again in a moment."


class InvalidModelError(ProviderError):
    user_message = "The configured model name is not available for this provider. Check the model setting."


class BaseProvider(ABC):
    name: str = "base"

    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise MissingKeyError(f"{self.name}: API key missing")
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: str = "",
        json_mode: bool = False,
        temperature: float = 0.4,
        max_tokens: int = 4096,
    ) -> str:
        """Return the model's text response. Raise a ProviderError subclass on failure."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return model IDs available to this key (used for connectivity checks)."""

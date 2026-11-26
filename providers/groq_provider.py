from __future__ import annotations

import logging

from providers.base_provider import (
    AuthError, BaseProvider, InvalidModelError, NetworkError, ProviderError, RateLimitError, UnavailableError,
)

log = logging.getLogger(__name__)


class GroqProvider(BaseProvider):
    name = "groq"

    def __init__(self, api_key: str, model: str):
        super().__init__(api_key, model)
        from groq import Groq

        # the client waits for the server's Retry-After on short per-minute limits before giving up
        self._client = Groq(api_key=api_key, max_retries=2, timeout=60)

    def _translate(self, exc: Exception) -> ProviderError:
        import groq

        log.error("Groq error: %r", exc)
        if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
            return AuthError(str(exc))
        if isinstance(exc, groq.RateLimitError):
            return RateLimitError(str(exc))
        if isinstance(exc, groq.NotFoundError):
            return InvalidModelError(str(exc))
        if isinstance(exc, groq.APIConnectionError):  # includes timeouts
            return NetworkError(str(exc))
        if isinstance(exc, groq.InternalServerError):
            return UnavailableError(str(exc))
        return ProviderError(str(exc))

    def generate(self, prompt, system="", json_mode=False, temperature=0.4, max_tokens=4096) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if "gpt-oss" in self.model:
            kwargs["reasoning_effort"] = "low"  # reasoning tokens otherwise consume the output budget
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - translated below
            raise self._translate(exc) from exc
        return resp.choices[0].message.content or ""

    def list_models(self) -> list[str]:
        try:
            return sorted(m.id for m in self._client.models.list().data)
        except Exception as exc:  # noqa: BLE001
            raise self._translate(exc) from exc

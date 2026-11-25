from __future__ import annotations

import logging

from providers.base_provider import (
    AuthError, BaseProvider, InvalidModelError, NetworkError, ProviderError, RateLimitError, UnavailableError,
)

log = logging.getLogger(__name__)


def translate_gemini_error(exc: Exception) -> ProviderError:
    """Map google-genai exceptions to our typed errors (shared with the embedding service)."""
    from google.genai import errors

    log.error("Gemini error: %r", exc)
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        text = str(exc).lower()
        if code == 429:
            return RateLimitError(str(exc))
        if code in (401, 403) or "api key" in text:
            return AuthError(str(exc))
        if code == 404:
            return InvalidModelError(str(exc))
        if code in (500, 502, 503, 504):
            return UnavailableError(str(exc))
        return ProviderError(str(exc))
    if isinstance(exc, (ConnectionError, TimeoutError)) or "connect" in str(exc).lower():
        return NetworkError(str(exc))
    return ProviderError(str(exc))


class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        super().__init__(api_key, model)
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def _translate(self, exc: Exception) -> ProviderError:
        return translate_gemini_error(exc)

    def generate(self, prompt, system="", json_mode=False, temperature=0.4, max_tokens=4096) -> str:
        from google.genai import types

        # Thinking tokens count against max_output_tokens and truncate answers, so keep them minimal.
        thinking = None
        if self.model.startswith("gemini-3"):
            thinking = types.ThinkingConfig(thinking_level="low")
        elif self.model.startswith("gemini-2.5-flash"):
            thinking = types.ThinkingConfig(thinking_budget=0)
        config = types.GenerateContentConfig(
            thinking_config=thinking,
            system_instruction=system or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json" if json_mode else None,
        )
        try:
            resp = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        except Exception as exc:  # noqa: BLE001
            raise self._translate(exc) from exc
        return resp.text or ""

    def list_models(self) -> list[str]:
        try:
            return sorted(m.name.removeprefix("models/") for m in self._client.models.list())
        except Exception as exc:  # noqa: BLE001
            raise self._translate(exc) from exc

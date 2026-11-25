from __future__ import annotations

from config import Settings, settings as default_settings
from providers.base_provider import BaseProvider, MissingKeyError, ProviderError

SUPPORTED = ("groq", "gemini")


def get_provider(name: str | None = None, cfg: Settings | None = None) -> BaseProvider:
    """Build the requested provider (defaults to LLM_PROVIDER). Never falls back silently."""
    cfg = cfg or default_settings
    name = (name or cfg.llm_provider).lower()
    if name not in SUPPORTED:
        raise ProviderError(
            f"Unknown provider {name!r}",
            f"Unknown LLM provider '{name}'. Use one of: {', '.join(SUPPORTED)}.",
        )
    key, model = cfg.key_for(name), cfg.model_for(name)
    if not key:
        raise MissingKeyError(f"{name}: API key missing")
    if name == "groq":
        from providers.groq_provider import GroqProvider

        return GroqProvider(key, model)
    from providers.gemini_provider import GeminiProvider

    return GeminiProvider(key, model)


def check_connection(name: str, cfg: Settings | None = None) -> tuple[bool, str]:
    """Return (ok, message) after a real call to the provider's model-list endpoint."""
    cfg = cfg or default_settings
    try:
        models = get_provider(name, cfg).list_models()
    except ProviderError as exc:
        return False, exc.user_message
    configured = cfg.model_for(name)
    found = configured in models
    note = "" if found else f" Warning: configured model '{configured}' was not in the provider's list."
    return True, f"Connected to {name}. {len(models)} models available.{note}"

import dataclasses

import pytest

from config import load_settings
from providers.base_provider import MissingKeyError, ProviderError
from providers.provider_factory import check_connection, get_provider


def cfg(**kw):
    return dataclasses.replace(load_settings(), **kw)


def test_missing_key_raises_friendly_error():
    with pytest.raises(MissingKeyError) as e:
        get_provider("groq", cfg(groq_api_key=""))
    assert "API key" in e.value.user_message


def test_unknown_provider():
    with pytest.raises(ProviderError):
        get_provider("openai", cfg())


def test_factory_builds_each_provider_without_network():
    assert get_provider("groq", cfg(groq_api_key="x")).name == "groq"
    assert get_provider("gemini", cfg(gemini_api_key="x")).name == "gemini"


def test_no_silent_fallback_between_providers():
    # Gemini key present, Groq selected without key -> must fail, not switch.
    with pytest.raises(MissingKeyError):
        get_provider(None, cfg(llm_provider="groq", groq_api_key="", gemini_api_key="g"))


def test_check_connection_reports_missing_key():
    ok, msg = check_connection("gemini", cfg(gemini_api_key=""))
    assert not ok and "API key" in msg

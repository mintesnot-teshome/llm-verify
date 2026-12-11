"""Tests for adapter creation and API key scoping."""

import pytest

from llm_verify.adapters import factory
from llm_verify.adapters.anthropic_adapter import AnthropicAdapter, _parse_anthropic_response
from llm_verify.adapters.openai_adapter import OpenAIAdapter
from llm_verify.config import Settings
from llm_verify.schemas.result import ModelConfig

SUSPECT_URL = "https://api.suspect.example.com/v1"


@pytest.fixture
def env_settings(monkeypatch):
    """Settings holding real-looking provider keys, as an operator's .env would."""
    settings = Settings(
        openai_api_key="env-openai-key",
        anthropic_api_key="env-anthropic-key",
        suspect_api_key="env-suspect-key",
        suspect_api_base_url=SUSPECT_URL,
        allowed_api_hosts="",
    )
    monkeypatch.setattr(factory, "get_settings", lambda: settings)
    return settings


def test_official_provider_uses_env_key_for_its_own_host(env_settings):
    adapter = factory.create_adapter(ModelConfig(model_name="gpt-4o", provider="openai"))

    assert isinstance(adapter, OpenAIAdapter)
    assert adapter.api_key == "env-openai-key"
    assert adapter.api_base_url == OpenAIAdapter.DEFAULT_BASE_URL


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_env_key_is_not_sent_to_another_allowed_host(env_settings, provider):
    config = ModelConfig(model_name="m", provider=provider, api_base_url=SUSPECT_URL)

    with pytest.raises(ValueError, match=f"Refusing to send {provider.upper()}_API_KEY"):
        factory.create_adapter(config)


def test_env_key_is_not_sent_to_other_providers_default_host(env_settings):
    config = ModelConfig(model_name="m", provider="openai", protocol="anthropic")

    with pytest.raises(ValueError, match="Refusing to send OPENAI_API_KEY"):
        factory.create_adapter(config)


def test_explicit_key_can_target_an_allowed_host(env_settings):
    config = ModelConfig(
        model_name="m",
        provider="openai",
        api_key="caller-supplied-key",
        api_base_url=SUSPECT_URL,
    )

    adapter = factory.create_adapter(config)

    assert adapter.api_key == "caller-supplied-key"


def test_suspect_env_key_goes_to_configured_suspect_host(env_settings):
    adapter = factory.create_adapter(ModelConfig(model_name="m", provider="suspect"))

    assert isinstance(adapter, AnthropicAdapter)
    assert adapter.api_key == "env-suspect-key"
    assert adapter.api_base_url == SUSPECT_URL


def test_suspect_env_key_is_not_sent_to_other_hosts(env_settings):
    env_settings.allowed_api_hosts = "localhost"
    config = ModelConfig(
        model_name="m",
        provider="suspect",
        api_base_url="http://localhost:11434/v1",
    )

    with pytest.raises(ValueError, match="Refusing to send SUSPECT_API_KEY"):
        factory.create_adapter(config)


def test_anthropic_response_reports_total_tokens():
    data = {
        "content": [{"type": "text", "text": "hello"}],
        "usage": {"input_tokens": 12, "output_tokens": 30},
    }

    response = _parse_anthropic_response(data, latency_ms=5.0)

    assert response.text == "hello"
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 30
    assert response.total_tokens == 42


def test_anthropic_response_without_usage_has_no_total():
    response = _parse_anthropic_response({"content": []}, latency_ms=5.0)

    assert response.total_tokens is None


def test_factory_passes_retry_and_timeout_settings(monkeypatch):
    settings = Settings(benchmark_max_retries=4, benchmark_timeout=45)
    monkeypatch.setattr(factory, "get_settings", lambda: settings)

    adapter = factory.create_adapter(
        ModelConfig(model_name="gpt-4o", provider="openai", api_key="test-key")
    )

    assert adapter.max_retries == 4
    assert adapter.timeout == 45

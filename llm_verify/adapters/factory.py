"""Factory for creating model adapters from configuration."""

from urllib.parse import urlsplit

from llm_verify.adapters.anthropic_adapter import AnthropicAdapter
from llm_verify.adapters.base import ModelAdapter
from llm_verify.adapters.generic_adapter import GenericAdapter
from llm_verify.adapters.openai_adapter import OpenAIAdapter
from llm_verify.config import Settings, get_settings
from llm_verify.schemas.result import ModelConfig
from llm_verify.security import validate_outbound_api_url

_ADAPTER_MAP: dict[str, type[ModelAdapter]] = {
    "openai": OpenAIAdapter,
    "anthropic": AnthropicAdapter,
    "generic": GenericAdapter,
}

# Default protocol for each provider (used when ModelConfig.protocol is empty)
_DEFAULT_PROTOCOL: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "suspect": "anthropic",
    "generic": "openai",
}

# The only host each official provider's environment key may be sent to.
_OFFICIAL_KEY_HOSTS: dict[str, str] = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
}


def create_adapter(config: ModelConfig, timeout: int | None = None) -> ModelAdapter:
    """Create a model adapter from a ModelConfig schema.

    Args:
        config: The model configuration with provider, name, key, and URL.
        timeout: Override the default timeout (seconds).

    Returns:
        An initialized ModelAdapter ready to use.

    Raises:
        ValueError: If the provider is not recognized, the URL is not trusted,
            or an environment API key would be sent to a host it does not belong to.
    """
    protocol = config.protocol or _DEFAULT_PROTOCOL.get(config.provider, "openai")
    adapter_cls = _ADAPTER_MAP.get(protocol)
    if adapter_cls is None:
        msg = f"Unknown protocol: {protocol!r}. Choose from: {list(_ADAPTER_MAP.keys())}"
        raise ValueError(msg)

    settings = get_settings()
    api_base_url = _resolve_base_url(config, settings)
    if api_base_url:
        validate_outbound_api_url(api_base_url, settings)
    effective_url = api_base_url or getattr(adapter_cls, "DEFAULT_BASE_URL", "")
    api_key = _resolve_api_key(config, settings, effective_url)
    effective_timeout = timeout or settings.benchmark_timeout

    return adapter_cls(
        model_name=config.model_name,
        api_key=api_key,
        api_base_url=api_base_url,
        timeout=effective_timeout,
        temperature=config.temperature,
        max_retries=settings.benchmark_max_retries,
    )


def _resolve_api_key(config: ModelConfig, settings: Settings, effective_url: str) -> str:
    """Resolve the API key from config or fall back to environment settings.

    A key from the environment is only used when the request is going to the
    host that key belongs to. Otherwise a caller could point an "openai" or
    "anthropic" config at another allowed host (such as the suspect reseller)
    and have the operator's real provider key sent there.
    """
    if config.api_key:
        return config.api_key

    if config.provider == "generic":
        return ""

    if config.provider == "suspect":
        env_key = settings.suspect_api_key
        expected_host = _host(settings.suspect_api_base_url)
        env_name = "SUSPECT_API_KEY"
    else:
        env_key = settings.openai_api_key if config.provider == "openai" else settings.anthropic_api_key
        expected_host = _OFFICIAL_KEY_HOSTS.get(config.provider)
        env_name = f"{config.provider.upper()}_API_KEY"

    if not env_key:
        return ""

    target_host = _host(effective_url)
    if expected_host is None or target_host != expected_host:
        msg = (
            f"Refusing to send {env_name} to {target_host or 'an unknown host'!r}; "
            f"it is only used for {expected_host or 'its configured host'!r}. "
            "Pass api_key explicitly in the model config to use a different key."
        )
        raise ValueError(msg)
    return env_key


def _resolve_base_url(config: ModelConfig, settings: Settings) -> str:
    """Resolve the base URL from config or fall back to environment settings."""
    if config.api_base_url:
        return config.api_base_url

    if config.provider == "suspect":
        return settings.suspect_api_base_url
    return ""


def _host(url: str) -> str | None:
    """Return the normalized hostname of a URL, or None if it has none."""
    if not url:
        return None
    try:
        hostname = urlsplit(url).hostname
    except ValueError:
        return None
    return hostname.lower().rstrip(".") if hostname else None

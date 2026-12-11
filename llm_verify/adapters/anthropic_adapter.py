"""Anthropic adapter — talks to the Anthropic Messages API."""

from typing import Any

from llm_verify.adapters.base import (
    DEFAULT_TIMEOUT_SECONDS,
    CompletionResponse,
    ModelAdapter,
    sum_tokens,
    text_field,
)


class AnthropicAdapter(ModelAdapter):
    """Adapter for the Anthropic Messages API."""

    DEFAULT_BASE_URL = "https://api.anthropic.com"
    API_VERSION = "2023-06-01"

    def __init__(
        self,
        model_name: str = "claude-sonnet-4-20250514",
        api_key: str = "",
        api_base_url: str = "",
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        temperature: float | None = None,
        max_retries: int = 0,
    ) -> None:
        base = api_base_url or self.DEFAULT_BASE_URL
        super().__init__(model_name, api_key, base, timeout, temperature, max_retries)

    def _build_headers(self) -> dict[str, str]:
        """Build Anthropic-specific headers."""
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.API_VERSION,
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return f"{self.api_base_url}/v1/messages"

    def _build_request(self, prompt: str, system_prompt: str) -> dict[str, Any]:
        return _build_payload(self.model_name, prompt, system_prompt, self.temperature)

    def _stream_options(self) -> dict[str, Any]:
        return {"stream": True}

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> CompletionResponse:
        return _parse_anthropic_response(data, latency_ms)

    def _parse_stream(
        self,
        events: list[dict[str, Any]],
        latency_ms: float,
        first_token_ms: float | None,
    ) -> CompletionResponse:
        return _parse_anthropic_stream(events, latency_ms, first_token_ms)

    def _event_text(self, event: dict[str, Any]) -> str:
        return _anthropic_event_text(event)


def _build_payload(
    model: str,
    prompt: str,
    system_prompt: str,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Build the Anthropic Messages API payload."""
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        payload["system"] = system_prompt
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def _parse_anthropic_response(data: dict[str, Any], latency_ms: float) -> CompletionResponse:
    """Parse an Anthropic Messages API response."""
    content_blocks = data.get("content") or []
    text = "".join(block.get("text", "") for block in content_blocks if block.get("type") == "text")
    usage = data.get("usage") or {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")

    return CompletionResponse(
        text=text,
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        # Anthropic reports no total; derive it so token-usage comparisons work
        # instead of always scoring as "missing data".
        total_tokens=sum_tokens(input_tokens, output_tokens),
        latency_ms=latency_ms,
        raw_response=data,
        response_model=text_field(data, "model"),
        response_id=text_field(data, "id"),
    )


def _anthropic_event_text(event: dict[str, Any]) -> str:
    """Text carried by a ``content_block_delta`` event."""
    if event.get("type") != "content_block_delta":
        return ""
    delta = event.get("delta") or {}
    text = delta.get("text") if delta.get("type") == "text_delta" else None
    return text if isinstance(text, str) else ""


def _parse_anthropic_stream(
    events: list[dict[str, Any]],
    latency_ms: float,
    first_token_ms: float | None,
) -> CompletionResponse:
    """Assemble a reply from Anthropic stream events."""
    message: dict[str, Any] = {}
    input_tokens: object = None
    output_tokens: object = None
    parts: list[str] = []

    for event in events:
        kind = event.get("type")
        if kind == "error":
            detail = event.get("error") or {}
            return CompletionResponse(
                text="",
                latency_ms=latency_ms,
                error=f"Stream error: {detail.get('message', detail)}",
            )
        if kind == "message_start":
            message = event.get("message") or {}
            usage = message.get("usage") or {}
            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
        elif kind == "message_delta":
            output_tokens = (event.get("usage") or {}).get("output_tokens", output_tokens)
        else:
            parts.append(_anthropic_event_text(event))

    return CompletionResponse(
        text="".join(parts),
        prompt_tokens=input_tokens if isinstance(input_tokens, int) else None,
        completion_tokens=output_tokens if isinstance(output_tokens, int) else None,
        total_tokens=sum_tokens(input_tokens, output_tokens),
        latency_ms=latency_ms,
        response_model=text_field(message, "model"),
        response_id=text_field(message, "id"),
        first_token_ms=first_token_ms,
    )

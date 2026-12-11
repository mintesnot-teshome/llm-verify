"""OpenAI adapter — talks to the official OpenAI API."""

from typing import Any

from llm_verify.adapters.base import (
    DEFAULT_TIMEOUT_SECONDS,
    CompletionResponse,
    ModelAdapter,
    text_field,
)


class OpenAIAdapter(ModelAdapter):
    """Adapter for the official OpenAI Chat Completions API."""

    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: str = "",
        api_base_url: str = "",
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        temperature: float | None = None,
        max_retries: int = 0,
    ) -> None:
        base = api_base_url or self.DEFAULT_BASE_URL
        super().__init__(model_name, api_key, base, timeout, temperature, max_retries)

    def _build_headers(self) -> dict[str, str]:
        """Build OpenAI-style Bearer token headers."""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return f"{self.api_base_url}/chat/completions"

    def _build_request(self, prompt: str, system_prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": _build_messages(prompt, system_prompt),
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        return payload

    def _stream_options(self) -> dict[str, Any]:
        # Without include_usage a streamed reply carries no token counts.
        return {"stream": True, "stream_options": {"include_usage": True}}

    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> CompletionResponse:
        return _parse_openai_response(data, latency_ms)

    def _parse_stream(
        self,
        events: list[dict[str, Any]],
        latency_ms: float,
        first_token_ms: float | None,
    ) -> CompletionResponse:
        return _parse_openai_stream(events, latency_ms, first_token_ms)

    def _event_text(self, event: dict[str, Any]) -> str:
        return _openai_event_text(event)


def _build_messages(prompt: str, system_prompt: str) -> list[dict[str, str]]:
    """Build the messages array for OpenAI chat completions."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _token_count(usage: dict[str, Any], key: str) -> int | None:
    value = usage.get(key)
    return value if isinstance(value, int) else None


def _parse_openai_response(data: dict[str, Any], latency_ms: float) -> CompletionResponse:
    """Parse an OpenAI-format chat completion response."""
    usage = data.get("usage") or {}
    choices = data.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    # Content is null when the model answers with a tool call or a refusal.
    content = message.get("content")

    return CompletionResponse(
        text=content if isinstance(content, str) else "",
        prompt_tokens=_token_count(usage, "prompt_tokens"),
        completion_tokens=_token_count(usage, "completion_tokens"),
        total_tokens=_token_count(usage, "total_tokens"),
        latency_ms=latency_ms,
        raw_response=data,
        response_model=text_field(data, "model"),
        response_id=text_field(data, "id"),
    )


def _openai_event_text(event: dict[str, Any]) -> str:
    """Text carried by one chat-completion chunk."""
    choices = event.get("choices") or []
    if not choices:
        return ""
    content = (choices[0].get("delta") or {}).get("content")
    return content if isinstance(content, str) else ""


def _parse_openai_stream(
    events: list[dict[str, Any]],
    latency_ms: float,
    first_token_ms: float | None,
) -> CompletionResponse:
    """Assemble a reply from OpenAI-format stream chunks."""
    usage: dict[str, Any] = {}
    response_model: str | None = None
    response_id: str | None = None
    parts: list[str] = []

    for event in events:
        error = event.get("error")
        if error:
            detail = error.get("message", error) if isinstance(error, dict) else error
            return CompletionResponse(
                text="",
                latency_ms=latency_ms,
                error=f"Stream error: {detail}",
            )
        response_model = response_model or text_field(event, "model")
        response_id = response_id or text_field(event, "id")
        usage = event.get("usage") or usage
        parts.append(_openai_event_text(event))

    return CompletionResponse(
        text="".join(parts),
        prompt_tokens=_token_count(usage, "prompt_tokens"),
        completion_tokens=_token_count(usage, "completion_tokens"),
        total_tokens=_token_count(usage, "total_tokens"),
        latency_ms=latency_ms,
        response_model=response_model,
        response_id=response_id,
        first_token_ms=first_token_ms,
    )

"""Abstract base adapter defining the interface all AI provider adapters must implement."""

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Long answers from the largest models can take well over half a minute.
DEFAULT_TIMEOUT_SECONDS = 120
# A host that does not answer at all should fail quickly, not after the full timeout.
_CONNECT_TIMEOUT_SECONDS = 10.0
# Statuses worth sending the same request again for: rate limits and temporary
# server trouble (529 is Anthropic's "overloaded").
_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
# Failures before any answer arrived. Read timeouts are left out: the request
# already waited the full timeout once, and repeating it multiplies that wait.
_RETRY_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError)
# Longest wait before one retry, whatever the endpoint's Retry-After header asks.
_MAX_RETRY_WAIT_SECONDS = 30.0
# Statuses that mean "this endpoint will not stream this request". The probe is
# then sent again without streaming, so the answer is still collected.
_STREAM_REJECTED_STATUSES = frozenset({400, 404, 405, 415, 422, 501})
# What a reply that is not shaped like the provider's format raises while parsing.
_MALFORMED = (ValueError, KeyError, TypeError, IndexError, AttributeError)


@dataclass(frozen=True)
class CompletionResponse:
    """Standardized response from any AI model adapter."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    raw_response: dict[str, Any] | None = None
    error: str | None = None
    # What the API itself says it served; compared with the requested model.
    response_model: str | None = None
    response_id: str | None = None
    # Time until the first piece of text arrived; only measured when streaming.
    first_token_ms: float | None = None
    # Times the request was sent again after a rate limit or temporary failure.
    retries: int = 0

    @property
    def is_error(self) -> bool:
        """Check if the response contains an error."""
        return self.error is not None


@dataclass(frozen=True)
class _Attempt:
    """One request, and whether sending it again could help."""

    response: CompletionResponse
    retryable: bool = False
    retry_after: float | None = None


def text_field(data: dict[str, Any], key: str) -> str | None:
    """Return ``data[key]`` when it is a non-empty string, otherwise None."""
    value = data.get(key)
    return value if isinstance(value, str) and value else None


def sum_tokens(input_tokens: object, output_tokens: object) -> int | None:
    """Add input and output tokens when the API reported both."""
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return input_tokens + output_tokens
    return None


def parse_sse_line(line: str) -> dict[str, Any] | None:
    """Decode one server-sent-events line into its JSON object, if it carries one."""
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        event = json.loads(payload)
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _error(start: float, message: str) -> CompletionResponse:
    return CompletionResponse(text="", latency_ms=_elapsed_ms(start), error=message)


# An error page can be megabytes of HTML; only the start is worth keeping.
_MAX_ERROR_BODY_CHARS = 2000


def _describe_http_error(exc: httpx.HTTPStatusError) -> str:
    body = exc.response.text[:_MAX_ERROR_BODY_CHARS]
    return f"HTTP {exc.response.status_code}: {body}"


def _describe_request_error(exc: httpx.RequestError) -> str:
    """Describe a failed request, always naming the kind of failure.

    Timeouts usually carry no message of their own, so without the exception
    name the stored error would be an empty "Request failed:".
    """
    detail = str(exc).strip()
    name = type(exc).__name__
    return f"Request failed: {name}: {detail}" if detail else f"Request failed: {name}"


def _failed_status(start: float, exc: httpx.HTTPStatusError) -> _Attempt:
    return _Attempt(
        _error(start, _describe_http_error(exc)),
        retryable=exc.response.status_code in _RETRY_STATUSES,
        retry_after=_retry_after_seconds(exc.response),
    )


def _failed_request(start: float, exc: httpx.RequestError) -> _Attempt:
    return _Attempt(
        _error(start, _describe_request_error(exc)),
        retryable=isinstance(exc, _RETRY_ERRORS),
    )


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Read a Retry-After header given in seconds; dates and junk are ignored."""
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if seconds >= 0 else None

class ModelAdapter(ABC):
    """Abstract base class for AI model adapters.

    Each provider (OpenAI, Anthropic, generic OpenAI-compatible) implements
    the request and response format; sending, timing, streaming and error
    handling live here so the benchmark runner can treat them uniformly.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        api_base_url: str,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        temperature: float | None = None,
        max_retries: int = 0,
        retry_backoff: float = 1.0,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        # Seconds before the first retry; doubled for each one after it.
        self.retry_backoff = retry_backoff
        # Set to False by the first refused streamed request, so that later
        # probes are not each sent twice.
        self._streams = True
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the shared HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    self.timeout,
                    connect=min(float(self.timeout), _CONNECT_TIMEOUT_SECONDS),
                ),
                headers=self._build_headers(),
                follow_redirects=False,
            )
        return self._client

    @abstractmethod
    def _build_headers(self) -> dict[str, str]:
        """Build authentication headers for this provider."""

    @abstractmethod
    def _endpoint(self) -> str:
        """URL that completion requests are posted to."""

    @abstractmethod
    def _build_request(self, prompt: str, system_prompt: str) -> dict[str, Any]:
        """Build the request body for one prompt."""

    @abstractmethod
    def _stream_options(self) -> dict[str, Any]:
        """Extra request fields that ask this provider to stream the reply."""

    @abstractmethod
    def _parse_response(self, data: dict[str, Any], latency_ms: float) -> CompletionResponse:
        """Parse a complete (non-streamed) reply."""

    @abstractmethod
    def _parse_stream(
        self,
        events: list[dict[str, Any]],
        latency_ms: float,
        first_token_ms: float | None,
    ) -> CompletionResponse:
        """Assemble a reply from the events of a streamed response."""

    @abstractmethod
    def _event_text(self, event: dict[str, Any]) -> str:
        """Text carried by one stream event, or an empty string."""

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        stream: bool = False,
    ) -> CompletionResponse:
        """Send a prompt and return a standardized response.

        Args:
            prompt: The user message to send.
            system_prompt: Optional system instruction.
            stream: Ask for a streamed reply so the time to the first token can
                be measured. Falls back to a normal request when the endpoint
                does not stream.

        A rate limit, a temporary server error or a failed connection is
        retried up to ``max_retries`` times. The latency reported is that of
        the request that was finally answered, without the waiting.

        Returns:
            A CompletionResponse with the model's reply and metadata.
        """
        retries = 0
        while True:
            attempt = await self._attempt(prompt, system_prompt, stream)
            if not attempt.retryable or retries >= self.max_retries:
                break
            wait = self._retry_wait(retries, attempt.retry_after)
            logger.info(
                "Retrying %s in %.1fs after: %s",
                self.model_name,
                wait,
                (attempt.response.error or "")[:80],
            )
            await asyncio.sleep(wait)
            retries += 1
        return replace(attempt.response, retries=retries) if retries else attempt.response

    async def _attempt(self, prompt: str, system_prompt: str, stream: bool) -> _Attempt:
        """Send the request once, streamed when asked for and supported."""
        if stream and self._streams:
            streamed = await self._complete_streaming(prompt, system_prompt)
            if streamed is not None:
                return streamed
            self._streams = False
        return await self._complete_blocking(prompt, system_prompt)

    def _retry_wait(self, retries: int, retry_after: float | None) -> float:
        """Seconds to wait before the next retry."""
        backoff: float = self.retry_backoff * float(2**retries)
        wait = retry_after if retry_after is not None else backoff
        return min(wait, _MAX_RETRY_WAIT_SECONDS)

    async def _complete_blocking(self, prompt: str, system_prompt: str) -> _Attempt:
        client = await self._get_client()
        start = time.perf_counter()
        try:
            response = await client.post(
                self._endpoint(),
                json=self._build_request(prompt, system_prompt),
            )
            latency_ms = _elapsed_ms(start)
            response.raise_for_status()
            return _Attempt(self._parse_response(response.json(), latency_ms))
        except httpx.HTTPStatusError as exc:
            return _failed_status(start, exc)
        except httpx.RequestError as exc:
            return _failed_request(start, exc)
        except _MALFORMED as exc:
            return _Attempt(_error(start, f"Malformed response: {exc}"))

    async def _complete_streaming(
        self,
        prompt: str,
        system_prompt: str,
    ) -> _Attempt | None:
        """Send one streamed request.

        Returns:
            The attempt, or None when the endpoint did not stream (it rejected
            the request, or answered with a plain body), in which case the
            caller repeats the probe without streaming.
        """
        payload = {**self._build_request(prompt, system_prompt), **self._stream_options()}
        client = await self._get_client()
        start = time.perf_counter()
        events: list[dict[str, Any]] = []
        first_token_ms: float | None = None
        try:
            async with client.stream("POST", self._endpoint(), json=payload) as response:
                if response.status_code in _STREAM_REJECTED_STATUSES:
                    return None
                if response.is_error:
                    await response.aread()
                    response.raise_for_status()
                async for line in response.aiter_lines():
                    event = parse_sse_line(line)
                    if event is None:
                        continue
                    if first_token_ms is None and self._event_text(event):
                        first_token_ms = _elapsed_ms(start)
                    events.append(event)
            if not events:
                return None
            return _Attempt(self._parse_stream(events, _elapsed_ms(start), first_token_ms))
        except httpx.HTTPStatusError as exc:
            return _failed_status(start, exc)
        except httpx.RequestError as exc:
            return _failed_request(start, exc)
        except _MALFORMED as exc:
            return _Attempt(_error(start, f"Malformed response: {exc}"))

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> "ModelAdapter":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

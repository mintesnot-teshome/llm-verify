"""Tests for streamed probes, the non-streaming fallback, and request options."""

import json

import httpx

from llm_verify.adapters.anthropic_adapter import AnthropicAdapter
from llm_verify.adapters.base import ModelAdapter, parse_sse_line
from llm_verify.adapters.generic_adapter import GenericAdapter


def _sse(*events: dict[str, object]) -> bytes:
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return "".join(lines).encode() + b"data: [DONE]\n\n"


def _use_transport(adapter: ModelAdapter, transport: httpx.MockTransport) -> None:
    adapter._client = httpx.AsyncClient(transport=transport)


def _generic(**kwargs: object) -> GenericAdapter:
    return GenericAdapter(
        model_name="gpt-4o",
        api_key="test-key",
        api_base_url="https://reseller.example/v1",
        **kwargs,
    )


OPENAI_STREAM = _sse(
    {"id": "chatcmpl-1", "model": "gpt-4o-2024-08-06", "choices": [{"delta": {"role": "a"}}]},
    {"id": "chatcmpl-1", "choices": [{"delta": {"content": "Hel"}}]},
    {"id": "chatcmpl-1", "choices": [{"delta": {"content": "lo"}}]},
    {
        "id": "chatcmpl-1",
        "choices": [],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
    },
)

ANTHROPIC_STREAM = _sse(
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "model": "claude-opus-4-20250514",
            "usage": {"input_tokens": 12, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "ping"},
    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi "}},
    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "there"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
    {"type": "message_stop"},
)


def test_sse_lines_without_json_are_skipped() -> None:
    assert parse_sse_line("event: ping") is None
    assert parse_sse_line("data: [DONE]") is None
    assert parse_sse_line("data: not json") is None
    assert parse_sse_line('data: {"a": 1}') == {"a": 1}


async def test_openai_stream_is_assembled_and_timed() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=OPENAI_STREAM)

    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say hello", stream=True)

    assert response.error is None
    assert response.text == "Hello"
    assert response.prompt_tokens == 9
    assert response.total_tokens == 11
    assert response.response_model == "gpt-4o-2024-08-06"
    assert response.response_id == "chatcmpl-1"
    assert response.first_token_ms is not None
    assert response.latency_ms is not None
    assert response.first_token_ms <= response.latency_ms
    assert requests[0]["stream"] is True
    assert requests[0]["stream_options"] == {"include_usage": True}


async def test_anthropic_stream_is_assembled_and_timed() -> None:
    adapter = AnthropicAdapter(model_name="claude-opus-4-20250514", api_key="k")
    _use_transport(
        adapter,
        httpx.MockTransport(lambda request: httpx.Response(200, content=ANTHROPIC_STREAM)),
    )

    response = await adapter.complete("Say hi", stream=True)

    assert response.error is None
    assert response.text == "Hi there"
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 5
    assert response.total_tokens == 17
    assert response.response_model == "claude-opus-4-20250514"
    assert response.response_id == "msg_1"
    assert response.first_token_ms is not None


async def test_endpoint_that_rejects_streaming_is_probed_normally() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("stream"):
            return httpx.Response(400, json={"error": "stream is not supported"})
        return httpx.Response(
            200,
            json={"id": "c1", "model": "gpt-4o", "choices": [{"message": {"content": "ok"}}]},
        )

    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say ok", stream=True)

    assert response.error is None
    assert response.text == "ok"
    assert response.first_token_ms is None
    assert len(bodies) == 2
    assert "stream" not in bodies[1]


async def test_plain_reply_to_a_stream_request_falls_back() -> None:
    reply = {"id": "c1", "model": "gpt-4o", "choices": [{"message": {"content": "ok"}}]}
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=reply)

    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say ok", stream=True)

    assert response.text == "ok"
    assert response.first_token_ms is None
    assert calls == 2


async def test_auth_failure_while_streaming_is_reported_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text="invalid api key")

    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say ok", stream=True)

    assert response.error == "HTTP 401: invalid api key"
    assert calls == 1


async def test_error_event_inside_a_stream_is_an_error() -> None:
    body = _sse({"error": {"message": "model overloaded"}})
    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(lambda request: httpx.Response(200, content=body)))

    response = await adapter.complete("Say ok", stream=True)

    assert response.error == "Stream error: model overloaded"


async def test_malformed_reply_is_an_error_not_a_crash() -> None:
    adapter = _generic()
    _use_transport(
        adapter,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": "nope"})),
    )

    response = await adapter.complete("Say ok")

    assert response.error is not None
    assert response.error.startswith("Malformed response")


async def test_null_content_is_an_empty_answer() -> None:
    reply = {"choices": [{"message": {"content": None}}], "usage": None}
    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(lambda request: httpx.Response(200, json=reply)))

    response = await adapter.complete("Say ok")

    assert response.error is None
    assert response.text == ""


async def test_temperature_is_sent_only_when_set() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    unset = _generic()
    _use_transport(unset, httpx.MockTransport(handler))
    await unset.complete("Say ok")

    fixed = _generic(temperature=0.0)
    _use_transport(fixed, httpx.MockTransport(handler))
    await fixed.complete("Say ok")

    assert "temperature" not in bodies[0]
    assert bodies[1]["temperature"] == 0.0


async def test_anthropic_temperature_is_sent_when_set() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

    adapter = AnthropicAdapter(model_name="claude-opus-4-20250514", api_key="k", temperature=0.0)
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say ok")

    assert response.text == "ok"
    assert bodies[0]["temperature"] == 0.0


async def test_timeout_is_named_even_when_it_carries_no_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say ok")

    assert response.error == "Request failed: ReadTimeout"


async def test_connection_error_keeps_its_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    adapter = _generic()
    _use_transport(adapter, httpx.MockTransport(handler))

    response = await adapter.complete("Say ok")

    assert response.error == "Request failed: ConnectError: connection refused"


async def test_long_error_page_is_cut_short() -> None:
    adapter = _generic()
    _use_transport(
        adapter,
        httpx.MockTransport(lambda request: httpx.Response(502, text="x" * 50_000)),
    )

    response = await adapter.complete("Say ok")

    assert response.error is not None
    assert response.error.startswith("HTTP 502: xxx")
    assert len(response.error) == len("HTTP 502: ") + 2000

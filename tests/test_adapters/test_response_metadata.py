"""Tests for the model name and id each API reports in its own response."""

from llm_verify.adapters.anthropic_adapter import _parse_anthropic_response
from llm_verify.adapters.openai_adapter import _parse_openai_response


def test_anthropic_response_metadata_is_captured() -> None:
    data = {"id": "msg_01abc", "model": "claude-opus-4-20250514", "content": [], "usage": {}}

    response = _parse_anthropic_response(data, latency_ms=1.0)

    assert response.response_model == "claude-opus-4-20250514"
    assert response.response_id == "msg_01abc"


def test_openai_response_metadata_is_captured() -> None:
    data = {
        "id": "chatcmpl-123",
        "model": "gpt-4o-2024-08-06",
        "choices": [{"message": {"content": "hi"}}],
        "usage": {},
    }

    response = _parse_openai_response(data, latency_ms=1.0)

    assert response.response_model == "gpt-4o-2024-08-06"
    assert response.response_id == "chatcmpl-123"


def test_missing_or_malformed_metadata_is_none() -> None:
    response = _parse_anthropic_response({"model": 5, "content": []}, latency_ms=1.0)

    assert response.response_model is None
    assert response.response_id is None

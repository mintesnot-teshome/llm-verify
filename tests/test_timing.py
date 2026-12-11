"""Tests for the timing measurements taken from streamed probes."""

from types import SimpleNamespace

from llm_verify.services.timing import (
    avg_first_token_ms,
    speed_note,
    streamed_tokens_per_second,
)


def _probe(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "response_text": "x" * 400,
        "error_message": None,
        "latency_ms": 2_500.0,
        "first_token_ms": 500.0,
        "completion_tokens": 100,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_no_streamed_probes_means_no_measurement() -> None:
    results = [_probe(first_token_ms=None)]

    assert avg_first_token_ms(results) is None
    assert streamed_tokens_per_second(results) is None


def test_first_token_average_skips_failed_probes() -> None:
    results = [
        _probe(first_token_ms=400.0),
        _probe(first_token_ms=600.0),
        _probe(first_token_ms=9_000.0, error_message="HTTP 500"),
    ]

    assert avg_first_token_ms(results) == 500.0


def test_speed_excludes_the_wait_for_the_first_token() -> None:
    # 100 tokens in the 2.0 seconds after the first token arrived.
    assert streamed_tokens_per_second([_probe()]) == 50.0


def test_speed_is_estimated_from_length_without_usage() -> None:
    # 400 characters is about 100 tokens.
    assert streamed_tokens_per_second([_probe(completion_tokens=None)]) == 50.0


def test_speed_note_needs_both_runs_streamed() -> None:
    streamed = [_probe()]
    plain = [_probe(first_token_ms=None)]

    assert speed_note(streamed, plain) is None
    note = speed_note(streamed, streamed)
    assert note is not None
    assert "50.0 tokens/s" in note

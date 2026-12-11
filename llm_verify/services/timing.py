"""Timing measurements taken from streamed probes."""

from llm_verify.models.result import BenchmarkResult

# Used to estimate output tokens when an endpoint reports no usage.
_CHARS_PER_TOKEN = 4.0


def avg_first_token_ms(results: list[BenchmarkResult]) -> float | None:
    """Average time to the first streamed text, or None when nothing streamed."""
    times = [
        r.first_token_ms for r in results if r.first_token_ms is not None and not r.error_message
    ]
    return round(sum(times) / len(times), 2) if times else None


def streamed_tokens_per_second(results: list[BenchmarkResult]) -> float | None:
    """Generation speed once text starts arriving, across streamed probes.

    Leaving out the wait for the first token removes queueing and connection
    setup, so this is closer to the speed of the model itself than a rate
    computed from total latency.

    Returns:
        Output tokens per second, or None when no probe was streamed.
    """
    total_tokens = 0.0
    total_seconds = 0.0
    for r in results:
        if r.error_message or not r.response_text:
            continue
        if r.first_token_ms is None or r.latency_ms is None:
            continue
        seconds = (r.latency_ms - r.first_token_ms) / 1000
        if seconds <= 0:
            continue
        total_tokens += r.completion_tokens or len(r.response_text) / _CHARS_PER_TOKEN
        total_seconds += seconds
    if total_seconds <= 0:
        return None
    return round(total_tokens / total_seconds, 2)


def speed_note(baseline: list[BenchmarkResult], suspect: list[BenchmarkResult]) -> str | None:
    """Describe both runs' streamed speed side by side, when both were streamed."""
    baseline_rate = streamed_tokens_per_second(baseline)
    suspect_rate = streamed_tokens_per_second(suspect)
    baseline_first = avg_first_token_ms(baseline)
    suspect_first = avg_first_token_ms(suspect)
    if baseline_rate is None or suspect_rate is None:
        return None
    if baseline_first is None or suspect_first is None:
        return None
    return (
        f"Speed after the first token: baseline {baseline_rate} tokens/s, suspect "
        f"{suspect_rate} tokens/s. Time to first token: baseline {baseline_first:.0f}ms, "
        f"suspect {suspect_first:.0f}ms. Not scored, because speed depends on load."
    )

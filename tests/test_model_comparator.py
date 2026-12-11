"""Tests for the model comparator service."""

from types import SimpleNamespace

import pytest

from llm_verify.prompts.capability import CAPABILITY_PROMPTS
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.result import ComparisonRequest
from llm_verify.services.fingerprint import fingerprint_similarity
from llm_verify.services.model_comparator import (
    ModelComparatorService,
    _graded_agreement,
    _input_token_profile,
)


async def _create_results(
    repo: ResultRepository,
    run_id: str,
    model_name: str,
    count: int = 10,
    latency_base: float = 200.0,
    response_length: int = 500,
    error_count: int = 0,
    prompt_tokens: int | None = 50,
) -> None:
    """Helper to create mock benchmark results for testing."""
    for i in range(count):
        is_error = i < error_count
        await repo.create(
            benchmark_run_id=run_id,
            model_name=model_name,
            provider="generic",
            api_base_url="https://test.com/v1",
            prompt_category="identity",
            prompt_text=f"Test prompt {i}",
            response_text="" if is_error else "x" * response_length,
            error_message="Error" if is_error else None,
            latency_ms=latency_base + (i * 10),
            prompt_tokens=prompt_tokens,
            completion_tokens=100,
            total_tokens=150,
        )


@pytest.mark.asyncio
async def test_compare_similar_runs_returns_match(db_session):
    """Two runs with similar metrics should return MATCH."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)

    run1 = await bench_repo.create("Baseline", "", "identity")
    run2 = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, run1.id, "gpt-4o", latency_base=200, response_length=500)
    await _create_results(
        result_repo, run2.id, "suspect-model", latency_base=210, response_length=490
    )

    comparator = ModelComparatorService(db_session)
    score = await comparator.compare(
        ComparisonRequest(baseline_run_id=run1.id, suspect_run_id=run2.id)
    )

    assert score.verdict == "MATCH"
    assert score.overall_similarity >= 0.80


@pytest.mark.asyncio
async def test_compare_different_runs_returns_mismatch(db_session):
    """Two runs with very different metrics should return MISMATCH."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)

    run1 = await bench_repo.create("Baseline", "", "identity")
    run2 = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, run1.id, "gpt-4o", latency_base=200, response_length=1000)
    await _create_results(
        result_repo,
        run2.id,
        "suspect-model",
        latency_base=2000,
        response_length=100,
        error_count=3,
    )

    comparator = ModelComparatorService(db_session)
    score = await comparator.compare(
        ComparisonRequest(baseline_run_id=run1.id, suspect_run_id=run2.id)
    )

    assert score.verdict == "MISMATCH"
    assert score.overall_similarity <= 0.50


@pytest.mark.asyncio
async def test_compare_empty_runs_returns_inconclusive(db_session):
    """Runs with no results should return INCONCLUSIVE."""
    comparator = ModelComparatorService(db_session)
    score = await comparator.compare(
        ComparisonRequest(baseline_run_id="nonexistent-1", suspect_run_id="nonexistent-2")
    )

    assert score.verdict == "INCONCLUSIVE"
    assert score.baseline_run_id == "nonexistent-1"
    assert score.suspect_run_id == "nonexistent-2"


@pytest.mark.asyncio
async def test_compare_fails_closed_with_too_few_results(db_session):
    """A high similarity score must not become MATCH with weak evidence."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)
    run1 = await bench_repo.create("Baseline", "", "identity")
    run2 = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, run1.id, "gpt-4o", count=3)
    await _create_results(result_repo, run2.id, "suspect", count=3)

    score = await ModelComparatorService(db_session).compare(
        ComparisonRequest(baseline_run_id=run1.id, suspect_run_id=run2.id)
    )

    assert score.verdict == "INCONCLUSIVE"
    assert "at least 8" in score.details


@pytest.mark.asyncio
async def test_compare_requires_model_selector_for_multi_model_run(db_session):
    """Results from different models must never be blended into one score."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)
    baseline = await bench_repo.create("Baseline", "", "identity")
    suspect = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, baseline.id, "gpt-4o")
    await _create_results(result_repo, baseline.id, "gpt-4.1")
    await _create_results(result_repo, suspect.id, "suspect")

    comparator = ModelComparatorService(db_session)
    ambiguous = await comparator.compare(
        ComparisonRequest(baseline_run_id=baseline.id, suspect_run_id=suspect.id)
    )
    selected = await comparator.compare(
        ComparisonRequest(
            baseline_run_id=baseline.id,
            baseline_model_name="gpt-4o",
            suspect_run_id=suspect.id,
        )
    )

    assert ambiguous.verdict == "INCONCLUSIVE"
    assert "baseline_model_name" in ambiguous.details
    assert selected.verdict == "MATCH"


def _probe(
    text: str,
    tokens: int | None = None,
    response: str = "ok",
    error: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_text=text,
        prompt_tokens=tokens,
        response_text=response,
        error_message=error,
    )


def test_identical_input_tokens_score_full() -> None:
    baseline = [_probe(f"p{i}", 20 + i) for i in range(6)]
    suspect = [_probe(f"p{i}", 20 + i) for i in range(6)]

    score, finding = _input_token_profile(baseline, suspect)

    assert score == 1.0
    assert "match" in finding


def test_fixed_input_token_offset_points_to_hidden_prompt() -> None:
    baseline = [_probe(f"p{i}", 20 + i) for i in range(6)]
    suspect = [_probe(f"p{i}", 20 + i + 1500) for i in range(6)]

    score, finding = _input_token_profile(baseline, suspect)

    assert score == 0.5
    assert "+1500" in finding
    assert "hidden system prompt" in finding


def test_varying_input_token_offsets_point_to_another_tokenizer() -> None:
    baseline = [_probe(f"p{i}", 20 + i) for i in range(6)]
    suspect = [_probe(f"p{i}", (20 + i) * 2) for i in range(6)]

    score, finding = _input_token_profile(baseline, suspect)

    assert score == 0.0
    assert "tokenizes text differently" in finding


def test_input_token_profile_needs_enough_pairs() -> None:
    baseline = [_probe(f"p{i}", 20) for i in range(6)]
    few = [_probe(f"p{i}", 20) for i in range(4)]
    unreported = [_probe(f"p{i}", None) for i in range(6)]

    assert _input_token_profile(baseline, few) is None
    assert _input_token_profile(baseline, unreported) is None


def test_graded_agreement_compares_right_and_wrong_answers() -> None:
    prompts = {p["check"]: p["text"] for p in CAPABILITY_PROMPTS if "check" in p}
    baseline = [
        _probe(prompts["arithmetic"], response="The result is 340."),
        _probe(prompts["train_meeting_time"], response="They meet at 11:43 AM."),
        _probe(prompts["count_letter"], response="9"),
    ]
    suspect = [
        _probe(prompts["arithmetic"], response="The result is 340."),
        _probe(prompts["train_meeting_time"], response="They meet at 11:43 AM."),
        _probe(prompts["count_letter"], response="7"),
    ]

    assert _graded_agreement(baseline, baseline) == 1.0
    assert _graded_agreement(baseline, suspect) == pytest.approx(2 / 3)
    assert _graded_agreement(baseline, suspect[:2]) is None


@pytest.mark.asyncio
async def test_hidden_prompt_offset_blocks_match(db_session):
    """A suspect that adds a fixed block of input tokens cannot be a clean MATCH."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)
    run1 = await bench_repo.create("Baseline", "", "identity")
    run2 = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, run1.id, "gpt-4o")
    await _create_results(result_repo, run2.id, "suspect", prompt_tokens=1550)

    score = await ModelComparatorService(db_session).compare(
        ComparisonRequest(baseline_run_id=run1.id, suspect_run_id=run2.id)
    )

    assert score.dimensions["input_tokens"] == 0.5
    assert score.verdict == "INCONCLUSIVE"
    assert "hidden system prompt" in score.details


@pytest.mark.asyncio
async def test_match_needs_input_token_evidence(db_session):
    """Similar style, length and speed alone must not be reported as a MATCH."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)
    run1 = await bench_repo.create("Baseline", "", "identity")
    run2 = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, run1.id, "gpt-4o")
    await _create_results(result_repo, run2.id, "suspect", prompt_tokens=None)

    score = await ModelComparatorService(db_session).compare(
        ComparisonRequest(baseline_run_id=run1.id, suspect_run_id=run2.id)
    )

    assert "input_tokens" not in score.dimensions
    assert score.overall_similarity >= 0.90
    assert score.verdict == "INCONCLUSIVE"
    assert "cannot be confirmed" in score.details


@pytest.mark.asyncio
async def test_match_says_it_does_not_prove_the_tier(db_session):
    """A MATCH is reported together with what it cannot show."""
    from llm_verify.repositories.benchmark_repo import BenchmarkRepository

    bench_repo = BenchmarkRepository(db_session)
    result_repo = ResultRepository(db_session)
    run1 = await bench_repo.create("Baseline", "", "identity")
    run2 = await bench_repo.create("Suspect", "", "identity")

    await _create_results(result_repo, run1.id, "claude-opus-4")
    await _create_results(result_repo, run2.id, "suspect")

    score = await ModelComparatorService(db_session).compare(
        ComparisonRequest(baseline_run_id=run1.id, suspect_run_id=run2.id)
    )

    assert score.verdict == "MATCH"
    assert "does not prove the tier" in score.details


def test_traits_neither_model_shows_do_not_count_as_similarity():
    """Two models that never use bullet lists are not alike because of it."""
    shared_zeros = {"style": {"avg_word_count": 100, "uses_markdown": 0, "uses_bullet_lists": 0}}
    other = {"style": {"avg_word_count": 50, "uses_markdown": 0, "uses_bullet_lists": 0}}

    assert fingerprint_similarity(shared_zeros, other) == 0.5
    assert fingerprint_similarity({"style": {}}, {"style": {}}) == 0.5

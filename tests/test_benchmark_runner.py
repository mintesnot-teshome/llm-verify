"""Tests for the benchmark runner service."""

from unittest.mock import AsyncMock, patch

import pytest

from llm_verify.adapters.base import CompletionResponse
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.benchmark import BenchmarkRunCreate
from llm_verify.services.benchmark_runner import BenchmarkRunnerService


@pytest.mark.asyncio
async def test_run_benchmark_creates_run_and_stores_results(db_session):
    """Verify that a benchmark run is created and results are persisted."""
    mock_response = CompletionResponse(
        text="I am a test model.",
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        latency_ms=150.0,
    )

    with patch("llm_verify.services.benchmark_runner.create_adapter") as mock_factory:
        mock_adapter = AsyncMock()
        mock_adapter.complete.return_value = mock_response
        mock_factory.return_value = mock_adapter

        service = BenchmarkRunnerService(db_session, max_concurrent=2)

        request = BenchmarkRunCreate(
            name="Test Run",
            description="Testing the runner",
            prompt_suite="identity",
            model_configs=[
                {
                    "model_name": "test-model",
                    "provider": "generic",
                    "api_key": "test-key",
                    "api_base_url": "https://test.api.com/v1",
                },
            ],
        )

        result = await service.run_benchmark(request)

        assert result.name == "Test Run"
        assert result.status == "completed"
        assert result.result_count > 0
        mock_adapter.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_benchmark_handles_adapter_error(db_session):
    """Verify that adapter errors are caught and stored as error results."""
    mock_response = CompletionResponse(
        text="",
        error="Connection timeout",
    )

    with patch("llm_verify.services.benchmark_runner.create_adapter") as mock_factory:
        mock_adapter = AsyncMock()
        mock_adapter.complete.return_value = mock_response
        mock_factory.return_value = mock_adapter

        service = BenchmarkRunnerService(db_session, max_concurrent=2)

        request = BenchmarkRunCreate(
            name="Error Test",
            prompt_suite="identity",
            model_configs=[
                {
                    "model_name": "failing-model",
                    "provider": "generic",
                    "api_key": "test",
                    "api_base_url": "https://failing.api.com/v1",
                },
            ],
        )

        result = await service.run_benchmark(request)

        assert result.status == "completed"
        assert result.result_count > 0
        mock_adapter.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_benchmark_invalid_suite_fails(db_session):
    """Verify that an unknown prompt suite results in a failed run."""
    service = BenchmarkRunnerService(db_session, max_concurrent=2)

    request = BenchmarkRunCreate(
        name="Bad Suite",
        prompt_suite="identity",  # Valid suite, we test with mocked empty prompts
        model_configs=[
            {
                "model_name": "test",
                "provider": "generic",
                "api_key": "t",
                "api_base_url": "https://t.com/v1",
            },
        ],
    )

    with patch("llm_verify.services.benchmark_runner.PROMPT_SUITES", {"identity": []}):
        result = await service.run_benchmark(request)
        assert result.status == "failed"


@pytest.mark.asyncio
async def test_run_benchmark_stores_api_reported_model(db_session):
    """The model name and id the API reports are kept with each result."""
    mock_response = CompletionResponse(
        text="hi",
        response_model="served-model",
        response_id="msg_123",
    )

    with patch("llm_verify.services.benchmark_runner.create_adapter") as mock_factory:
        mock_adapter = AsyncMock()
        mock_adapter.complete.return_value = mock_response
        mock_factory.return_value = mock_adapter

        run = await BenchmarkRunnerService(db_session, max_concurrent=2).run_benchmark(
            BenchmarkRunCreate(
                name="Metadata",
                prompt_suite="identity",
                model_configs=[
                    {
                        "model_name": "requested-model",
                        "provider": "generic",
                        "api_key": "k",
                        "api_base_url": "https://test.api.com/v1",
                    },
                ],
            )
        )

    results = await ResultRepository(db_session).get_by_run_id(run.id)
    assert {result.response_model for result in results} == {"served-model"}
    assert {result.response_id for result in results} == {"msg_123"}


@pytest.mark.asyncio
async def test_samples_repeat_every_prompt_and_are_numbered(db_session):
    """Each prompt is sent `samples` times, and each row records which repeat it was."""
    mock_response = CompletionResponse(text="I am a test model.", first_token_ms=42.0)

    with patch("llm_verify.services.benchmark_runner.create_adapter") as mock_factory:
        mock_adapter = AsyncMock()
        mock_adapter.complete.return_value = mock_response
        mock_factory.return_value = mock_adapter

        service = BenchmarkRunnerService(db_session, max_concurrent=2)
        request = BenchmarkRunCreate(
            name="Repeat Test",
            prompt_suite="identity",
            samples=3,
            stream=True,
            model_configs=[
                {
                    "model_name": "test-model",
                    "provider": "generic",
                    "api_key": "test-key",
                    "api_base_url": "https://test.api.com/v1",
                },
            ],
        )

        result = await service.run_benchmark(request)

    stored = await ResultRepository(db_session).get_by_run_id(result.id)
    prompts = {row.prompt_text for row in stored}
    assert len(stored) == 3 * len(prompts)
    assert {row.sample_index for row in stored} == {0, 1, 2}
    assert all(row.first_token_ms == 42.0 for row in stored)
    assert all(call.kwargs == {"stream": True} for call in mock_adapter.complete.await_args_list)


def test_samples_are_capped():
    """A request cannot multiply the cost of a run without limit."""
    with pytest.raises(ValueError, match="samples"):
        BenchmarkRunCreate(
            name="Too many",
            prompt_suite="identity",
            samples=50,
            model_configs=[
                {
                    "model_name": "test-model",
                    "provider": "generic",
                    "api_base_url": "https://test.api.com/v1",
                },
            ],
        )

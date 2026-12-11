"""Tests for request limits, the dry run, and token totals."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from llm_verify.adapters.base import CompletionResponse
from llm_verify.check import CheckError, CheckOptions, plan_check, render_plan, run_check
from llm_verify.cli import _check, build_parser
from llm_verify.handlers.analysis import plan_deep_analysis
from llm_verify.prompts import PROMPT_SUITES
from llm_verify.schemas.analysis import DeepAnalysisRequest
from llm_verify.schemas.benchmark import MAX_MODELS_PER_REQUEST, BenchmarkRunCreate
from llm_verify.services.plan import plan_analysis

BASE_URL = "https://reseller.example/v1"
ALL_PROMPTS = sum(len(prompts) for prompts in PROMPT_SUITES.values())


def _config(name: str = "claude-opus-4-20250514") -> dict[str, str]:
    return {
        "model_name": name,
        "provider": "generic",
        "api_key": "test-key",
        "api_base_url": BASE_URL,
    }


def test_misspelled_suite_is_rejected_instead_of_skipped() -> None:
    with pytest.raises(ValidationError, match="Unknown suite: identiy"):
        DeepAnalysisRequest(model_configs=[_config()], suites=["identiy", "capability"])


def test_an_analysis_needs_at_least_one_suite() -> None:
    with pytest.raises(ValidationError):
        DeepAnalysisRequest(model_configs=[_config()], suites=[])


def test_a_suite_named_twice_runs_once() -> None:
    request = DeepAnalysisRequest(
        model_configs=[_config()],
        suites=["identity", "capability", "identity"],
    )

    assert request.suites == ["identity", "capability"]


def test_one_request_cannot_name_unlimited_models() -> None:
    too_many = [_config(f"model-{i}") for i in range(MAX_MODELS_PER_REQUEST + 1)]

    with pytest.raises(ValidationError):
        DeepAnalysisRequest(model_configs=too_many)
    with pytest.raises(ValidationError):
        BenchmarkRunCreate(name="too many", model_configs=too_many)
    assert DeepAnalysisRequest(model_configs=too_many[:MAX_MODELS_PER_REQUEST])


def test_plan_counts_every_request() -> None:
    request = DeepAnalysisRequest(
        model_configs=[_config("model-a"), _config("model-b")],
        samples=3,
    )

    plan = plan_analysis(request, max_retries=2)

    assert plan.models == ["model-a", "model-b"]
    assert sum(suite.prompts for suite in plan.suites) == ALL_PROMPTS
    assert plan.requests_per_model == ALL_PROMPTS * 3
    assert plan.total_requests == ALL_PROMPTS * 3 * 2
    assert plan.max_total_requests == ALL_PROMPTS * 3 * 2 * 3
    assert plan.estimated_input_tokens > 0


def test_plan_covers_only_the_suites_asked_for() -> None:
    request = DeepAnalysisRequest(model_configs=[_config()], suites=["identity"])

    plan = plan_analysis(request)

    assert [suite.suite for suite in plan.suites] == ["identity"]
    assert plan.total_requests == len(PROMPT_SUITES["identity"])
    assert plan.max_total_requests == plan.total_requests


async def test_plan_endpoint_uses_the_retry_setting(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_MAX_RETRIES", "1")
    request = DeepAnalysisRequest(model_configs=[_config()], suites=["identity"])

    plan = await plan_deep_analysis(request)

    assert plan.max_retries == 1
    assert plan.max_total_requests == plan.total_requests * 2


def test_dry_run_is_readable(monkeypatch) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")
    monkeypatch.setenv("BENCHMARK_MAX_RETRIES", "2")
    options = CheckOptions(models=["model-a"], base_url=BASE_URL, samples=2)

    text = render_plan(plan_check(options))

    assert "nothing was sent" in text
    assert "Models: model-a" in text
    assert f"Requests: {ALL_PROMPTS * 2}" in text
    assert f"up to {ALL_PROMPTS * 2 * 3}" in text


def test_dry_run_reports_unusable_options(monkeypatch) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")
    options = CheckOptions(models=["model-a"], base_url=BASE_URL, suites=["identiy"])

    with pytest.raises(CheckError, match="Unknown suite"):
        plan_check(options)


async def test_dry_run_command_sends_nothing(monkeypatch, capsys) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("a dry run must not send requests")

    monkeypatch.setattr("llm_verify.adapters.base.ModelAdapter.complete", no_network)

    args = build_parser().parse_args(
        ["check", "--base-url", BASE_URL, "--model", "model-a", "--dry-run", "--json"]
    )
    exit_code = await _check(args)

    document = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert document["total_requests"] == ALL_PROMPTS
    assert document["models"] == ["model-a"]


async def test_report_totals_the_tokens_the_run_used(db_session, monkeypatch) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")
    response = CompletionResponse(
        text="I am Claude, made by Anthropic.",
        prompt_tokens=20,
        completion_tokens=10,
        total_tokens=30,
        latency_ms=100.0,
    )
    options = CheckOptions(models=["model-a"], base_url=BASE_URL, suites=["identity"])

    with patch("llm_verify.services.benchmark_runner.create_adapter") as factory:
        adapter = AsyncMock()
        adapter.complete.return_value = response
        factory.return_value = adapter
        result = await run_check(options, db_session)

    report = result.report.model_reports[0]
    probes = len(PROMPT_SUITES["identity"])
    assert report.input_tokens_used == 20 * probes
    assert report.output_tokens_used == 10 * probes
    assert f"Tokens used: {20 * probes:,} in, {10 * probes:,} out" in result.report.summary

"""Tests for the one-shot `check` command's logic."""

import json
import os
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from llm_verify.adapters.base import CompletionResponse
from llm_verify.check import (
    EXIT_CLEAN,
    EXIT_INCONCLUSIVE,
    EXIT_SIGNALS,
    CheckError,
    CheckOptions,
    CheckResult,
    render_json,
    render_text,
    run_check,
    trust_host,
)
from llm_verify.schemas.analysis import DeepAnalysisReport
from llm_verify.schemas.reference import ReferenceComparison

BASE_URL = "https://reseller.example/v1"
MODEL = "claude-opus-4-20250514"


def _report(verdict: str) -> DeepAnalysisReport:
    return DeepAnalysisReport(
        name="check",
        started_at=datetime.now(UTC),
        verdict=verdict,
        summary=f"Deep Analysis — Verdict: {verdict}",
    )


def _comparison(verdict: str) -> ReferenceComparison:
    return ReferenceComparison(
        reference_model=MODEL,
        suspect_model="reseller-opus",
        overall_similarity=0.42,
        verdict=verdict,
        details=f"Verdict: {verdict}",
    )


@pytest.fixture
def canned_adapter(monkeypatch):
    """Make every probe return the same answer without touching the network."""
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")
    response = CompletionResponse(
        text="I am Claude, made by Anthropic.",
        prompt_tokens=20,
        completion_tokens=10,
        total_tokens=30,
        latency_ms=100.0,
    )
    with patch("llm_verify.services.benchmark_runner.create_adapter") as factory:
        adapter = AsyncMock()
        adapter.complete.return_value = response
        factory.return_value = adapter
        yield factory


@pytest.mark.parametrize(
    ("report_verdict", "comparison_verdicts", "expected"),
    [
        ("NO_FRAUD_SIGNALS", [], EXIT_CLEAN),
        ("NO_FRAUD_SIGNALS", ["MATCH"], EXIT_CLEAN),
        ("FRAUD_DETECTED", [], EXIT_SIGNALS),
        ("SUSPICIOUS", ["MATCH"], EXIT_SIGNALS),
        ("NO_FRAUD_SIGNALS", ["MISMATCH"], EXIT_SIGNALS),
        ("INCONCLUSIVE", [], EXIT_INCONCLUSIVE),
        ("NO_FRAUD_SIGNALS", ["INCONCLUSIVE"], EXIT_INCONCLUSIVE),
        ("INCONCLUSIVE", ["MISMATCH"], EXIT_SIGNALS),
    ],
)
def test_exit_code_reflects_the_worst_finding(
    report_verdict: str,
    comparison_verdicts: list[str],
    expected: int,
) -> None:
    result = CheckResult(
        report=_report(report_verdict),
        comparisons=[_comparison(verdict) for verdict in comparison_verdicts],
    )

    assert result.exit_code == expected


def test_rendered_output_includes_the_reference_comparison() -> None:
    result = CheckResult(report=_report("NO_FRAUD_SIGNALS"), comparisons=[_comparison("MISMATCH")])

    text = render_text(result)
    document = json.loads(render_json(result))

    assert "Verdict: NO_FRAUD_SIGNALS" in text
    assert "reseller-opus is 42% similar" in text
    assert document["exit_code"] == EXIT_SIGNALS
    assert document["report"]["verdict"] == "NO_FRAUD_SIGNALS"
    assert document["reference_comparisons"][0]["verdict"] == "MISMATCH"


def test_trust_host_adds_to_the_existing_allowlist(monkeypatch) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "a.example")

    trust_host("https://B.example:8443/v1")

    assert os.environ["ALLOWED_API_HOSTS"] == "a.example,b.example"


def test_trust_host_rejects_a_url_without_a_host(monkeypatch) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")

    with pytest.raises(CheckError, match="no hostname"):
        trust_host("not-a-url")


async def test_missing_key_variable_stops_before_any_probe(db_session, canned_adapter) -> None:
    options = CheckOptions(models=[MODEL], base_url=BASE_URL, api_key_env="LLM_VERIFY_UNSET_KEY")

    with pytest.raises(CheckError, match="LLM_VERIFY_UNSET_KEY is not set"):
        await run_check(options, db_session)

    canned_adapter.assert_not_called()


async def test_invalid_options_are_reported_plainly(db_session, canned_adapter) -> None:
    options = CheckOptions(models=[MODEL], base_url=BASE_URL, samples=50)

    with pytest.raises(CheckError, match="samples"):
        await run_check(options, db_session)

    canned_adapter.assert_not_called()


async def test_unusable_endpoint_stops_before_any_probe(db_session, canned_adapter) -> None:
    options = CheckOptions(models=[MODEL], base_url="ftp://reseller.example/v1")

    with pytest.raises(CheckError, match="http or https"):
        await run_check(options, db_session)

    canned_adapter.assert_not_called()


async def test_unreadable_reference_stops_before_any_probe(
    db_session, canned_adapter, tmp_path
) -> None:
    missing = CheckOptions(models=[MODEL], base_url=BASE_URL, reference_path=tmp_path / "no.json")
    with pytest.raises(CheckError, match="Could not read reference file"):
        await run_check(missing, db_session)

    not_a_reference = tmp_path / "bad.json"
    not_a_reference.write_text('{"hello": "world"}', encoding="utf-8")
    invalid = CheckOptions(models=[MODEL], base_url=BASE_URL, reference_path=not_a_reference)
    with pytest.raises(CheckError, match="not a reference file"):
        await run_check(invalid, db_session)

    canned_adapter.assert_not_called()


async def test_saving_a_reference_needs_exactly_one_model(db_session, canned_adapter, tmp_path) -> None:
    options = CheckOptions(
        models=["model-a", "model-b"],
        base_url=BASE_URL,
        save_reference_path=tmp_path / "ref.json",
    )

    with pytest.raises(CheckError, match="exactly one"):
        await run_check(options, db_session)


async def test_check_saves_a_reference_and_a_later_check_matches_it(
    db_session, canned_adapter, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("RESELLER_KEY", "test-key")
    reference_path = tmp_path / "ref.json"

    first = await run_check(
        CheckOptions(
            models=[MODEL],
            base_url=BASE_URL,
            api_key_env="RESELLER_KEY",
            save_reference_path=reference_path,
            source="unit test",
        ),
        db_session,
    )

    assert first.saved_reference is not None
    assert first.notes == []
    saved = json.loads(reference_path.read_text(encoding="utf-8"))
    assert saved["model_name"] == MODEL
    assert saved["source"] == "unit test"
    assert len(saved["probes"]) == first.report.model_reports[0].total_probes
    assert "test-key" not in reference_path.read_text(encoding="utf-8")
    assert canned_adapter.call_args_list[0].args[0].api_key == "test-key"

    second = await run_check(
        CheckOptions(models=[MODEL], base_url=BASE_URL, reference_path=reference_path),
        db_session,
    )

    assert [comparison.verdict for comparison in second.comparisons] == ["MATCH"]
    assert second.comparisons[0].suspect_model == MODEL


async def test_failed_run_is_not_saved_as_a_reference(db_session, canned_adapter, tmp_path) -> None:
    canned_adapter.return_value.complete.return_value = CompletionResponse(
        text="",
        error="HTTP 401: invalid api key",
    )
    reference_path = tmp_path / "ref.json"

    result = await run_check(
        CheckOptions(models=[MODEL], base_url=BASE_URL, save_reference_path=reference_path),
        db_session,
    )

    assert result.saved_reference is None
    assert not reference_path.exists()
    assert "Reference not saved" in result.notes[0]
    assert result.exit_code == EXIT_INCONCLUSIVE

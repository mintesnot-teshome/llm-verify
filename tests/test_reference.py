"""Tests for reference files: export, privacy, and comparison."""

import pytest
from fastapi import HTTPException

from llm_verify.handlers.references import compare_with_reference, export_reference
from llm_verify.repositories.benchmark_repo import BenchmarkRepository
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.reference import (
    Reference,
    ReferenceComparisonRequest,
    ReferenceExportRequest,
)
from llm_verify.services.reference import ReferenceService, _public_error


async def _store_run(
    session,
    model_name: str,
    *,
    count: int = 10,
    prompt_tokens: int = 50,
    response_length: int = 500,
    error_message: str | None = None,
) -> str:
    run = await BenchmarkRepository(session).create(f"run for {model_name}", "", "identity")
    repo = ResultRepository(session)
    for i in range(count):
        failed = error_message is not None and i == 0
        await repo.create(
            benchmark_run_id=run.id,
            model_name=model_name,
            provider="anthropic",
            api_base_url="https://internal.example/v1",
            prompt_category="identity",
            prompt_text=f"Test prompt {i}",
            response_text="" if failed else "x" * response_length,
            error_message=error_message if failed else None,
            latency_ms=200.0 + i,
            prompt_tokens=prompt_tokens,
            completion_tokens=100,
            total_tokens=prompt_tokens + 100,
            response_id=f"msg_{i}",
        )
    return run.id


def test_error_bodies_are_reduced_to_a_marker() -> None:
    assert _public_error(None) is None
    assert _public_error("HTTP 401: Incorrect API key provided: sk-abc...xyz") == "HTTP 401"
    assert _public_error("Request failed: Read timeout") == "timeout"
    assert _public_error("Request failed: connection reset by 10.0.0.5") == "request failed"


async def test_exported_reference_holds_no_urls_ids_or_error_bodies(db_session) -> None:
    run_id = await _store_run(
        db_session,
        "claude-opus-4-20250514",
        error_message="HTTP 429: account acct_123 is rate limited",
    )

    reference = await ReferenceService(db_session).export([run_id], source="official API")
    text = reference.model_dump_json()

    assert reference.model_name == "claude-opus-4-20250514"
    assert reference.source == "official API"
    assert len(reference.probes) == 10
    assert reference.probes[0].error_message == "HTTP 429"
    assert "internal.example" not in text
    assert "acct_123" not in text
    assert "msg_" not in text
    assert run_id not in text


async def test_reference_survives_a_round_trip_through_json(db_session) -> None:
    run_id = await _store_run(db_session, "claude-opus-4-20250514")
    reference = await ReferenceService(db_session).export([run_id])

    restored = Reference.model_validate_json(reference.model_dump_json())

    assert restored == reference


async def test_same_behaviour_matches_the_reference(db_session) -> None:
    trusted = await _store_run(db_session, "claude-opus-4-20250514")
    suspect = await _store_run(db_session, "reseller-opus")
    service = ReferenceService(db_session)
    reference = await service.export([trusted])

    comparison = await service.compare(reference, [suspect])

    assert comparison.verdict == "MATCH"
    assert comparison.reference_model == "claude-opus-4-20250514"
    assert comparison.suspect_model == "reseller-opus"
    assert comparison.dimensions["input_tokens"] == 1.0


async def test_hidden_prompt_offset_never_matches_the_reference(db_session) -> None:
    trusted = await _store_run(db_session, "claude-opus-4-20250514")
    suspect = await _store_run(db_session, "reseller-opus", prompt_tokens=450)
    service = ReferenceService(db_session)
    reference = await service.export([trusted])

    comparison = await service.compare(reference, [suspect])

    assert comparison.verdict != "MATCH"
    assert comparison.dimensions["input_tokens"] == 0.5
    assert "hidden system prompt" in comparison.details


async def test_reference_from_another_prompt_set_is_inconclusive(db_session) -> None:
    trusted = await _store_run(db_session, "claude-opus-4-20250514", count=12)
    suspect = await _store_run(db_session, "reseller-opus", count=10)
    service = ReferenceService(db_session)
    reference = await service.export([trusted])

    comparison = await service.compare(reference, [suspect])

    assert comparison.verdict == "INCONCLUSIVE"
    assert "same prompt set" in comparison.details


async def test_export_endpoint_reports_missing_and_ambiguous_runs(db_session) -> None:
    with pytest.raises(HTTPException) as missing:
        await export_reference(ReferenceExportRequest(run_ids=["nope"]), session=db_session)
    assert missing.value.status_code == 404

    run = await BenchmarkRepository(db_session).create("two models", "", "identity")
    repo = ResultRepository(db_session)
    for model_name in ("model-a", "model-b"):
        await repo.create(
            benchmark_run_id=run.id,
            model_name=model_name,
            provider="generic",
            api_base_url="https://example.com/v1",
            prompt_category="identity",
            prompt_text="Who are you?",
            response_text=f"I am {model_name}.",
        )

    with pytest.raises(HTTPException) as ambiguous:
        await export_reference(ReferenceExportRequest(run_ids=[run.id]), session=db_session)
    assert ambiguous.value.status_code == 400

    chosen = await export_reference(
        ReferenceExportRequest(run_ids=[run.id], model_name="model-a"),
        session=db_session,
    )
    assert chosen.model_name == "model-a"
    assert len(chosen.probes) == 1


async def test_compare_endpoint_uses_the_reference_in_the_request(db_session) -> None:
    trusted = await _store_run(db_session, "claude-opus-4-20250514")
    suspect = await _store_run(db_session, "reseller-opus")
    reference = await ReferenceService(db_session).export([trusted])

    comparison = await compare_with_reference(
        ReferenceComparisonRequest(reference=reference, suspect_run_ids=[suspect]),
        session=db_session,
    )

    assert comparison.verdict == "MATCH"

"""Tests for background deep analyses and saved reports."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_verify.adapters.base import CompletionResponse
from llm_verify.handlers.analysis import (
    get_deep_analysis,
    list_deep_analyses,
    run_deep_analysis,
    start_deep_analysis,
)
from llm_verify.main import fail_interrupted_work
from llm_verify.repositories.analysis_job_repo import INTERRUPTED, AnalysisJobRepository
from llm_verify.repositories.benchmark_repo import BenchmarkRepository
from llm_verify.schemas.analysis import DeepAnalysisRequest
from llm_verify.services.analysis_jobs import MAX_RUNNING_JOBS, AnalysisJobService

BASE_URL = "https://reseller.example/v1"


def _request(name: str = "Background check") -> DeepAnalysisRequest:
    return DeepAnalysisRequest(
        name=name,
        model_configs=[
            {
                "model_name": "claude-opus-4-20250514",
                "provider": "generic",
                "api_key": "test-key",
                "api_base_url": BASE_URL,
            }
        ],
        suites=["identity"],
    )


@pytest.fixture
def session_factory(db_session) -> async_sessionmaker[AsyncSession]:
    """Sessions on the same in-memory database the test's own session uses."""
    return async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture
def jobs(session_factory) -> AnalysisJobService:
    return AnalysisJobService(session_factory)


@pytest.fixture
def canned_adapter(monkeypatch):
    """Trust the test host and answer every probe without touching the network."""
    monkeypatch.setenv("ALLOWED_API_HOSTS", "reseller.example")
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


async def test_background_analysis_returns_at_once_and_saves_its_report(
    db_session, jobs, canned_adapter
) -> None:
    started = await start_deep_analysis(_request(), jobs=jobs)

    assert started.status == "running"
    assert started.report is None

    await jobs.wait()
    finished = await get_deep_analysis(started.id, session=db_session)

    assert finished.status == "completed"
    assert finished.completed_at is not None
    assert finished.error is None
    assert finished.report is not None
    assert finished.report.report_id == started.id
    assert finished.verdict == finished.report.verdict
    assert finished.report.model_reports[0].total_probes > 0


async def test_listing_leaves_out_the_report_bodies(db_session, jobs, canned_adapter) -> None:
    await start_deep_analysis(_request("First"), jobs=jobs)
    await jobs.wait()

    listed = await list_deep_analyses(session=db_session, limit=50, offset=0)

    assert [(job.name, job.status) for job in listed] == [("First", "completed")]
    assert listed[0].verdict is not None
    assert listed[0].report is None


async def test_api_keys_are_not_stored_with_the_job(db_session, jobs, canned_adapter) -> None:
    started = await start_deep_analysis(_request(), jobs=jobs)
    await jobs.wait()

    job = await AnalysisJobRepository(db_session).get_by_id(started.id)

    assert job is not None
    assert job.report_json is not None
    assert "test-key" not in job.report_json


async def test_untrusted_endpoint_is_rejected_before_a_job_exists(
    db_session, jobs, monkeypatch
) -> None:
    monkeypatch.setenv("ALLOWED_API_HOSTS", "")

    with pytest.raises(HTTPException) as exc_info:
        await start_deep_analysis(_request(), jobs=jobs)

    assert exc_info.value.status_code == 400
    assert "not trusted" in exc_info.value.detail
    assert await list_deep_analyses(session=db_session, limit=50, offset=0) == []


async def test_running_analyses_are_capped(db_session, jobs, canned_adapter) -> None:
    release = asyncio.Event()

    async def hang() -> None:
        await release.wait()

    placeholders = [asyncio.create_task(hang()) for _ in range(MAX_RUNNING_JOBS)]
    jobs._tasks.update({f"placeholder-{i}": task for i, task in enumerate(placeholders)})
    try:
        with pytest.raises(HTTPException) as exc_info:
            await start_deep_analysis(_request(), jobs=jobs)
    finally:
        release.set()
        await asyncio.gather(*placeholders)
        jobs._tasks.clear()

    assert exc_info.value.status_code == 429
    assert await list_deep_analyses(session=db_session, limit=50, offset=0) == []


async def test_internal_error_fails_the_job_without_leaking_details(
    db_session, jobs, canned_adapter
) -> None:
    with patch("llm_verify.services.analysis_jobs.DeepAnalysisService") as service_cls:
        service_cls.return_value.analyze = AsyncMock(
            side_effect=RuntimeError("connection string with a secret")
        )
        started = await start_deep_analysis(_request(), jobs=jobs)
        await jobs.wait()

    failed = await get_deep_analysis(started.id, session=db_session)

    assert failed.status == "failed"
    assert failed.report is None
    assert failed.error is not None
    assert "RuntimeError" in failed.error
    assert "secret" not in failed.error


async def test_unknown_analysis_is_not_found(db_session) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await get_deep_analysis("no-such-id", session=db_session)

    assert exc_info.value.status_code == 404


async def test_blocking_endpoint_also_saves_its_report(db_session, canned_adapter) -> None:
    report = await run_deep_analysis(_request("Blocking"), session=db_session)

    assert report.report_id is not None
    saved = await get_deep_analysis(report.report_id, session=db_session)
    assert saved.status == "completed"
    assert saved.name == "Blocking"
    assert saved.report is not None
    assert saved.report.verdict == report.verdict
    assert saved.report.report_id == report.report_id


async def test_work_left_running_by_a_stopped_server_is_failed(
    db_session, session_factory
) -> None:
    job = await AnalysisJobRepository(db_session).create("Interrupted analysis")
    bench_repo = BenchmarkRepository(db_session)
    run = await bench_repo.create("Interrupted run", "", "identity")
    await bench_repo.update_status(run.id, "running")
    done = await bench_repo.create("Finished run", "", "identity")
    await bench_repo.update_status(done.id, "completed")
    await db_session.commit()

    await fail_interrupted_work(session_factory)

    await db_session.refresh(job)
    await db_session.refresh(run)
    await db_session.refresh(done)
    assert job.status == "failed"
    assert job.error == INTERRUPTED
    assert run.status == "failed"
    assert done.status == "completed"


async def test_job_cancelled_before_it_starts_is_still_marked(
    db_session, jobs, canned_adapter
) -> None:
    started = await start_deep_analysis(_request(), jobs=jobs)

    assert await jobs.cancel(started.id) is True
    cancelled = await get_deep_analysis(started.id, session=db_session)

    assert cancelled.status == "cancelled"
    assert cancelled.report is None
    assert await jobs.cancel(started.id) is False
    canned_adapter.return_value.complete.assert_not_called()

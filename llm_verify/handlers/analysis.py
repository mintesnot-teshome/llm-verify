"""Deep analysis API handler — run full fraud detection analysis."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.adapters.factory import create_adapter
from llm_verify.config import get_settings
from llm_verify.database import get_session
from llm_verify.models.analysis_job import AnalysisJob
from llm_verify.repositories.analysis_job_repo import AnalysisJobRepository
from llm_verify.schemas.analysis import (
    AnalysisJobResponse,
    AnalysisPlan,
    AnalysisProgress,
    DeepAnalysisReport,
    DeepAnalysisRequest,
)
from llm_verify.services.analysis_jobs import (
    AnalysisJobService,
    JobProgress,
    TooManyJobsError,
    get_job_service,
    save_report,
)
from llm_verify.services.deep_analysis import DeepAnalysisService
from llm_verify.services.plan import plan_analysis

router = APIRouter(prefix="/analysis", tags=["analysis"])


@router.post("/deep", response_model=DeepAnalysisReport)
async def run_deep_analysis(
    request: DeepAnalysisRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> DeepAnalysisReport:
    """Run a comprehensive deep analysis against suspect model endpoints.

    Executes all requested prompt suites (identity, capability, fingerprint)
    against every configured model, cross-compares fingerprints, and generates
    a fraud report with red flags and an overall verdict.

    The request stays open until the analysis has finished, which can take
    minutes. Use ``POST /analysis/deep/jobs`` to get an answer at once instead.

    Args:
        request: Analysis configuration with model endpoints and suites.
        session: Database session (injected).

    Returns:
        DeepAnalysisReport with per-model reports, comparisons, red flags, and verdict.
        The report is saved; ``report_id`` is the ID to fetch it again with.
    """
    service = DeepAnalysisService(session, get_settings().max_concurrent_calls)
    report = await service.analyze(request)
    return await save_report(session, report)


@router.post("/deep/plan", response_model=AnalysisPlan)
async def plan_deep_analysis(request: DeepAnalysisRequest) -> AnalysisPlan:
    """Say how many requests an analysis would send, without sending any.

    Takes the same body as ``POST /analysis/deep``. Use it to see the size of a
    run, and roughly its input tokens, before paying for it.
    """
    return plan_analysis(request, get_settings().benchmark_max_retries)

@router.post("/deep/jobs", response_model=AnalysisJobResponse, status_code=202)
async def start_deep_analysis(
    request: DeepAnalysisRequest,
    jobs: Annotated[AnalysisJobService, Depends(get_job_service)],
) -> AnalysisJobResponse:
    """Start a deep analysis in the background and return at once.

    Poll ``GET /analysis/deep/jobs/{id}`` until ``status`` is no longer
    ``running``; it shows how many requests have been answered so far. An
    endpoint that cannot be used as configured is rejected here, before
    anything is sent to it.
    """
    for config in request.model_configs:
        try:
            create_adapter(config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        job = await jobs.start(request)
    except TooManyJobsError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return _job_response(job)


@router.get("/deep/jobs", response_model=list[AnalysisJobResponse])
async def list_deep_analyses(
    session: Annotated[AsyncSession, Depends(get_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    jobs: Annotated[AnalysisJobService | None, Depends(get_job_service)] = None,
) -> list[AnalysisJobResponse]:
    """List running and saved analyses, newest first, without their reports."""
    found = await AnalysisJobRepository(session).list_all(limit=limit, offset=offset)
    return [_job_response(job, progress=_progress(jobs, job)) for job in found]


@router.get("/deep/jobs/{job_id}", response_model=AnalysisJobResponse)
async def get_deep_analysis(
    job_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    jobs: Annotated[AnalysisJobService | None, Depends(get_job_service)] = None,
) -> AnalysisJobResponse:
    """Get one analysis: its progress while running, its full report once completed."""
    job = await _existing_job(session, job_id)
    return _job_response(job, include_report=True, progress=_progress(jobs, job))


@router.post("/deep/jobs/{job_id}/cancel", response_model=AnalysisJobResponse)
async def cancel_deep_analysis(
    job_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
    jobs: Annotated[AnalysisJobService, Depends(get_job_service)],
) -> AnalysisJobResponse:
    """Stop a running analysis.

    No further requests are sent. Requests already sent are still billed by
    the endpoint, and their answers are discarded; no report is saved.
    """
    job = await _existing_job(session, job_id)
    if job.status != "running":
        raise HTTPException(status_code=409, detail=f"This analysis is already {job.status}.")
    if not await jobs.cancel(job_id):
        raise HTTPException(
            status_code=409,
            detail="This analysis is not running in this server process.",
        )
    await session.refresh(job)
    return _job_response(job)


@router.delete("/deep/jobs/{job_id}", status_code=204)
async def delete_deep_analysis(
    job_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> None:
    """Delete an analysis and its saved report.

    A running analysis has to be cancelled first. The benchmark runs the
    analysis produced are kept.
    """
    job = await _existing_job(session, job_id)
    if job.status == "running":
        raise HTTPException(
            status_code=409,
            detail="This analysis is still running. Cancel it before deleting it.",
        )
    await AnalysisJobRepository(session).delete(job_id)


async def _existing_job(session: AsyncSession, job_id: str) -> AnalysisJob:
    job = await AnalysisJobRepository(session).get_by_id(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Analysis {job_id!r} not found")
    return job


def _progress(jobs: AnalysisJobService | None, job: AnalysisJob) -> JobProgress | None:
    if jobs is None or job.status != "running":
        return None
    return jobs.progress(job.id)


def _job_response(
    job: AnalysisJob,
    include_report: bool = False,
    progress: JobProgress | None = None,
) -> AnalysisJobResponse:
    report = None
    if include_report and job.report_json:
        report = DeepAnalysisReport.model_validate_json(job.report_json)
    return AnalysisJobResponse.model_validate(
        {
            "id": job.id,
            "name": job.name,
            "status": job.status,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
            "verdict": job.verdict,
            "error": job.error,
            "progress": (
                AnalysisProgress(
                    completed_requests=progress.completed_requests,
                    total_requests=progress.total_requests,
                )
                if progress
                else None
            ),
            "report": report,
        }
    )

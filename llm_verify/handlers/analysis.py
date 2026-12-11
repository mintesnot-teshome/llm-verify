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
    DeepAnalysisReport,
    DeepAnalysisRequest,
)
from llm_verify.services.analysis_jobs import (
    AnalysisJobService,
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

    Poll ``GET /analysis/deep/jobs/{id}`` until ``status`` is ``completed`` or
    ``failed``. An endpoint that cannot be used as configured is rejected here,
    before anything is sent to it.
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
) -> list[AnalysisJobResponse]:
    """List running and saved analyses, newest first, without their reports."""
    jobs = await AnalysisJobRepository(session).list_all(limit=limit, offset=offset)
    return [_job_response(job) for job in jobs]


@router.get("/deep/jobs/{job_id}", response_model=AnalysisJobResponse)
async def get_deep_analysis(
    job_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> AnalysisJobResponse:
    """Get one analysis, with its full report once it has completed."""
    job = await AnalysisJobRepository(session).get_by_id(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Analysis {job_id!r} not found")
    return _job_response(job, include_report=True)


def _job_response(job: AnalysisJob, include_report: bool = False) -> AnalysisJobResponse:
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
            "report": report,
        }
    )

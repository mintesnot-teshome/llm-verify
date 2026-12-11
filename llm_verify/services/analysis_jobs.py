"""Background deep analyses — start one, return at once, fetch the report later."""

import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_verify.config import get_settings
from llm_verify.database import async_session_factory
from llm_verify.models.analysis_job import AnalysisJob
from llm_verify.repositories.analysis_job_repo import AnalysisJobRepository
from llm_verify.schemas.analysis import DeepAnalysisReport, DeepAnalysisRequest
from llm_verify.services.deep_analysis import DeepAnalysisService

logger = logging.getLogger(__name__)

# Each analysis sends dozens of paid requests, so only a few run at once.
MAX_RUNNING_JOBS = 2


class TooManyJobsError(RuntimeError):
    """The limit of analyses running at once has been reached."""


class AnalysisJobService:
    """Runs deep analyses in the background and saves their reports."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        max_concurrent: int = 5,
    ) -> None:
        self._session_factory = session_factory
        self._max_concurrent = max_concurrent
        # Tasks are held here so they are not garbage-collected mid-run.
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self, request: DeepAnalysisRequest) -> AnalysisJob:
        """Record a new analysis and start it in the background.

        Raises:
            TooManyJobsError: Too many analyses are already running.
        """
        if len(self._tasks) >= MAX_RUNNING_JOBS:
            raise TooManyJobsError(
                f"{MAX_RUNNING_JOBS} analyses are already running; "
                "start this one when one of them has finished."
            )
        async with self._session_factory() as session:
            job = await AnalysisJobRepository(session).create(request.name)
            await session.commit()

        task = asyncio.create_task(self._run(job.id, request))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def wait(self) -> None:
        """Wait until every analysis started here has finished."""
        tasks = list(self._tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self, job_id: str, request: DeepAnalysisRequest) -> None:
        async with self._session_factory() as session:
            repo = AnalysisJobRepository(session)
            try:
                service = DeepAnalysisService(session, self._max_concurrent)
                report = await service.analyze(request)
            except Exception as exc:
                await session.rollback()
                logger.exception("Analysis %s failed", job_id)
                await repo.fail(
                    job_id,
                    f"The analysis stopped with an internal error ({type(exc).__name__}).",
                )
                await session.commit()
                return
            report.report_id = job_id
            await repo.finish(job_id, report)
            await session.commit()


async def save_report(session: AsyncSession, report: DeepAnalysisReport) -> DeepAnalysisReport:
    """Save a finished report so it can be fetched again later.

    Returns:
        The report, with the ID it was saved under.
    """
    repo = AnalysisJobRepository(session)
    job = await repo.create(report.name)
    report.report_id = job.id
    await repo.finish(job.id, report)
    return report


_service = AnalysisJobService(async_session_factory, get_settings().max_concurrent_calls)


def get_job_service() -> AnalysisJobService:
    """Return the process-wide background analysis service."""
    return _service

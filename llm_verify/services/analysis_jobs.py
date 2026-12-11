"""Background deep analyses — start one, return at once, fetch the report later."""

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from functools import partial

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_verify.config import get_settings
from llm_verify.database import async_session_factory
from llm_verify.models.analysis_job import AnalysisJob
from llm_verify.repositories.analysis_job_repo import AnalysisJobRepository
from llm_verify.schemas.analysis import DeepAnalysisReport, DeepAnalysisRequest
from llm_verify.services.deep_analysis import DeepAnalysisService
from llm_verify.services.plan import plan_analysis

logger = logging.getLogger(__name__)

# Each analysis sends dozens of paid requests, so only a few run at once.
MAX_RUNNING_JOBS = 2
# How long a cancel request waits for the analysis to stop before answering.
_CANCEL_WAIT_SECONDS = 10.0


class TooManyJobsError(RuntimeError):
    """The limit of analyses running at once has been reached."""


@dataclass
class JobProgress:
    """Requests a running analysis has finished, out of those it will send."""

    total_requests: int
    completed_requests: int = 0

    def step(self) -> None:
        """Count one more answered or failed request."""
        self.completed_requests += 1


class AnalysisJobService:
    """Runs deep analyses in the background and saves their reports."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        max_concurrent: int = 5,
    ) -> None:
        self._session_factory = session_factory
        self._max_concurrent = max_concurrent
        # Running analyses by job ID. Holding the tasks here also keeps them
        # from being garbage-collected mid-run.
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._progress: dict[str, JobProgress] = {}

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

        progress = JobProgress(total_requests=plan_analysis(request).total_requests)
        task = asyncio.create_task(self._run(job.id, request, progress))
        self._tasks[job.id] = task
        self._progress[job.id] = progress
        task.add_done_callback(partial(self._forget, job.id))
        return job

    def progress(self, job_id: str) -> JobProgress | None:
        """Progress of an analysis running in this process, otherwise None."""
        return self._progress.get(job_id)

    async def cancel(self, job_id: str) -> bool:
        """Stop a running analysis.

        Requests already sent are not taken back, and their answers are
        discarded. Waits briefly so the job is marked cancelled on return.

        Returns:
            False when no analysis with this ID is running in this process.
        """
        task = self._tasks.get(job_id)
        if task is None or task.done():
            return False
        task.cancel()
        await asyncio.wait({task}, timeout=_CANCEL_WAIT_SECONDS)
        if task.done():
            # A task cancelled before its first step never ran its own clean-up.
            # This changes nothing when the job has already been marked.
            async with self._session_factory() as session:
                await AnalysisJobRepository(session).cancel(job_id)
                await session.commit()
        return True

    def _forget(self, job_id: str, _task: asyncio.Task[None]) -> None:
        self._tasks.pop(job_id, None)
        self._progress.pop(job_id, None)

    async def wait(self) -> None:
        """Wait until every analysis started here has finished."""
        tasks = list(self._tasks.values())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(
        self,
        job_id: str,
        request: DeepAnalysisRequest,
        progress: JobProgress,
    ) -> None:
        async with self._session_factory() as session:
            repo = AnalysisJobRepository(session)
            try:
                service = DeepAnalysisService(session, self._max_concurrent, progress.step)
                report = await service.analyze(request)
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await session.rollback()
                await repo.cancel(job_id)
                await session.commit()
                raise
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

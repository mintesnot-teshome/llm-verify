"""Repository for deep-analysis jobs and their saved reports."""

from datetime import UTC, datetime

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.models.analysis_job import AnalysisJob
from llm_verify.schemas.analysis import DeepAnalysisReport

INTERRUPTED = "The server stopped before this analysis finished. Start it again."
CANCELLED = "Cancelled on request before it finished."


class AnalysisJobRepository:
    """Database access layer for deep-analysis jobs."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, name: str) -> AnalysisJob:
        """Record a new analysis as running."""
        job = AnalysisJob(name=name, status="running")
        self._session.add(job)
        await self._session.flush()
        return job

    async def get_by_id(self, job_id: str) -> AnalysisJob | None:
        """Fetch one analysis by ID."""
        return await self._session.get(AnalysisJob, job_id)

    async def list_all(self, limit: int = 50, offset: int = 0) -> list[AnalysisJob]:
        """List analyses, newest first."""
        stmt = (
            select(AnalysisJob)
            .order_by(AnalysisJob.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def finish(self, job_id: str, report: DeepAnalysisReport) -> None:
        """Store the report of an analysis that ran to the end."""
        await self._session.execute(
            update(AnalysisJob)
            .where(AnalysisJob.id == job_id)
            .values(
                status="completed",
                completed_at=datetime.now(UTC),
                verdict=report.verdict,
                report_json=report.model_dump_json(),
            )
        )

    async def fail(self, job_id: str, error: str) -> None:
        """Record why an analysis did not produce a report."""
        await self._session.execute(
            update(AnalysisJob)
            .where(AnalysisJob.id == job_id)
            .values(status="failed", completed_at=datetime.now(UTC), error=error)
        )

    async def cancel(self, job_id: str) -> None:
        """Record that a running analysis was stopped on request."""
        await self._session.execute(
            update(AnalysisJob)
            .where(AnalysisJob.id == job_id, AnalysisJob.status == "running")
            .values(status="cancelled", completed_at=datetime.now(UTC), error=CANCELLED)
        )

    async def delete(self, job_id: str) -> None:
        """Remove an analysis and its saved report."""
        await self._session.execute(delete(AnalysisJob).where(AnalysisJob.id == job_id))

    async def fail_unfinished(self) -> int:
        """Mark analyses left running by a previous server process as failed.

        Returns:
            How many analyses were marked.
        """
        running = await self._session.execute(
            select(AnalysisJob.id).where(AnalysisJob.status == "running")
        )
        job_ids = list(running.scalars().all())
        if job_ids:
            await self._session.execute(
                update(AnalysisJob)
                .where(AnalysisJob.id.in_(job_ids))
                .values(status="failed", completed_at=datetime.now(UTC), error=INTERRUPTED)
            )
        return len(job_ids)

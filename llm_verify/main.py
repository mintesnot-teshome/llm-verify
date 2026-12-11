"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_verify.database import async_session_factory, init_db
from llm_verify.handlers.analysis import router as analysis_router
from llm_verify.handlers.benchmarks import router as benchmarks_router
from llm_verify.handlers.references import router as references_router
from llm_verify.handlers.results import router as results_router
from llm_verify.repositories.analysis_job_repo import AnalysisJobRepository
from llm_verify.repositories.benchmark_repo import BenchmarkRepository
from llm_verify.security import require_api_access


def _configure_logging() -> None:
    """Set up structlog with standard library integration."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


async def fail_interrupted_work(session_factory: async_sessionmaker[AsyncSession]) -> None:
    """Mark work a previous server process left unfinished as failed.

    Background analyses live in the server process, so nothing that was
    running when it stopped will ever finish. Assumes one server process.
    """
    async with session_factory() as session:
        await AnalysisJobRepository(session).fail_unfinished()
        await BenchmarkRepository(session).fail_unfinished()
        await session.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan — initialize DB on startup."""
    _configure_logging()
    await init_db()
    await fail_interrupted_work(async_session_factory)
    yield


app = FastAPI(
    title="LLM Verify",
    description="Detect fake AI APIs — LLM fingerprinting toolkit to verify model identity and catch AI model fraud",
    version="0.1.0",
    lifespan=lifespan,
)

protected = [Depends(require_api_access)]
app.include_router(analysis_router, prefix="/api/v1", dependencies=protected)
app.include_router(benchmarks_router, prefix="/api/v1", dependencies=protected)
app.include_router(references_router, prefix="/api/v1", dependencies=protected)
app.include_router(results_router, prefix="/api/v1", dependencies=protected)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}

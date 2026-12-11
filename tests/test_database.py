"""Tests for database setup helpers."""

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from llm_verify.database import Base, add_missing_columns
from llm_verify.models.result import BenchmarkResult

TABLE = BenchmarkResult.__tablename__


@pytest.mark.asyncio
async def test_add_missing_columns_upgrades_an_older_database() -> None:
    """A database created before a column existed gains it, and reruns are harmless."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(f"ALTER TABLE {TABLE} DROP COLUMN response_model"))

        await conn.run_sync(add_missing_columns)
        await conn.run_sync(add_missing_columns)

        columns = await conn.run_sync(
            lambda sync_conn: {column["name"] for column in inspect(sync_conn).get_columns(TABLE)}
        )
    await engine.dispose()

    assert "response_model" in columns

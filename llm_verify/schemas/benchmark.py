"""Pydantic schemas for benchmark runs."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class PromptSuite(StrEnum):
    """Available prompt suites for benchmarking."""

    IDENTITY = "identity"
    CAPABILITY = "capability"
    FINGERPRINT = "fingerprint"


class BenchmarkRunStatus(StrEnum):
    """Possible states of a benchmark run."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# Each extra sample multiplies the cost of a run, so repeats are capped.
MAX_SAMPLES = 5
# Every model multiplies the cost again, so one request names only so many.
MAX_MODELS_PER_REQUEST = 10


class BenchmarkRunCreate(BaseModel):
    """Request schema to start a new benchmark run."""

    name: str = Field(..., min_length=1, max_length=255, description="Name for this benchmark run")
    description: str = Field(default="", max_length=2000)
    prompt_suite: PromptSuite = Field(
        default=PromptSuite.IDENTITY,
        description="Which prompt suite to run",
    )
    model_configs: list["ModelConfig"] = Field(
        ...,
        min_length=1,
        max_length=MAX_MODELS_PER_REQUEST,
        description="List of model endpoints to benchmark",
    )
    samples: int = Field(
        default=1,
        ge=1,
        le=MAX_SAMPLES,
        description="How many times each prompt is sent to each model",
    )
    stream: bool = Field(
        default=False,
        description=(
            "Ask for streamed replies so the time to the first token is measured. "
            "Endpoints that do not stream are probed normally instead."
        ),
    )


class BenchmarkRunResponse(BaseModel):
    """Response schema for a benchmark run."""

    id: str
    name: str
    description: str
    status: BenchmarkRunStatus
    prompt_suite: PromptSuite
    created_at: datetime
    completed_at: datetime | None = None
    result_count: int = 0

    model_config = {"from_attributes": True}


# Resolve forward reference after ModelConfig is importable
from llm_verify.schemas.result import ModelConfig  # noqa: E402, TC001

BenchmarkRunCreate.model_rebuild()

"""Schemas for reference files: portable copies of a trusted model's probe results."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

MAX_REFERENCE_PROBES = 2000


class ReferenceProbe(BaseModel):
    """One prompt and what the trusted model answered."""

    prompt_category: str = Field(..., max_length=50)
    prompt_text: str = Field(..., max_length=20_000)
    response_text: str = Field(default="", max_length=200_000)
    error_message: str | None = Field(
        default=None,
        max_length=100,
        description="Short failure marker such as 'HTTP 429'; never the provider's error body",
    )
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    response_model: str | None = Field(default=None, max_length=200)
    sample_index: int | None = None
    first_token_ms: float | None = None

    model_config = {"from_attributes": True}


class Reference(BaseModel):
    """A trusted model's answers to the probe prompts, in a form that can be shared.

    Holds no API key, base URL, run ID or response ID.
    """

    format_version: Literal[1] = Field(
        default=1,
        description="File layout version; bumped when older readers could not use the file",
    )
    model_name: str = Field(..., min_length=1, max_length=100)
    provider: str = Field(..., min_length=1, max_length=50)
    source: str = Field(
        default="",
        max_length=500,
        description="Where the answers came from, e.g. 'official Anthropic API, default settings'",
    )
    created_at: datetime
    probes: list[ReferenceProbe] = Field(..., min_length=1, max_length=MAX_REFERENCE_PROBES)


class ReferenceExportRequest(BaseModel):
    """Request to turn one model's stored results into a reference file."""

    run_ids: list[str] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Benchmark runs to take results from (a deep analysis makes one per suite)",
    )
    model_name: str | None = Field(
        default=None,
        description="Model to select when the runs contain more than one",
    )
    source: str = Field(default="", max_length=500)


class ReferenceComparisonRequest(BaseModel):
    """Request to compare stored suspect results against a reference file."""

    reference: Reference
    suspect_run_ids: list[str] = Field(..., min_length=1, max_length=20)
    suspect_model_name: str | None = Field(
        default=None,
        description="Model to select when the suspect runs contain more than one",
    )


class ReferenceComparison(BaseModel):
    """Result of comparing a suspect model against a reference file."""

    reference_model: str
    reference_source: str = ""
    suspect_model: str
    overall_similarity: float = Field(..., ge=0.0, le=1.0)
    dimensions: dict[str, float] = Field(default_factory=dict)
    verdict: str = Field(..., description="MATCH, MISMATCH, or INCONCLUSIVE")
    details: str = ""

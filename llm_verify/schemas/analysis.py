"""Pydantic schemas for deep analysis requests and reports."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from llm_verify.schemas.benchmark import MAX_MODELS_PER_REQUEST, MAX_SAMPLES, PromptSuite
from llm_verify.schemas.result import ModelConfig


class DeepAnalysisRequest(BaseModel):
    """Request to run a deep analysis against one or more suspect models."""

    name: str = Field(
        default="Deep Analysis",
        min_length=1,
        max_length=255,
        description="Name for this analysis run",
    )
    model_configs: list[ModelConfig] = Field(
        ...,
        min_length=1,
        max_length=MAX_MODELS_PER_REQUEST,
        description="List of suspect model endpoints to analyze",
    )
    suites: list[str] = Field(
        default=["identity", "capability", "fingerprint"],
        min_length=1,
        description="Which prompt suites to run (default: all three)",
    )
    samples: int = Field(
        default=1,
        ge=1,
        le=MAX_SAMPLES,
        description=(
            "How many times each prompt is sent. Two or more lets the report check "
            "that repeats of one prompt are handled the same way."
        ),
    )
    stream: bool = Field(
        default=False,
        description="Ask for streamed replies so the time to the first token is measured",
    )

    @field_validator("suites")
    @classmethod
    def _known_suites_once(cls, suites: list[str]) -> list[str]:
        """Reject misspelled suites instead of skipping them, and drop repeats."""
        known = [suite.value for suite in PromptSuite]
        unknown = [name for name in suites if name not in known]
        if unknown:
            msg = f"Unknown suite: {', '.join(unknown)}. Choose from: {', '.join(known)}."
            raise ValueError(msg)
        # Naming a suite twice would send, and bill, its prompts twice.
        return list(dict.fromkeys(suites))


class SuitePlan(BaseModel):
    """One prompt suite an analysis would run."""

    suite: str
    prompts: int


class AnalysisPlan(BaseModel):
    """What an analysis would send, worked out without sending anything."""

    models: list[str]
    suites: list[SuitePlan]
    samples: int
    requests_per_model: int
    total_requests: int
    max_retries: int = Field(
        default=0,
        description="Times a rate-limited or temporarily failing request is sent again",
    )
    max_total_requests: int = Field(
        description="Requests sent in the worst case, when every one is retried to the limit",
    )
    estimated_input_tokens: int = Field(
        description=(
            "Rough input-token total at 4 characters per token. Output tokens depend on "
            "the model and are usually the larger part of the cost."
        ),
    )

class RedFlag(BaseModel):
    """A single red flag detected during analysis."""

    severity: str = Field(
        ...,
        description="HIGH, MEDIUM, or LOW",
    )
    category: str = Field(
        ...,
        description="Category (identity, consistency, latency, similarity, capability)",
    )
    description: str = Field(..., description="Human-readable explanation")
    evidence: str = Field(default="", description="Supporting data")


class GradedSummary(BaseModel):
    """How many probes with one correct answer the model got right."""

    passed: int = 0
    total: int = 0
    basic_passed: int = Field(
        default=0,
        description="Correct answers among tasks any current premium model should solve",
    )
    basic_total: int = 0


class SamplingSummary(BaseModel):
    """What repeats of the same prompt showed. Empty unless samples > 1."""

    repeated_prompts: int = Field(
        default=0,
        description="Prompts that got two or more successful answers",
    )
    input_token_spread: int | None = Field(
        default=None,
        description=(
            "Largest difference in billed input tokens between repeats of one prompt; "
            "a fixed model bills the same prompt the same every time"
        ),
    )
    unstable_graded: int = Field(
        default=0,
        description="Graded prompts answered correctly on some repeats and wrongly on others",
    )
    identical_answers: float | None = Field(
        default=None,
        description="Share of repeated prompts whose answers were word-for-word identical",
    )


class ModelReport(BaseModel):
    """Analysis report for a single model."""

    model_name: str
    provider: str
    benchmark_run_ids: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of suite name → benchmark run ID",
    )
    identity_claims: list[str] = Field(
        default_factory=list,
        description="What the model claims to be from identity probes",
    )
    vendor_claims: list[str] = Field(
        default_factory=list,
        description="Companies the model says made it, from identity probes",
    )
    knowledge_cutoffs: list[str] = Field(
        default_factory=list,
        description="Knowledge cutoff dates mentioned",
    )
    avg_latency_ms: float = 0.0
    total_probes: int = 0
    successful_probes: int = 0
    errors: int = 0
    error_rate: float = 0.0
    timeout_rate: float = 0.0
    evidence_quality: Literal["SUFFICIENT", "DEGRADED", "INSUFFICIENT"] = "INSUFFICIENT"
    input_tokens_used: int = Field(
        default=0,
        description="Input tokens the endpoint reported across all probes of this model",
    )
    output_tokens_used: int = Field(
        default=0,
        description="Output tokens the endpoint reported across all probes of this model",
    )
    output_tokens_per_second: float | None = Field(
        default=None,
        description="Generation speed across successful probes; None when none were timed",
    )
    proxy_indicators: list[str] = Field(
        default_factory=list,
        description="Response excerpts that mention a proxy, relay, or intermediary",
    )
    response_models: list[str] = Field(
        default_factory=list,
        description="Model names the API reported in its own response metadata",
    )
    extra_input_tokens: int | None = Field(
        default=None,
        description=(
            "Smallest input-token overhead beyond the prompt across all probes; "
            "a large value means every request carried extra text"
        ),
    )
    graded: GradedSummary = Field(default_factory=GradedSummary)
    avg_first_token_ms: float | None = Field(
        default=None,
        description="Average time to the first streamed text; None when nothing was streamed",
    )
    streamed_tokens_per_second: float | None = Field(
        default=None,
        description="Generation speed after the first token, across streamed probes",
    )
    sampling: SamplingSummary = Field(default_factory=SamplingSummary)
    fingerprint: dict[str, object] = Field(default_factory=dict)


class CrossModelComparison(BaseModel):
    """Comparison between two models to check if they're the same."""

    model_a: str
    model_b: str
    similarity_score: float = Field(
        ge=0.0,
        le=1.0,
        description="0.0 = completely different, 1.0 = likely same model",
    )
    shared_phrases: list[str] = Field(
        default_factory=list,
        description="Notable identical phrases across models",
    )
    identical_answers: int = Field(
        default=0,
        description="Prompts where both models gave the same long answer word for word",
    )
    compared_answers: int = Field(
        default=0,
        description="Prompts both models answered at length, without one correct answer",
    )
    verdict: str = Field(
        default="",
        description=(
            "SAME_MODEL (identical answers), SIMILAR_STYLE (not evidence on its own), "
            "DIFFERENT_MODELS, or INCONCLUSIVE"
        ),
    )


class DeepAnalysisReport(BaseModel):
    """Complete deep analysis report with all findings."""

    report_id: str | None = Field(
        default=None,
        description="ID the report is saved under; fetch it again from /analysis/deep/jobs/{id}",
    )
    name: str
    started_at: datetime
    completed_at: datetime | None = None
    model_reports: list[ModelReport] = Field(default_factory=list)
    cross_model_comparisons: list[CrossModelComparison] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)
    verdict: str = Field(
        default="INCONCLUSIVE",
        description=(
            "FRAUD_DETECTED, SUSPICIOUS, NO_FRAUD_SIGNALS, or INCONCLUSIVE. "
            "NO_FRAUD_SIGNALS is not proof of model identity."
        ),
    )
    summary: str = Field(default="", description="Human-readable summary")


class AnalysisProgress(BaseModel):
    """How far a running analysis has got."""

    completed_requests: int
    total_requests: int


class AnalysisJobResponse(BaseModel):
    """A deep analysis that is running, finished, failed, or cancelled."""

    id: str
    name: str
    status: Literal["running", "completed", "failed", "cancelled"]
    created_at: datetime
    completed_at: datetime | None = None
    verdict: str | None = Field(default=None, description="Set once the analysis has completed")
    error: str | None = Field(
        default=None,
        description="Why a failed or cancelled analysis has no report",
    )
    progress: AnalysisProgress | None = Field(
        default=None,
        description="Requests answered so far; only while the analysis is running",
    )
    report: DeepAnalysisReport | None = Field(
        default=None,
        description="The full report; only on a completed analysis fetched by ID",
    )

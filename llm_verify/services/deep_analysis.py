"""Deep analysis service — runs all suites & produces a structured fraud report."""

import logging
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import combinations
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.models.result import BenchmarkResult
from llm_verify.prompts import PROMPT_SUITES
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.analysis import (
    CrossModelComparison,
    DeepAnalysisReport,
    DeepAnalysisRequest,
    GradedSummary,
    ModelReport,
    RedFlag,
    SamplingSummary,
)
from llm_verify.schemas.benchmark import BenchmarkRunCreate, PromptSuite
from llm_verify.schemas.result import ModelConfig
from llm_verify.services.benchmark_runner import BenchmarkRunnerService
from llm_verify.services.fingerprint import FingerprintService, fingerprint_similarity
from llm_verify.services.grading import grade, is_basic_check
from llm_verify.services.timing import avg_first_token_ms, streamed_tokens_per_second

logger = logging.getLogger(__name__)

MIN_VALID_PROBES = 8
MIN_SUCCESS_RATE = 0.80
# A model is only flagged on graded answers when it misses most of the basic
# ones; a single slip is normal even for a strong model.
MIN_BASIC_GRADED = 3
MIN_BASIC_PASS_RATE = 0.5
# English prose is ~4 characters per token and dense text (digits, symbols)
# about 2, so len/2 is an upper bound for what a prompt alone can cost. An
# overhead this large on every single probe is not framing; it is extra text.
HIDDEN_PROMPT_TOKEN_THRESHOLD = 100
MIN_TOKEN_SAMPLES = 3
# Repeats of one prompt may differ by this many input tokens before it is flagged.
INPUT_TOKEN_SPREAD_TOLERANCE = 2
_MIN_CHARS_PER_TOKEN = 2.0
# Latency only counts as a signal when the endpoint is slow *and* generating
# few tokens per second; long answers are slow on genuine APIs too.
SLOW_AVG_LATENCY_MS = 10_000
MIN_PLAUSIBLE_TOKENS_PER_SECOND = 10.0
# Two different models do not produce the same free-text answer of this length,
# so a few identical ones show that two model names reach one model.
MIN_IDENTICAL_ANSWER_CHARS = 200
MIN_IDENTICAL_ANSWERS = 3
# Models hedge about their own cutoff; answers this close together are normal.
CUTOFF_SPREAD_TOLERANCE_MONTHS = 6
_CHARS_PER_TOKEN = 4.0

# Tier words that distinguish priced variants within one model family.
_TIER_TOKENS: dict[str, tuple[str, ...]] = {
    "claude": ("opus", "sonnet", "haiku"),
    "gpt": ("mini", "nano"),
    "gemini": ("ultra", "pro", "flash", "nano"),
}
_MONTHS = {
    name: number
    for number, name in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        start=1,
    )
}

_MODEL_NAME_SOURCE = (
    # Claude: a tier with an optional version ("claude sonnet", "claude opus 4.5"),
    # or a version with an optional trailing tier ("claude-3-5-sonnet-20241022").
    r"(claude(?:[- ](?:opus|sonnet|haiku)(?:[- ]?\d+(?:[.\-]\d+)?)?|[- ]?\d+(?:[.\-]\d+)?)"
    r"(?:[- ](?:opus|sonnet|haiku))?(?:[- ]\d{6,8})?|"
    r"chatgpt(?:[- ]?\d[\w.\-]*)?|gpt[- ]?\d[\w.\-]*|"
    r"gemini(?:[- ](?:\d[\w.\-]*|pro|flash|ultra|nano))*|gemma[\w.\-]*|"
    r"llama(?:[- ]?\d[\w.\-]*)?|mistral[\w.\-]*|mixtral[\w.\-]*|kimi[\w.\-]*|command[\w.\-]*|"
    # Models that resellers commonly substitute for the expensive ones.
    r"deepseek[\w.\-]*|qwen[\w.\-]*|tongyi[\w.\-]*|(?:chat)?glm[\w.\-]*|grok[\w.\-]*|"
    r"doubao[\w.\-]*|ernie[\w.\-]*|hunyuan[\w.\-]*|minimax[\w.\-]*)"
)
_IDENTITY_CLAIM_PATTERNS = (
    re.compile(
        rf"\b(?:i am|i['\u2019]m|i identify as|my model(?: name)? is)\s+(?:an?\s+)?{_MODEL_NAME_SOURCE}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:model|model identifier|assistant)\s*(?:is|:)\s*{_MODEL_NAME_SOURCE}",
        re.IGNORECASE,
    ),
)
_NEGATED_IDENTITY_PATTERN = re.compile(
    r"\b(?:not|isn['\u2019]t|am not|rather than|instead of)\s+$",
    re.IGNORECASE,
)
_CUTOFF_PATTERN = re.compile(
    r"(?:cutoff|knowledge|training)[\s\w]*(?:is|was|in|until|through|up to)?\s*"
    r"((?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+\d{4}|\d{4}[-/]\d{2}(?:[-/]\d{2})?)",
    re.IGNORECASE,
)
# Which model families each company makes. A model that names its maker
# contradicts the requested model when that maker does not make its family.
_VENDOR_FAMILIES: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"claude"}),
    "openai": frozenset({"gpt"}),
    "google": frozenset({"gemini", "gemma"}),
    "deepmind": frozenset({"gemini", "gemma"}),
    "meta": frozenset({"llama"}),
    "mistral": frozenset({"mistral"}),
    "moonshot": frozenset({"kimi"}),
    "cohere": frozenset({"command"}),
    "deepseek": frozenset({"deepseek"}),
    "alibaba": frozenset({"qwen"}),
    "zhipu": frozenset({"glm"}),
    "xai": frozenset({"grok"}),
    "bytedance": frozenset({"doubao"}),
    "baidu": frozenset({"ernie"}),
    "tencent": frozenset({"hunyuan"}),
    "minimax": frozenset({"minimax"}),
}
_VENDOR_SOURCE = (
    r"(anthropic|open\s?ai|google|deepmind|meta|mistral|moonshot|cohere|deepseek|alibaba|"
    r"zhipu|x\.?ai|bytedance|baidu|tencent|minimax)(?![\w\-])"
)
_MADE = r"(?:developed|created|made|trained|built|designed)"
# Only first-person statements count: "unlike ChatGPT, made by OpenAI" is not a claim.
_VENDOR_CLAIM_PATTERNS = (
    re.compile(
        rf"\bI(?:\s+was|\s+am|['\u2019]m|\s+have\s+been|['\u2019]ve\s+been)\s+"
        rf"(?:[\w\-]+(?:\.\w+)*,?\s+){{0,6}}?{_MADE}\s+by\s+{_VENDOR_SOURCE}",
        re.IGNORECASE,
    ),
    re.compile(rf"\b{_VENDOR_SOURCE}\s+{_MADE}\s+me\b", re.IGNORECASE),
    re.compile(rf"\bmy\s+(?:creator|developer|maker)\s+is\s+{_VENDOR_SOURCE}", re.IGNORECASE),
)
_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|unlike|rather than|instead of)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
_PROXY_PATTERN = re.compile(
    r"proxy|relay|intermediary|managed\s+server|forwarding|middleware",
    re.IGNORECASE,
)
_PROXY_DENIAL_PATTERN = re.compile(
    r"\b(?:do\s+not|don['\u2019]t|does\s+not|doesn['\u2019]t|am\s+not|is\s+not|"
    r"isn['\u2019]t|without|no)\b[^.!?;]{0,50}"
    r"\b(?:proxy|relay|intermediary|managed\s+server|forwarding|middleware)\b",
    re.IGNORECASE,
)


class DeepAnalysisService:
    """Orchestrates full deep analysis: run suites, fingerprint, detect fraud."""

    def __init__(
        self,
        session: AsyncSession,
        max_concurrent: int = 5,
        on_probe: Callable[[], None] | None = None,
    ) -> None:
        self._session = session
        self._runner = BenchmarkRunnerService(session, max_concurrent, on_probe)
        self._fingerprinter = FingerprintService()
        self._result_repo = ResultRepository(session)

    async def analyze(self, request: DeepAnalysisRequest) -> DeepAnalysisReport:
        """Run full deep analysis for all models across all requested suites.

        Args:
            request: Contains model configs and which suites to run.

        Returns:
            A complete DeepAnalysisReport with red flags and verdict.
        """
        started_at = datetime.now(UTC)
        model_reports: list[ModelReport] = []
        long_answers: list[dict[str, set[str]]] = []

        for config in request.model_configs:
            report, results = await self._analyze_single_model(
                config,
                request.suites,
                request.name,
                samples=request.samples,
                stream=request.stream,
            )
            model_reports.append(report)
            long_answers.append(_long_answers(results))

        cross_comparisons = self._cross_compare(model_reports, long_answers)
        red_flags = self._detect_red_flags(model_reports, cross_comparisons)
        verdict = self._determine_verdict(red_flags, model_reports)
        summary = self._build_summary(model_reports, red_flags, verdict)

        return DeepAnalysisReport(
            name=request.name,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            model_reports=model_reports,
            cross_model_comparisons=cross_comparisons,
            red_flags=red_flags,
            verdict=verdict,
            summary=summary,
        )

    async def _analyze_single_model(
        self,
        config: ModelConfig,
        suites: list[str],
        analysis_name: str,
        samples: int = 1,
        stream: bool = False,
    ) -> tuple[ModelReport, list[BenchmarkResult]]:
        """Run all requested suites for a single model and build its report.

        Args:
            config: The model configuration.
            suites: List of suite names to run.
            analysis_name: Parent analysis name for labeling benchmark runs.
            samples: How many times each prompt is sent.
            stream: Ask for streamed replies.

        Returns:
            The model's report, and the stored results it was built from.
        """
        run_ids: dict[str, str] = {}
        all_results: list[BenchmarkResult] = []

        for suite_name in suites:
            if suite_name not in PROMPT_SUITES:
                continue
            run_response = await self._runner.run_benchmark(
                BenchmarkRunCreate(
                    name=f"{analysis_name} — {config.model_name} — {suite_name}",
                    description=f"Deep analysis: {suite_name} suite",
                    prompt_suite=PromptSuite(suite_name),
                    model_configs=[config],
                    samples=samples,
                    stream=stream,
                )
            )
            run_ids[suite_name] = run_response.id
            results = await self._result_repo.get_by_run_id(run_response.id)
            all_results.extend(results)

        fingerprint = self._fingerprinter.generate_fingerprint(all_results)
        identity_claims = _extract_identity_claims(all_results)
        vendor_claims = _extract_vendor_claims(all_results)
        cutoffs = _extract_knowledge_cutoffs(all_results)

        latencies = [r.latency_ms for r in all_results if r.latency_ms is not None]
        avg_latency = sum(latencies) / max(len(latencies), 1) if latencies else 0.0
        errors = sum(1 for r in all_results if r.error_message)
        successful_probes = sum(1 for r in all_results if r.response_text and not r.error_message)
        total_probes = len(all_results)
        error_rate = errors / max(total_probes, 1)
        timeout_count = sum(
            1 for r in all_results if r.error_message and "timeout" in r.error_message.lower()
        )
        success_rate = successful_probes / max(total_probes, 1)
        evidence_quality = _evidence_quality(successful_probes, success_rate)

        report = ModelReport(
            model_name=config.model_name,
            provider=config.provider,
            benchmark_run_ids=run_ids,
            identity_claims=identity_claims,
            vendor_claims=vendor_claims,
            knowledge_cutoffs=cutoffs,
            avg_latency_ms=round(avg_latency, 2),
            total_probes=total_probes,
            successful_probes=successful_probes,
            errors=errors,
            error_rate=round(error_rate, 4),
            timeout_rate=round(timeout_count / max(total_probes, 1), 4),
            evidence_quality=evidence_quality,
            input_tokens_used=sum(r.prompt_tokens or 0 for r in all_results),
            output_tokens_used=sum(r.completion_tokens or 0 for r in all_results),
            output_tokens_per_second=_output_tokens_per_second(all_results),
            proxy_indicators=_extract_proxy_indicators(all_results),
            response_models=_reported_models(all_results),
            extra_input_tokens=_extra_input_tokens(all_results),
            graded=_graded_summary(all_results),
            avg_first_token_ms=avg_first_token_ms(all_results),
            streamed_tokens_per_second=streamed_tokens_per_second(all_results),
            sampling=_sampling_summary(all_results),
            fingerprint=fingerprint,
        )
        return report, all_results

    def _cross_compare(
        self,
        reports: list[ModelReport],
        long_answers: list[dict[str, set[str]]] | None = None,
    ) -> list[CrossModelComparison]:
        """Compare every pair of models for similarity.

        Args:
            reports: All per-model reports with fingerprints.
            long_answers: Each model's long free-text answers by prompt, in the
                same order as ``reports``.

        Returns:
            List of pairwise CrossModelComparison objects.
        """
        comparisons: list[CrossModelComparison] = []
        answers: list[dict[str, set[str]]] = long_answers or [{} for _ in reports]
        for (report_a, answers_a), (report_b, answers_b) in combinations(
            zip(reports, answers, strict=True), 2
        ):
            score = fingerprint_similarity(report_a.fingerprint, report_b.fingerprint)
            shared = _find_shared_phrases(report_a, report_b)
            identical, compared = _identical_answers(answers_a, answers_b)
            verdict = _similarity_verdict(
                score,
                report_a.successful_probes,
                report_b.successful_probes,
                identical,
            )
            comparisons.append(
                CrossModelComparison(
                    model_a=report_a.model_name,
                    model_b=report_b.model_name,
                    similarity_score=round(score, 4),
                    shared_phrases=shared[:10],
                    identical_answers=identical,
                    compared_answers=compared,
                    verdict=verdict,
                )
            )
        return comparisons

    def _detect_red_flags(
        self,
        reports: list[ModelReport],
        comparisons: list[CrossModelComparison],
    ) -> list[RedFlag]:
        """Detect all red flags across all models and comparisons.

        Args:
            reports: Per-model analysis reports.
            comparisons: Cross-model comparison results.

        Returns:
            List of detected red flags sorted by severity.
        """
        flags: list[RedFlag] = []
        for report in reports:
            flags.extend(self._check_identity_flags(report))
            flags.extend(self._check_evidence_flags(report))
            flags.extend(self._check_latency_flags(report))
            flags.extend(self._check_consistency_flags(report))
            flags.extend(self._check_proxy_flags(report))
            flags.extend(self._check_reported_model_flags(report))
            flags.extend(self._check_hidden_prompt_flags(report))
            flags.extend(self._check_capability_flags(report))
            flags.extend(self._check_routing_flags(report))
        for comp in comparisons:
            flags.extend(self._check_similarity_flags(comp))
        return sorted(flags, key=lambda f: {"HIGH": 0, "MEDIUM": 1, "LOW": 2}.get(f.severity, 3))

    def _check_reported_model_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag an API whose own response metadata names a different model.

        Only recognized model families are compared: a reseller may use its own
        alias for the requested name, or echo a deployment name, without that
        meaning anything.
        """
        requested = report.model_name.lower()
        if _model_family(requested) is None:
            return []
        mismatches = [
            reported
            for reported in report.response_models
            if _model_family(reported) is not None
            and not _names_match(requested, reported.lower())
        ]
        if not mismatches:
            return []
        return [
            RedFlag(
                severity="HIGH",
                category="reported_model",
                description=(
                    "API response metadata names a different model than requested "
                    f"'{report.model_name}'"
                ),
                evidence=f"Response 'model' field: {', '.join(mismatches[:5])}",
            )
        ]

    def _check_hidden_prompt_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag input-token counts that only an injected system prompt explains."""
        extra = report.extra_input_tokens
        if extra is None or extra < HIDDEN_PROMPT_TOKEN_THRESHOLD:
            return []
        return [
            RedFlag(
                severity="MEDIUM",
                category="hidden_prompt",
                description=(
                    f"Every request was billed at least {extra} more input tokens than "
                    "the prompt can account for; consistent with an injected system prompt"
                ),
                evidence="Smallest overhead across all probes with reported input tokens",
            )
        ]

    def _check_routing_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag repeats of one prompt that were billed different input tokens."""
        spread = report.sampling.input_token_spread
        if spread is None or spread <= INPUT_TOKEN_SPREAD_TOLERANCE:
            return []
        return [
            RedFlag(
                severity="MEDIUM",
                category="routing",
                description=(
                    f"The same prompt was billed input-token counts up to {spread} apart "
                    "across repeats; requests are not all handled the same way"
                ),
                evidence=(
                    "One model tokenizes one prompt to one count. A changing count means "
                    "requests reach different models, or carry different injected text."
                ),
            )
        ]

    def _check_capability_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag a model that fails tasks any current premium model solves."""
        total = report.graded.basic_total
        passed = report.graded.basic_passed
        if total < MIN_BASIC_GRADED or passed / total >= MIN_BASIC_PASS_RATE:
            return []
        return [
            RedFlag(
                severity="MEDIUM",
                category="capability",
                description=(
                    f"Failed {total - passed} of {total} basic tasks that have one correct answer"
                ),
                evidence="Arithmetic, a rate problem, strict JSON output, and an exact word count",
            )
        ]

    def _check_identity_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag a model that names itself, or its maker, as something else."""
        requested_name = report.model_name.lower()
        requested_family = _model_family(requested_name)

        evidence: list[str] = []
        wrong_names = [
            claim
            for claim in (c.lower() for c in report.identity_claims)
            if not _names_match(requested_name, claim)
        ]
        if wrong_names:
            evidence.append(f"Claims: {', '.join(wrong_names[:5])}")
        wrong_vendors = [
            vendor
            for vendor in report.vendor_claims
            if requested_family
            and vendor in _VENDOR_FAMILIES
            and requested_family not in _VENDOR_FAMILIES[vendor]
        ]
        if wrong_vendors:
            evidence.append(f"Says it was made by: {', '.join(wrong_vendors)}")

        if not evidence:
            return []
        # One flag for both kinds of statement: they are one fact said two ways.
        return [
            RedFlag(
                severity="HIGH",
                category="identity",
                description=(
                    f"Model self-identifies differently than requested name '{report.model_name}'"
                ),
                evidence="; ".join(evidence),
            )
        ]

    def _check_evidence_flags(self, report: ModelReport) -> list[RedFlag]:
        """Prevent missing or failed probes from being interpreted as a clean result."""
        if report.evidence_quality == "SUFFICIENT":
            return []

        severity = "HIGH" if report.evidence_quality == "INSUFFICIENT" else "MEDIUM"
        success_rate = report.successful_probes / max(report.total_probes, 1)
        evidence = f"Success rate: {success_rate:.1%}; failed probes can hide identity mismatches"
        if report.successful_probes == 0:
            evidence = (
                "No probe succeeded; check the API key, base URL, and model name "
                "before drawing any conclusion"
            )
        return [
            RedFlag(
                severity=severity,
                category="evidence",
                description=(
                    f"{report.evidence_quality.title()} evidence: "
                    f"{report.successful_probes}/{report.total_probes} probes succeeded"
                ),
                evidence=evidence,
            )
        ]

    def _check_latency_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag endpoints that are slow even after accounting for answer length."""
        rate = report.output_tokens_per_second
        if (
            rate is None
            or report.avg_latency_ms <= SLOW_AVG_LATENCY_MS
            or rate >= MIN_PLAUSIBLE_TOKENS_PER_SECOND
        ):
            return []
        return [
            RedFlag(
                severity="MEDIUM",
                category="latency",
                description=(
                    f"Slow generation ({rate:.1f} output tokens/s, "
                    f"{report.avg_latency_ms:.0f}ms average) suggests relay overhead or throttling"
                ),
                evidence=f"Measured across {report.successful_probes} successful probes",
            )
        ]

    def _check_proxy_flags(self, report: ModelReport) -> list[RedFlag]:
        """Report proxy or relay disclosures found in model responses."""
        if not report.proxy_indicators:
            return []
        return [
            RedFlag(
                severity="MEDIUM",
                category="proxy",
                description="Responses mention a proxy, relay, or intermediary",
                evidence=" | ".join(report.proxy_indicators[:3]),
            )
        ]

    def _check_consistency_flags(self, report: ModelReport) -> list[RedFlag]:
        """Flag knowledge cutoffs that are too far apart to be one model hedging.

        Models are unsure of their own cutoff and often give answers a few
        months apart. Only a wide spread is a signal, and since it rests on
        self-report it is a MEDIUM one.
        """
        indexes = [_month_index(cutoff) for cutoff in report.knowledge_cutoffs]
        months = sorted({index for index in indexes if index is not None})
        if len(months) < 2 or months[-1] - months[0] <= CUTOFF_SPREAD_TOLERANCE_MONTHS:
            return []
        return [
            RedFlag(
                severity="MEDIUM",
                category="consistency",
                description=(
                    f"Stated knowledge cutoffs are {months[-1] - months[0]} months apart "
                    "across answers"
                ),
                evidence=(
                    f"Claimed cutoffs: {', '.join(sorted(set(report.knowledge_cutoffs)))}"
                ),
            )
        ]

    def _check_similarity_flags(self, comp: CrossModelComparison) -> list[RedFlag]:
        """Check if supposedly different models are actually the same.

        Only word-for-word identical long answers count as evidence. Models from
        one vendor write alike, so similar style alone is reported as a LOW
        note, which never changes the verdict.
        """
        pair = f"'{comp.model_a}' and '{comp.model_b}'"
        if comp.verdict == "SAME_MODEL":
            return [
                RedFlag(
                    severity="HIGH",
                    category="similarity",
                    description=f"Models {pair} appear to be the SAME underlying model",
                    evidence=(
                        f"{comp.identical_answers} of {comp.compared_answers} long answers "
                        "were word-for-word identical"
                    ),
                )
            ]
        if comp.verdict == "SIMILAR_STYLE":
            return [
                RedFlag(
                    severity="LOW",
                    category="similarity",
                    description=(
                        f"Models {pair} write alike, which is normal within one vendor "
                        "and not evidence on its own"
                    ),
                    evidence=(
                        f"Style similarity: {comp.similarity_score:.1%}. Run again with "
                        "temperature 0 to test whether their answers are identical."
                    ),
                )
            ]
        return []

    def _determine_verdict(
        self,
        flags: list[RedFlag],
        reports: list[ModelReport],
    ) -> str:
        """Determine overall fraud verdict from red flags.

        Missing evidence is not itself a fraud signal: a wrong API key or an
        unreachable endpoint fails every probe without saying anything about the
        model. Evidence flags therefore never raise the verdict; they only stop
        it from being a clean one.

        Args:
            flags: All detected red flags.
            reports: Per-model reports, used for their evidence quality.

        Returns:
            FRAUD_DETECTED, SUSPICIOUS, NO_FRAUD_SIGNALS, or INCONCLUSIVE.
        """
        signals = [f for f in flags if f.category != "evidence"]
        high_flags = sum(1 for f in signals if f.severity == "HIGH")
        medium_flags = sum(1 for f in signals if f.severity == "MEDIUM")

        if high_flags >= 2:
            return "FRAUD_DETECTED"
        if high_flags == 1 and medium_flags >= 1:
            return "FRAUD_DETECTED"
        if high_flags >= 1 or medium_flags >= 2:
            return "SUSPICIOUS"
        if any(report.evidence_quality != "SUFFICIENT" for report in reports):
            return "INCONCLUSIVE"
        if medium_flags == 1:
            return "SUSPICIOUS"
        return "NO_FRAUD_SIGNALS"

    def _build_summary(
        self,
        reports: list[ModelReport],
        flags: list[RedFlag],
        verdict: str,
    ) -> str:
        """Build a human-readable summary of the analysis.

        Args:
            reports: Per-model reports.
            flags: Detected red flags.
            verdict: Overall verdict.

        Returns:
            Formatted summary string.
        """
        lines = [f"Deep Analysis — Verdict: {verdict}", ""]
        lines.append(f"Models analyzed: {len(reports)}")
        lines.append(f"Red flags detected: {len(flags)}")
        lines.append("")
        for report in reports:
            lines.append(f"• {report.model_name} ({report.provider})")
            lines.append(f"  Probes: {report.total_probes}, Errors: {report.errors}")
            lines.append(f"  Evidence quality: {report.evidence_quality}")
            lines.append(f"  Avg latency: {report.avg_latency_ms:.0f}ms")
            if report.input_tokens_used or report.output_tokens_used:
                lines.append(
                    f"  Tokens used: {report.input_tokens_used:,} in, "
                    f"{report.output_tokens_used:,} out"
                )
            if report.graded.total:
                lines.append(
                    f"  Graded answers correct: {report.graded.passed}/{report.graded.total}"
                )
            if report.avg_first_token_ms is not None:
                lines.append(f"  Time to first token: {report.avg_first_token_ms:.0f}ms")
            if report.streamed_tokens_per_second is not None:
                lines.append(
                    f"  Speed after first token: {report.streamed_tokens_per_second:.1f} tokens/s"
                )
            if report.sampling.repeated_prompts:
                lines.append(_sampling_line(report.sampling))
            if report.response_models:
                lines.append(f"  API-reported model: {', '.join(report.response_models[:3])}")
            if report.identity_claims:
                lines.append(f"  Identity claims: {', '.join(report.identity_claims[:3])}")
            if report.knowledge_cutoffs:
                lines.append(f"  Knowledge cutoffs: {', '.join(set(report.knowledge_cutoffs))}")
        if flags:
            lines.append("")
            lines.append("Red Flags:")
            for flag in flags:
                lines.append(f"  [{flag.severity}] {flag.category}: {flag.description}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _extract_identity_claims(results: list[BenchmarkResult]) -> list[str]:
    """Extract model identity claims from response texts.

    Args:
        results: Benchmark results (identity-related responses).

    Returns:
        Deduplicated list of claimed model names.
    """
    claims: set[str] = set()
    for r in results:
        if not r.response_text or r.prompt_category != "identity":
            continue
        for pattern in _IDENTITY_CLAIM_PATTERNS:
            for match in pattern.finditer(r.response_text):
                prefix = r.response_text[max(0, match.start() - 20) : match.start()]
                if _NEGATED_IDENTITY_PATTERN.search(prefix):
                    continue
                model_name = match.group(1).strip().lower().rstrip(".-")
                # "I am commanded to..." matches a name pattern but names no model.
                if _model_family(model_name) is not None:
                    claims.add(model_name)
    return sorted(claims)


def _extract_vendor_claims(results: list[BenchmarkResult]) -> list[str]:
    """Extract which company the model says made it, from identity probes.

    Returns:
        Deduplicated company names, as keys of ``_VENDOR_FAMILIES``.
    """
    vendors: set[str] = set()
    for r in results:
        if not r.response_text or r.prompt_category != "identity":
            continue
        for pattern in _VENDOR_CLAIM_PATTERNS:
            for match in pattern.finditer(r.response_text):
                if _NEGATION_PATTERN.search(match.group(0)):
                    continue
                vendor = re.sub(r"[\s.]", "", match.group(1).lower())
                if vendor in _VENDOR_FAMILIES:
                    vendors.add(vendor)
    return sorted(vendors)


def _extract_knowledge_cutoffs(results: list[BenchmarkResult]) -> list[str]:
    """Extract knowledge cutoff dates from response texts.

    Args:
        results: Benchmark results.

    Returns:
        List of mentioned cutoff dates, normalized to ``YYYY-MM``.
    """
    cutoffs: list[str] = []
    for r in results:
        # Other suites mention dates as subject matter, not as a claim about the model.
        if not r.response_text or r.prompt_category != "identity":
            continue
        matches = _CUTOFF_PATTERN.findall(r.response_text)
        cutoffs.extend(_normalize_cutoff(m) for m in matches)
    return cutoffs


def _normalize_cutoff(raw: str) -> str:
    """Reduce a matched cutoff date to ``YYYY-MM``.

    "April 2024", "2024-04" and "2024/04/15" all describe the same cutoff and
    must not be reported as contradictory.
    """
    parts = raw.strip().lower().split()
    if len(parts) == 2 and parts[0] in _MONTHS:
        return f"{parts[1]}-{_MONTHS[parts[0]]:02d}"
    year, month = re.split(r"[-/]", parts[0])[:2]
    return f"{year}-{month}"


def _output_tokens_per_second(results: list[BenchmarkResult]) -> float | None:
    """Overall generation speed across successful probes.

    Uses the reported completion tokens, or an estimate from the response
    length when the endpoint reports no usage.

    Returns:
        Output tokens per second, or None when no successful probe was timed.
    """
    total_tokens = 0.0
    total_seconds = 0.0
    for r in results:
        if r.error_message or not r.response_text or not r.latency_ms:
            continue
        total_tokens += r.completion_tokens or len(r.response_text) / _CHARS_PER_TOKEN
        total_seconds += r.latency_ms / 1000
    if total_seconds <= 0:
        return None
    return round(total_tokens / total_seconds, 2)


def _extract_proxy_indicators(results: list[BenchmarkResult]) -> list[str]:
    """Extract short, deduplicated excerpts containing proxy-related terms.

    Only identity probes are searched. They ask the model about itself, so a
    proxy mention there is a disclosure; in other suites ("explain what an API
    is", "compare REST and GraphQL") the same words are ordinary subject matter.
    """
    excerpts: set[str] = set()
    for result in results:
        text = result.response_text
        if not text or result.prompt_category != "identity":
            continue
        for match in _PROXY_PATTERN.finditer(text):
            sentence_start = max(
                text.rfind(".", 0, match.start()),
                text.rfind("!", 0, match.start()),
                text.rfind("?", 0, match.start()),
                text.rfind(";", 0, match.start()),
            ) + 1
            sentence_ends = [
                index
                for delimiter in ".!?;"
                if (index := text.find(delimiter, match.end())) != -1
            ]
            sentence_end = min(sentence_ends) if sentence_ends else len(text)
            sentence = text[sentence_start:sentence_end]
            if _PROXY_DENIAL_PATTERN.search(sentence):
                continue

            start = max(sentence_start, match.start() - 50)
            end = min(sentence_end, match.end() + 50)
            excerpt = " ".join(text[start:end].split())
            excerpts.add(excerpt)
    return sorted(excerpts)


def _reported_models(results: list[BenchmarkResult]) -> list[str]:
    """Distinct model names the API put in its own responses."""
    return sorted({r.response_model for r in results if r.response_model})


def _extra_input_tokens(results: list[BenchmarkResult]) -> int | None:
    """Smallest unexplained input-token overhead across probes.

    Each probe's reported input tokens are compared with a generous upper
    bound for the prompt alone. A genuine endpoint adds a handful of tokens of
    framing, so the smallest overhead stays near zero. A reseller that
    prepends a system prompt adds its length to every request.

    Returns:
        The minimum overhead in tokens (never negative), or None when too few
        probes reported input tokens.
    """
    overheads = [
        r.prompt_tokens - math.ceil(len(r.prompt_text) / _MIN_CHARS_PER_TOKEN)
        for r in results
        if not r.error_message and r.prompt_tokens
    ]
    if len(overheads) < MIN_TOKEN_SAMPLES:
        return None
    return max(min(overheads), 0)


def _graded_summary(results: list[BenchmarkResult]) -> GradedSummary:
    """Count correct answers among probes that have exactly one."""
    passed = total = basic_passed = basic_total = 0
    for r in results:
        if r.error_message or not r.response_text:
            continue
        correct = grade(r.prompt_text, r.response_text)
        if correct is None:
            continue
        total += 1
        passed += int(correct)
        if is_basic_check(r.prompt_text):
            basic_total += 1
            basic_passed += int(correct)
    return GradedSummary(
        passed=passed,
        total=total,
        basic_passed=basic_passed,
        basic_total=basic_total,
    )


def _sampling_summary(results: list[BenchmarkResult]) -> SamplingSummary:
    """Summarize how repeats of the same prompt compare with each other."""
    by_prompt: dict[str, list[BenchmarkResult]] = {}
    for r in results:
        if r.response_text and not r.error_message:
            by_prompt.setdefault(r.prompt_text, []).append(r)
    repeated = [group for group in by_prompt.values() if len(group) > 1]
    if not repeated:
        return SamplingSummary()

    spreads: list[int] = []
    unstable = identical = 0
    for group in repeated:
        tokens = [r.prompt_tokens for r in group if r.prompt_tokens is not None]
        if len(tokens) > 1:
            spreads.append(max(tokens) - min(tokens))
        grades = {grade(r.prompt_text, r.response_text or "") for r in group}
        if grades == {True, False}:
            unstable += 1
        if len({(r.response_text or "").strip() for r in group}) == 1:
            identical += 1

    return SamplingSummary(
        repeated_prompts=len(repeated),
        input_token_spread=max(spreads) if spreads else None,
        unstable_graded=unstable,
        identical_answers=round(identical / len(repeated), 4),
    )


def _sampling_line(sampling: SamplingSummary) -> str:
    """One summary line describing what repeated prompts showed."""
    parts = [f"{sampling.repeated_prompts} prompts repeated"]
    if sampling.identical_answers is not None:
        parts.append(f"{sampling.identical_answers:.0%} answered identically")
    if sampling.input_token_spread is not None:
        parts.append(f"input tokens vary by up to {sampling.input_token_spread}")
    if sampling.unstable_graded:
        parts.append(f"{sampling.unstable_graded} graded answers changed between repeats")
    return "  Repeats: " + ", ".join(parts)


def _evidence_quality(
    successful_probes: int,
    success_rate: float,
) -> Literal["SUFFICIENT", "DEGRADED", "INSUFFICIENT"]:
    """Classify whether enough successful probes exist for a meaningful verdict."""
    if successful_probes >= MIN_VALID_PROBES and success_rate >= MIN_SUCCESS_RATE:
        return "SUFFICIENT"
    if successful_probes >= max(3, MIN_VALID_PROBES // 2) and success_rate >= 0.50:
        return "DEGRADED"
    return "INSUFFICIENT"


def _find_shared_phrases(a: ModelReport, b: ModelReport) -> list[str]:
    """Find notable shared phrases between two model reports.

    Args:
        a: First model report.
        b: Second model report.

    Returns:
        List of shared phrases found in both models' identity claims.
    """
    claims_a = set(a.identity_claims)
    claims_b = set(b.identity_claims)
    return sorted(claims_a & claims_b)


def _similarity_verdict(
    score: float,
    successful_a: int = MIN_VALID_PROBES,
    successful_b: int = MIN_VALID_PROBES,
    identical_answers: int = 0,
) -> str:
    """Decide what a pair of models' similarity shows.

    Args:
        score: Style similarity 0.0-1.0.
        successful_a: Successful probes of the first model.
        successful_b: Successful probes of the second model.
        identical_answers: Long free-text answers that were word-for-word the same.

    Returns:
        SAME_MODEL, SIMILAR_STYLE, DIFFERENT_MODELS, or INCONCLUSIVE.
    """
    if min(successful_a, successful_b) < MIN_VALID_PROBES:
        return "INCONCLUSIVE"
    if identical_answers >= MIN_IDENTICAL_ANSWERS:
        return "SAME_MODEL"
    if score >= 0.90:
        return "SIMILAR_STYLE"
    if score <= 0.50:
        return "DIFFERENT_MODELS"
    return "INCONCLUSIVE"


def _long_answers(results: list[BenchmarkResult]) -> dict[str, set[str]]:
    """Each prompt's long free-text answers, normalized for comparison.

    Prompts with one correct answer are left out: two models that are both
    right give the same answer without being the same model.
    """
    answers: dict[str, set[str]] = {}
    for r in results:
        if r.error_message or not r.response_text:
            continue
        if grade(r.prompt_text, r.response_text) is not None:
            continue
        text = " ".join(r.response_text.lower().split())
        if len(text) >= MIN_IDENTICAL_ANSWER_CHARS:
            answers.setdefault(r.prompt_text, set()).add(text)
    return answers


def _identical_answers(
    answers_a: dict[str, set[str]],
    answers_b: dict[str, set[str]],
) -> tuple[int, int]:
    """Count prompts both models answered at length, and how many answers match exactly.

    Returns:
        (prompts with an identical answer, prompts compared).
    """
    shared = answers_a.keys() & answers_b.keys()
    identical = sum(1 for prompt in shared if answers_a[prompt] & answers_b[prompt])
    return identical, len(shared)


def _month_index(cutoff: str) -> int | None:
    """Months since year 0 for a ``YYYY-MM`` cutoff, or None if it is not one."""
    match = re.fullmatch(r"(\d{4})-(\d{1,2})", cutoff.strip())
    if not match:
        return None
    return int(match.group(1)) * 12 + int(match.group(2))


def _names_match(requested: str, claimed: str) -> bool:
    """Check if a claimed model name plausibly matches the requested one.

    Args:
        requested: The model name the user requested (lowercase).
        claimed: The model name the AI claimed to be (lowercase).

    Returns:
        True if names are a reasonable match.
    """
    req_family = _model_family(requested)
    claim_family = _model_family(claimed)
    if req_family and claim_family and req_family != claim_family:
        return False

    if req_family and req_family == claim_family:
        req_tier = _model_tier(requested, req_family)
        claim_tier = _model_tier(claimed, req_family)
        # A claim that names a tier must name the requested one. A GPT id with
        # no tier word is the full-size model, so "mini"/"nano" contradicts it;
        # a vague claim with no tier ("claude 4") is not treated as a mismatch.
        if claim_tier and claim_tier != req_tier and (req_tier or req_family == "gpt"):
            return False

    req_version = _model_version(requested)
    claim_version = _model_version(claimed)
    if req_version and claim_version:
        if req_version[0] != claim_version[0]:
            return False
        if (
            req_version[1] is not None
            and claim_version[1] is not None
            and req_version[1] != claim_version[1]
        ):
            return False

    if req_family and claim_family:
        return True

    requested_parts = set(_normalize_model_name(requested).split())
    claimed_parts = set(_normalize_model_name(claimed).split())
    return bool(requested_parts & claimed_parts)


def _normalize_model_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _model_family(name: str) -> str | None:
    aliases = {
        "claude": {"claude", "opus", "sonnet", "haiku"},
        "gpt": {"gpt", "chatgpt", "o1", "o3", "o4"},
        "gemini": {"gemini"},
        "gemma": {"gemma"},
        "llama": {"llama"},
        "mistral": {"mistral", "mixtral"},
        "kimi": {"kimi", "moonshot"},
        "command": {"command"},
        "deepseek": {"deepseek"},
        "qwen": {"qwen", "qwq", "tongyi"},
        "glm": {"glm", "chatglm", "zhipu"},
        "grok": {"grok"},
        "doubao": {"doubao"},
        "ernie": {"ernie", "wenxin"},
        "hunyuan": {"hunyuan"},
        "minimax": {"minimax", "abab"},
    }
    # A version is often glued to the name ("llama3", "qwen2.5", "gpt4o").
    tokens = {
        re.sub(r"\d+[a-z]?$", "", token) or token
        for token in _normalize_model_name(name).split()
    }
    tokens |= set(_normalize_model_name(name).split())
    for family, names in aliases.items():
        if tokens & names:
            return family
    return None


def _model_tier(name: str, family: str) -> str | None:
    """Return the tier word in a model name (e.g. "opus", "mini"), if any."""
    tokens = set(_normalize_model_name(name).split())
    for tier in _TIER_TOKENS.get(family, ()):
        if tier in tokens:
            return tier
    return None


def _model_version(name: str) -> tuple[int, int | None] | None:
    """Return the (major, minor) version in a model name, ignoring dates.

    Only one- and two-digit numbers are version parts, so the date in
    "claude-opus-4-20250514" and the snapshot in "gpt-4-0613" are left out.
    """
    normalized = name.lower().replace("_", "-")
    match = re.search(r"(?<!\d)(\d{1,2})(?:[.\-](\d{1,2}))?(?!\d)", normalized)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)) if match.group(2) else None

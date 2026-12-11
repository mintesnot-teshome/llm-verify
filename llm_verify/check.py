"""One-shot check: probe an endpoint, build the fraud report, compare with a reference."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.adapters.factory import create_adapter
from llm_verify.config import get_settings
from llm_verify.models.result import BenchmarkResult
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.analysis import (
    AnalysisPlan,
    DeepAnalysisReport,
    DeepAnalysisRequest,
    ModelReport,
)
from llm_verify.schemas.reference import Reference, ReferenceComparison
from llm_verify.schemas.result import ModelConfig
from llm_verify.services.deep_analysis import DeepAnalysisService
from llm_verify.services.model_comparator import ModelComparatorService
from llm_verify.services.plan import plan_analysis
from llm_verify.services.reference import (
    ReferenceFileError,
    build_reference,
    compare_with_reference,
)

ALL_SUITES = ("identity", "capability", "fingerprint")

# Exit codes of the `check` command.
EXIT_CLEAN = 0
EXIT_SIGNALS = 1
EXIT_INCONCLUSIVE = 2
EXIT_COULD_NOT_RUN = 3


class CheckError(Exception):
    """The check could not be run as asked; the message is shown to the user."""


@dataclass(frozen=True)
class CheckOptions:
    """What one `check` run should do."""

    models: list[str]
    base_url: str = ""
    provider: str = ""
    protocol: str = ""
    api_key_env: str = ""
    suites: list[str] = field(default_factory=lambda: list(ALL_SUITES))
    samples: int = 1
    stream: bool = False
    temperature: float | None = None
    name: str = "llm-verify check"
    reference_path: Path | None = None
    save_reference_path: Path | None = None
    source: str = ""


@dataclass(frozen=True)
class CheckResult:
    """Everything one `check` run produced."""

    report: DeepAnalysisReport
    comparisons: list[ReferenceComparison] = field(default_factory=list)
    saved_reference: Reference | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        """0 nothing found, 1 fraud signals or a reference mismatch, 2 inconclusive."""
        verdicts = {comparison.verdict for comparison in self.comparisons}
        if self.report.verdict in {"FRAUD_DETECTED", "SUSPICIOUS"} or "MISMATCH" in verdicts:
            return EXIT_SIGNALS
        if self.report.verdict != "NO_FRAUD_SIGNALS" or "INCONCLUSIVE" in verdicts:
            return EXIT_INCONCLUSIVE
        return EXIT_CLEAN


async def run_check(options: CheckOptions, session: AsyncSession) -> CheckResult:
    """Probe the configured models, build the report, and use the reference files.

    Raises:
        CheckError: The options are unusable (bad URL, missing key, unreadable
            reference, or a reference requested for more than one model).
    """
    reference = _load_reference(options.reference_path)
    if options.save_reference_path and len(options.models) != 1:
        raise CheckError("--save-reference needs exactly one --model.")

    request = _build_request(options)
    _check_endpoints(request)
    settings = get_settings()
    service = DeepAnalysisService(session, settings.max_concurrent_calls)
    report = await service.analyze(request)

    comparisons: list[ReferenceComparison] = []
    saved: Reference | None = None
    notes: list[str] = []
    if reference is not None or options.save_reference_path:
        repo = ResultRepository(session)
        comparator = ModelComparatorService(session)
        for model_report in report.model_reports:
            results = await _model_results(repo, model_report)
            if reference is not None:
                comparisons.append(
                    compare_with_reference(
                        comparator, reference, results, model_report.model_name
                    )
                )
            if options.save_reference_path:
                saved, note = _reference_to_save(model_report, results, options.source)
                if note:
                    notes.append(note)

    if saved is not None and options.save_reference_path:
        options.save_reference_path.write_text(
            saved.model_dump_json(indent=2),
            encoding="utf-8",
        )
    return CheckResult(
        report=report,
        comparisons=comparisons,
        saved_reference=saved,
        notes=notes,
    )


def plan_check(options: CheckOptions) -> AnalysisPlan:
    """Work out what a check would send, without sending anything.

    Raises:
        CheckError: The options are unusable (bad URL, missing key, unknown suite).
    """
    request = _build_request(options)
    _check_endpoints(request)
    return plan_analysis(request, get_settings().benchmark_max_retries)


def render_plan(plan: AnalysisPlan) -> str:
    """Format a dry run for the terminal."""
    suites = ", ".join(f"{suite.suite} {suite.prompts}" for suite in plan.suites)
    prompts = sum(suite.prompts for suite in plan.suites)
    lines = [
        "Dry run: nothing was sent.",
        "",
        f"Models: {', '.join(plan.models)}",
        f"Prompts per model: {prompts} ({suites}), each sent {plan.samples} time(s)",
        f"Requests: {plan.total_requests:,}",
    ]
    if plan.max_retries:
        lines.append(
            f"  up to {plan.max_total_requests:,} if every request fails and is "
            f"retried {plan.max_retries} time(s)"
        )
    lines.append(f"Input tokens: roughly {plan.estimated_input_tokens:,}")
    lines.append("Output tokens depend on the model and are usually the larger part of the cost.")
    return "\n".join(lines)

def _reference_to_save(
    report: ModelReport,
    results: list[BenchmarkResult],
    source: str,
) -> tuple[Reference | None, str]:
    """Build the reference to save, or explain why this run should not become one."""
    if report.evidence_quality != "SUFFICIENT":
        return None, (
            f"Reference not saved: only {report.successful_probes} of "
            f"{report.total_probes} probes succeeded, which is too few to trust."
        )
    try:
        return build_reference(results, source), ""
    except ReferenceFileError as exc:
        return None, f"Reference not saved: {exc}"


def render_text(result: CheckResult) -> str:
    """Format a check result for the terminal."""
    lines = [result.report.summary]
    for comparison in result.comparisons:
        lines.append("")
        lines.append(
            f"Compared with reference '{comparison.reference_model}': "
            f"{comparison.suspect_model} is {comparison.overall_similarity:.0%} similar"
        )
        lines.extend(f"  {line}" for line in comparison.details.splitlines())
    return "\n".join(lines)


def render_json(result: CheckResult) -> str:
    """Serialize a check result as one JSON document."""
    return json.dumps(
        {
            "exit_code": result.exit_code,
            "report": result.report.model_dump(mode="json"),
            "reference_comparisons": [c.model_dump(mode="json") for c in result.comparisons],
        },
        indent=2,
    )


def trust_host(base_url: str) -> None:
    """Let this process call the host the operator typed on the command line.

    The host allowlist protects the API server from being pointed at arbitrary
    addresses by its callers. On the command line the operator names the host
    directly, which is the same act as adding it to ALLOWED_API_HOSTS.
    """
    try:
        hostname = urlsplit(base_url).hostname
    except ValueError as exc:
        raise CheckError(f"--base-url is not a valid URL: {base_url!r}") from exc
    if not hostname:
        raise CheckError(f"--base-url has no hostname: {base_url!r}")
    hosts = get_settings().outbound_api_hosts | {hostname.lower().rstrip(".")}
    os.environ["ALLOWED_API_HOSTS"] = ",".join(sorted(hosts))


def _build_request(options: CheckOptions) -> DeepAnalysisRequest:
    api_key = ""
    if options.api_key_env:
        api_key = os.environ.get(options.api_key_env, "")
        if not api_key:
            raise CheckError(f"Environment variable {options.api_key_env} is not set.")
    provider = options.provider or ("generic" if options.base_url else "suspect")
    if options.base_url:
        trust_host(options.base_url)
    try:
        configs = [
            ModelConfig(
                model_name=model,
                provider=provider,
                api_key=api_key,
                api_base_url=options.base_url,
                protocol=options.protocol,
                temperature=options.temperature,
            )
            for model in options.models
        ]
        return DeepAnalysisRequest(
            name=options.name,
            model_configs=configs,
            suites=options.suites,
            samples=options.samples,
            stream=options.stream,
        )
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise CheckError(f"Invalid options: {problems}") from exc


def _check_endpoints(request: DeepAnalysisRequest) -> None:
    """Fail before any probe is sent if an endpoint cannot be used as configured."""
    for config in request.model_configs:
        try:
            create_adapter(config)
        except ValueError as exc:
            raise CheckError(str(exc)) from exc


def _load_reference(path: Path | None) -> Reference | None:
    if path is None:
        return None
    try:
        return Reference.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CheckError(f"Could not read reference file {path}: {exc.strerror}") from exc
    except ValidationError as exc:
        raise CheckError(
            f"{path} is not a reference file this version can read "
            f"({exc.error_count()} problems)."
        ) from exc


async def _model_results(repo: ResultRepository, report: ModelReport) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    for run_id in report.benchmark_run_ids.values():
        results.extend(await repo.get_by_run_and_model(run_id, report.model_name))
    return results

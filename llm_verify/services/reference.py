"""Reference files — export a trusted model's results and compare suspects against them."""

import re
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.models.result import BenchmarkResult
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.reference import (
    MAX_REFERENCE_PROBES,
    Reference,
    ReferenceComparison,
    ReferenceProbe,
)
from llm_verify.services.model_comparator import ModelComparatorService

_HTTP_STATUS = re.compile(r"^HTTP \d{3}")


class ReferenceFileError(ValueError):
    """The stored results cannot be turned into, or compared with, a reference."""


class ReferenceService:
    """Builds reference files from stored runs and compares suspects against them."""

    def __init__(self, session: AsyncSession) -> None:
        self._result_repo = ResultRepository(session)
        self._comparator = ModelComparatorService(session)

    async def export(
        self,
        run_ids: list[str],
        model_name: str | None = None,
        source: str = "",
    ) -> Reference:
        """Build a reference from one model's results across the given runs.

        Raises:
            LookupError: No results were found.
            ReferenceFileError: The runs hold several models and none was selected.
        """
        results = await self._load(run_ids, model_name, "runs")
        return build_reference(results, source)

    async def compare(
        self,
        reference: Reference,
        suspect_run_ids: list[str],
        suspect_model_name: str | None = None,
    ) -> ReferenceComparison:
        """Compare one suspect model's stored results against a reference.

        Raises:
            LookupError: No suspect results were found.
            ReferenceFileError: The suspect runs hold several models and none was selected.
        """
        suspect = await self._load(suspect_run_ids, suspect_model_name, "suspect runs")
        return compare_with_reference(self._comparator, reference, suspect)

    async def _load(
        self,
        run_ids: list[str],
        model_name: str | None,
        label: str,
    ) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        for run_id in dict.fromkeys(run_ids):
            if model_name:
                results.extend(await self._result_repo.get_by_run_and_model(run_id, model_name))
            else:
                results.extend(await self._result_repo.get_by_run_id(run_id))
        if not results:
            raise LookupError(f"No results found in the {label}.")
        model_names = sorted({r.model_name for r in results})
        if len(model_names) > 1:
            raise ReferenceFileError(
                f"The {label} contain several models ({', '.join(model_names)}); "
                "choose one with the model name."
            )
        return results


def build_reference(results: list[BenchmarkResult], source: str = "") -> Reference:
    """Turn one model's results into a shareable reference.

    Raises:
        ReferenceFileError: There are no results, several models, or too many probes.
    """
    model_names = sorted({r.model_name for r in results})
    if len(model_names) != 1:
        raise ReferenceFileError("A reference holds exactly one model's results.")
    if len(results) > MAX_REFERENCE_PROBES:
        raise ReferenceFileError(
            f"A reference holds at most {MAX_REFERENCE_PROBES} probes; got {len(results)}."
        )
    return Reference(
        model_name=model_names[0],
        provider=results[0].provider,
        source=source,
        created_at=datetime.now(UTC),
        probes=[_to_probe(r) for r in results],
    )


def compare_with_reference(
    comparator: ModelComparatorService,
    reference: Reference,
    suspect: list[BenchmarkResult],
    suspect_model: str = "",
) -> ReferenceComparison:
    """Score a suspect model's results against a reference.

    Args:
        comparator: The service that does the scoring.
        reference: The trusted model's answers.
        suspect: The suspect model's results; may be empty if every probe failed to run.
        suspect_model: Name to report when there are no results to read it from.
    """
    outcome = comparator.score(reference_results(reference), suspect)
    return ReferenceComparison(
        reference_model=reference.model_name,
        reference_source=reference.source,
        suspect_model=suspect[0].model_name if suspect else suspect_model,
        overall_similarity=outcome.overall_similarity,
        dimensions=outcome.dimensions,
        verdict=outcome.verdict,
        details=outcome.details,
    )


def reference_results(reference: Reference) -> list[BenchmarkResult]:
    """Rebuild result objects from a reference so they can be scored.

    The objects are never added to a database session.
    """
    return [
        BenchmarkResult(
            benchmark_run_id="reference",
            model_name=reference.model_name,
            provider=reference.provider,
            api_base_url="",
            prompt_category=probe.prompt_category,
            prompt_text=probe.prompt_text,
            response_text=probe.response_text,
            error_message=probe.error_message,
            latency_ms=probe.latency_ms,
            prompt_tokens=probe.prompt_tokens,
            completion_tokens=probe.completion_tokens,
            total_tokens=probe.total_tokens,
            response_model=probe.response_model,
            sample_index=probe.sample_index,
            first_token_ms=probe.first_token_ms,
        )
        for probe in reference.probes
    ]


def _to_probe(result: BenchmarkResult) -> ReferenceProbe:
    return ReferenceProbe(
        prompt_category=result.prompt_category,
        prompt_text=result.prompt_text,
        response_text=result.response_text or "",
        error_message=_public_error(result.error_message),
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        response_model=result.response_model,
        sample_index=result.sample_index,
        first_token_ms=result.first_token_ms,
    )


def _public_error(message: str | None) -> str | None:
    """Reduce an error to a marker that is safe to put in a shared file.

    Provider error bodies can echo account details or part of an API key, so
    only the HTTP status, or the fact of a timeout, is kept.
    """
    if not message:
        return None
    status = _HTTP_STATUS.match(message)
    if status:
        return status.group(0)
    return "timeout" if "timeout" in message.lower() else "request failed"

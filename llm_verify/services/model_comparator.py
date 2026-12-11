"""Model comparator service — compares benchmark results between two runs."""

import logging
import statistics
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.models.result import BenchmarkResult
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.result import ComparisonRequest, ComparisonScore
from llm_verify.services.fingerprint import FingerprintService, fingerprint_similarity
from llm_verify.services.grading import grade
from llm_verify.services.timing import speed_note

logger = logging.getLogger(__name__)

MIN_COMPARISON_RESULTS = 8
MIN_COMPARISON_SUCCESS_RATE = 0.80
# Dimensions that need paired data are left out below these counts rather
# than scored on too little evidence.
MIN_TOKEN_PAIRS = 5
MIN_GRADED_PAIRS = 3
# Input-token differences within this many tokens of each other count as one
# fixed offset (same tokenizer, extra text) rather than different tokenizers.
TOKEN_OFFSET_TOLERANCE = 2

NO_TOKEN_EVIDENCE_NOTE = (
    "Input token counts could not be compared (one side reported too few), so a match "
    "cannot be confirmed from style, length and speed alone."
)
MATCH_LIMIT_NOTE = (
    "A match means the same tokenizer and similar behaviour. Models of one family "
    "(for example Opus and Sonnet) share a tokenizer, so this does not prove the tier."
)


@dataclass(frozen=True)
class ComparisonOutcome:
    """The result of scoring one set of results against another."""

    overall_similarity: float
    dimensions: dict[str, float]
    verdict: str
    details: str


class ModelComparatorService:
    """Compares benchmark results between a baseline and suspect run."""

    def __init__(self, session: AsyncSession) -> None:
        self._result_repo = ResultRepository(session)

    async def compare(self, request: ComparisonRequest) -> ComparisonScore:
        """Compare two benchmark runs and produce a similarity score.

        Args:
            request: Contains baseline and suspect run IDs.

        Returns:
            ComparisonScore with overall similarity and per-dimension breakdown.
        """
        baseline, baseline_issue = await self._load_scoped_results(
            request.baseline_run_id,
            request.baseline_model_name,
            "baseline",
        )
        if baseline_issue:
            return self._inconclusive(request, baseline_issue)

        suspect, suspect_issue = await self._load_scoped_results(
            request.suspect_run_id,
            request.suspect_model_name,
            "suspect",
        )
        if suspect_issue:
            return self._inconclusive(request, suspect_issue)

        outcome = self.score(baseline, suspect)
        return ComparisonScore(
            baseline_run_id=request.baseline_run_id,
            suspect_run_id=request.suspect_run_id,
            overall_similarity=outcome.overall_similarity,
            dimensions=outcome.dimensions,
            verdict=outcome.verdict,
            details=outcome.details,
        )

    def score(
        self,
        baseline: list[BenchmarkResult],
        suspect: list[BenchmarkResult],
    ) -> ComparisonOutcome:
        """Score one model's suspect results against one model's trusted results.

        Does not touch the database, so the trusted side can come from a stored
        run or from a reference file.

        Args:
            baseline: Results from the trusted model.
            suspect: Results from the model under test.

        Returns:
            The similarity, per-dimension scores, verdict and explanation.
        """
        evidence_issue = _comparison_evidence_issue(baseline, suspect)
        if evidence_issue:
            side, reason = evidence_issue
            if side == "suspect":
                return ComparisonOutcome(0.0, {"evidence_quality": 0.0}, "MISMATCH", reason)
            return ComparisonOutcome(0.5, {}, "INCONCLUSIVE", reason)

        dimensions = self._compute_dimensions(baseline, suspect)
        notes: list[str] = []
        token_profile = _input_token_profile(baseline, suspect)
        if token_profile is not None:
            dimensions["input_tokens"], token_note = token_profile
            notes.append(token_note)
        timing_note = speed_note(baseline, suspect)
        if timing_note is not None:
            notes.append(timing_note)
        overall = self._compute_overall(dimensions)
        verdict = self._determine_verdict(overall)
        if verdict == "MATCH":
            if "input_tokens" not in dimensions:
                # Style, length and speed alone cannot confirm a model: two
                # capable models answer the same prompts in much the same way.
                verdict = "INCONCLUSIVE"
                notes.append(NO_TOKEN_EVIDENCE_NOTE)
            elif dimensions["input_tokens"] < 1.0:
                # Everything else lines up, but the suspect's requests are not
                # tokenized like the baseline's. That is not a clean match.
                verdict = "INCONCLUSIVE"
            else:
                notes.append(MATCH_LIMIT_NOTE)

        return ComparisonOutcome(
            overall_similarity=round(overall, 4),
            dimensions=dimensions,
            verdict=verdict,
            details=self._build_details(dimensions, verdict, notes),
        )

    async def _load_scoped_results(
        self,
        run_id: str,
        model_name: str | None,
        label: str,
    ) -> tuple[list[BenchmarkResult], str | None]:
        """Load one model's results and reject ambiguous multi-model runs."""
        if model_name:
            results = await self._result_repo.get_by_run_and_model(run_id, model_name)
            if not results:
                return [], f"The {label} run has no results for model {model_name!r}."
            return results, None

        results = await self._result_repo.get_by_run_id(run_id)
        model_names = sorted({result.model_name for result in results})
        if len(model_names) > 1:
            selector = f"{label}_model_name"
            return (
                [],
                f"The {label} run contains multiple models ({', '.join(model_names)}); "
                f"provide {selector}.",
            )
        return results, None

    def _compute_dimensions(
        self,
        baseline: list[BenchmarkResult],
        suspect: list[BenchmarkResult],
    ) -> dict[str, float]:
        """Compute similarity across multiple dimensions.

        Args:
            baseline: Results from the trusted baseline run.
            suspect: Results from the suspect run.

        Returns:
            Dictionary mapping dimension names to similarity scores (0.0-1.0).
            ``graded_answers`` is present only when both runs answered enough
            probes that have one correct answer.
        """
        fingerprinter = FingerprintService()
        dimensions = {
            "style": fingerprint_similarity(
                fingerprinter.generate_fingerprint(baseline),
                fingerprinter.generate_fingerprint(suspect),
            ),
            "latency": self._compare_latency(baseline, suspect),
            "response_length": self._compare_response_length(baseline, suspect),
            "token_usage": self._compare_token_usage(baseline, suspect),
            "error_rate": self._compare_error_rates(baseline, suspect),
        }
        graded = _graded_agreement(baseline, suspect)
        if graded is not None:
            dimensions["graded_answers"] = graded
        return dimensions

    def _compare_latency(
        self,
        baseline: list[BenchmarkResult],
        suspect: list[BenchmarkResult],
    ) -> float:
        """Compare latency distributions between two result sets.

        Args:
            baseline: Baseline results.
            suspect: Suspect results.

        Returns:
            Similarity score (0.0-1.0).
        """
        b_latencies = [r.latency_ms for r in baseline if r.latency_ms is not None]
        s_latencies = [r.latency_ms for r in suspect if r.latency_ms is not None]

        if not b_latencies or not s_latencies:
            return 0.5  # Inconclusive

        b_mean = statistics.mean(b_latencies)
        s_mean = statistics.mean(s_latencies)
        max_mean = max(b_mean, s_mean, 1.0)

        return 1.0 - abs(b_mean - s_mean) / max_mean

    def _compare_response_length(
        self,
        baseline: list[BenchmarkResult],
        suspect: list[BenchmarkResult],
    ) -> float:
        """Compare average response lengths.

        Args:
            baseline: Baseline results.
            suspect: Suspect results.

        Returns:
            Similarity score (0.0-1.0).
        """
        b_lengths = [len(r.response_text) for r in baseline if r.response_text]
        s_lengths = [len(r.response_text) for r in suspect if r.response_text]

        if not b_lengths or not s_lengths:
            return 0.5

        b_mean = statistics.mean(b_lengths)
        s_mean = statistics.mean(s_lengths)
        max_mean = max(b_mean, s_mean, 1.0)

        return 1.0 - abs(b_mean - s_mean) / max_mean

    def _compare_token_usage(
        self,
        baseline: list[BenchmarkResult],
        suspect: list[BenchmarkResult],
    ) -> float:
        """Compare token usage patterns.

        Args:
            baseline: Baseline results.
            suspect: Suspect results.

        Returns:
            Similarity score (0.0-1.0).
        """
        b_tokens = [r.total_tokens for r in baseline if r.total_tokens is not None]
        s_tokens = [r.total_tokens for r in suspect if r.total_tokens is not None]

        if not b_tokens or not s_tokens:
            return 0.5

        b_mean = statistics.mean(b_tokens)
        s_mean = statistics.mean(s_tokens)
        max_mean = max(b_mean, s_mean, 1.0)

        return 1.0 - abs(b_mean - s_mean) / max_mean

    def _compare_error_rates(
        self,
        baseline: list[BenchmarkResult],
        suspect: list[BenchmarkResult],
    ) -> float:
        """Compare error rates between two result sets.

        Args:
            baseline: Baseline results.
            suspect: Suspect results.

        Returns:
            Similarity score (0.0-1.0). 1.0 means same error rate.
        """
        b_error_rate = _error_rate(baseline)
        s_error_rate = _error_rate(suspect)

        return 1.0 - abs(b_error_rate - s_error_rate)

    def _compute_overall(self, dimensions: dict[str, float]) -> float:
        """Compute weighted overall similarity from dimension scores.

        Args:
            dimensions: Per-dimension similarity scores.

        Returns:
            Overall similarity (0.0-1.0).
        """
        # Content signals (how it writes, whether it is right, how its text is
        # tokenized) outweigh operational ones, which depend on network and load.
        # Only the dimensions present are weighed, so the total renormalizes.
        weights = {
            "style": 0.20,
            "graded_answers": 0.20,
            "input_tokens": 0.20,
            "response_length": 0.15,
            "token_usage": 0.10,
            "error_rate": 0.10,
            "latency": 0.05,
        }
        total_weight = sum(weights.get(key, 0.0) for key in dimensions)
        if total_weight == 0:
            return 0.5

        weighted_sum = sum(score * weights.get(key, 0.0) for key, score in dimensions.items())
        return weighted_sum / total_weight

    def _determine_verdict(self, overall: float) -> str:
        """Determine the verdict based on overall similarity.

        Args:
            overall: The overall similarity score.

        Returns:
            MATCH, MISMATCH, or INCONCLUSIVE.
        """
        if overall >= 0.90:
            return "MATCH"
        if overall <= 0.50:
            return "MISMATCH"
        return "INCONCLUSIVE"

    def _build_details(
        self,
        dimensions: dict[str, float],
        verdict: str,
        notes: list[str] | None = None,
    ) -> str:
        """Build a human-readable explanation of the comparison.

        Args:
            dimensions: Per-dimension similarity scores.
            verdict: The verdict string.
            notes: Plain-language findings to list after the scores.

        Returns:
            A formatted explanation string.
        """
        lines = [f"Verdict: {verdict}", "Dimension scores:"]
        for key, score in sorted(dimensions.items()):
            lines.append(f"  {key}: {score:.2%}")
        if notes:
            lines.append("Findings:")
            lines.extend(f"  {note}" for note in notes)
        return "\n".join(lines)

    def _inconclusive(
        self,
        request: ComparisonRequest,
        reason: str,
    ) -> ComparisonScore:
        """Return an inconclusive comparison result.

        Args:
            reason: Why the comparison is inconclusive.

        Returns:
            A ComparisonScore with INCONCLUSIVE verdict.
        """
        return ComparisonScore(
            baseline_run_id=request.baseline_run_id,
            suspect_run_id=request.suspect_run_id,
            overall_similarity=0.5,
            dimensions={},
            verdict="INCONCLUSIVE",
            details=reason,
        )


def _input_token_profile(
    baseline: list[BenchmarkResult],
    suspect: list[BenchmarkResult],
) -> tuple[float, str] | None:
    """Compare the input tokens each endpoint reported for the same prompts.

    The same model tokenizes the same prompt to the same count every time, so
    the per-prompt differences tell three cases apart:

    - all zero: same tokenizer, nothing added;
    - one fixed offset: same tokenizer, but every request carries extra text
      (typically a hidden system prompt);
    - varying offsets: the text is tokenized differently, which means a
      different model, or usage figures the suspect computes itself.

    Returns:
        (similarity score, finding), or None when too few prompts have input
        token counts on both sides.
    """
    baseline_tokens = {
        r.prompt_text: r.prompt_tokens
        for r in baseline
        if r.prompt_tokens is not None and not r.error_message
    }
    diffs = [
        r.prompt_tokens - baseline_tokens[r.prompt_text]
        for r in suspect
        if r.prompt_tokens is not None
        and not r.error_message
        and r.prompt_text in baseline_tokens
    ]
    if len(diffs) < MIN_TOKEN_PAIRS:
        return None

    if max(diffs) - min(diffs) > TOKEN_OFFSET_TOLERANCE:
        return (
            0.0,
            "Input token counts differ from the baseline by varying amounts "
            f"({min(diffs):+d} to {max(diffs):+d}) for identical prompts: the suspect "
            "tokenizes text differently from the baseline model, or reports its own usage.",
        )
    offset = round(statistics.median(diffs))
    if offset == 0:
        return 1.0, "Input token counts match the baseline for identical prompts."
    return (
        0.5,
        f"Every prompt costs about {offset:+d} input tokens versus the baseline: same "
        "tokenizer, but each request carries a fixed amount of extra text, such as a "
        "hidden system prompt.",
    )


def _grades(results: list[BenchmarkResult]) -> dict[str, bool]:
    """Map each graded probe that got an answer to whether it was correct."""
    grades: dict[str, bool] = {}
    for r in results:
        if r.error_message or not r.response_text:
            continue
        correct = grade(r.prompt_text, r.response_text)
        if correct is not None:
            grades[r.prompt_text] = correct
    return grades


def _graded_agreement(
    baseline: list[BenchmarkResult],
    suspect: list[BenchmarkResult],
) -> float | None:
    """Share of graded probes where both runs were right, or both wrong.

    Returns:
        Agreement 0.0-1.0, or None when too few probes were graded on both sides.
    """
    baseline_grades = _grades(baseline)
    suspect_grades = _grades(suspect)
    shared = baseline_grades.keys() & suspect_grades.keys()
    if len(shared) < MIN_GRADED_PAIRS:
        return None
    agreeing = sum(1 for prompt in shared if baseline_grades[prompt] == suspect_grades[prompt])
    return agreeing / len(shared)


def _error_rate(results: list[BenchmarkResult]) -> float:
    """Calculate the error rate for a list of results.

    Args:
        results: The benchmark results to analyze.

    Returns:
        Error rate as a float (0.0-1.0).
    """
    if not results:
        return 0.0
    errors = sum(1 for r in results if r.error_message)
    return errors / len(results)


def _comparison_evidence_issue(
    baseline: list[BenchmarkResult],
    suspect: list[BenchmarkResult],
) -> tuple[str, str] | None:
    """Return why a comparison is unsafe, or None when evidence is sufficient."""
    if not baseline or not suspect:
        return "baseline", "One or both runs have no results."

    for label, results in (("baseline", baseline), ("suspect", suspect)):
        successful = sum(
            1 for result in results if result.response_text and not result.error_message
        )
        success_rate = successful / len(results)
        if successful < MIN_COMPARISON_RESULTS:
            return (
                label,
                f"The {label} run has only {successful} successful probes; "
                f"at least {MIN_COMPARISON_RESULTS} are required. "
                "A suspect cannot pass by refusing probes.",
            )
        if success_rate < MIN_COMPARISON_SUCCESS_RATE:
            return (
                label,
                f"The {label} run success rate is {success_rate:.1%}; "
                f"at least {MIN_COMPARISON_SUCCESS_RATE:.0%} is required. "
                "A suspect cannot pass by failing difficult probes.",
            )

    baseline_prompts = {result.prompt_text for result in baseline}
    suspect_prompts = {result.prompt_text for result in suspect}
    if baseline_prompts != suspect_prompts:
        return "baseline", "Runs do not contain the same prompt set."
    return None

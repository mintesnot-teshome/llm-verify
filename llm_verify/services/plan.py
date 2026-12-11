"""What an analysis would send, worked out without sending anything."""

from llm_verify.prompts import PROMPT_SUITES
from llm_verify.schemas.analysis import AnalysisPlan, DeepAnalysisRequest, SuitePlan

# A common rule of thumb for English text; good enough for an order of magnitude.
_CHARS_PER_TOKEN = 4


def plan_analysis(request: DeepAnalysisRequest, max_retries: int = 0) -> AnalysisPlan:
    """Count the requests and roughly the input tokens an analysis would use.

    Args:
        request: The analysis that would be run.
        max_retries: Times a failing request may be sent again.

    Returns:
        The plan. Nothing is sent to any endpoint.
    """
    suites = [
        SuitePlan(suite=name, prompts=len(PROMPT_SUITES.get(name, [])))
        for name in request.suites
    ]
    prompt_characters = sum(
        len(prompt["text"]) for name in request.suites for prompt in PROMPT_SUITES.get(name, [])
    )
    models = len(request.model_configs)
    requests_per_model = sum(suite.prompts for suite in suites) * request.samples
    total_requests = requests_per_model * models
    return AnalysisPlan(
        models=[config.model_name for config in request.model_configs],
        suites=suites,
        samples=request.samples,
        requests_per_model=requests_per_model,
        total_requests=total_requests,
        max_retries=max_retries,
        max_total_requests=total_requests * (1 + max_retries),
        estimated_input_tokens=(
            prompt_characters // _CHARS_PER_TOKEN * request.samples * models
        ),
    )

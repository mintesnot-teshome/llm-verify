"""API route handlers."""

from llm_verify.handlers.analysis import router as analysis_router
from llm_verify.handlers.benchmarks import router as benchmarks_router
from llm_verify.handlers.references import router as references_router
from llm_verify.handlers.results import router as results_router

__all__ = ["analysis_router", "benchmarks_router", "references_router", "results_router"]

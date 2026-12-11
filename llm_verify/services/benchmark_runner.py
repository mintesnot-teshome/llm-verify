"""Benchmark runner service — orchestrates running prompt suites against model adapters."""

import asyncio
import contextlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.adapters.base import CompletionResponse, ModelAdapter
from llm_verify.adapters.factory import create_adapter
from llm_verify.models.benchmark import BenchmarkRun
from llm_verify.prompts import PROMPT_SUITES
from llm_verify.repositories.benchmark_repo import BenchmarkRepository
from llm_verify.repositories.result_repo import ResultRepository
from llm_verify.schemas.benchmark import BenchmarkRunCreate, BenchmarkRunResponse
from llm_verify.schemas.result import ModelConfig

logger = logging.getLogger(__name__)

# One finished probe: model, prompt, which repeat it was, and the reply.
_Probe = tuple[ModelConfig, dict[str, str], int, CompletionResponse]


class BenchmarkRunnerService:
    """Orchestrates benchmark runs: loads prompts, calls adapters, stores results."""

    def __init__(
        self,
        session: AsyncSession,
        max_concurrent: int = 5,
        on_probe: Callable[[], None] | None = None,
    ) -> None:
        self._session = session
        self._bench_repo = BenchmarkRepository(session)
        self._result_repo = ResultRepository(session)
        self._max_concurrent = max_concurrent
        # Called after every answered or failed probe, to report progress.
        self._on_probe = on_probe

    async def run_benchmark(self, request: BenchmarkRunCreate) -> BenchmarkRunResponse:
        """Execute a full benchmark run.

        Args:
            request: The benchmark configuration including models and prompt suite.

        Returns:
            BenchmarkRunResponse with status and result count.
        """
        run = await self._bench_repo.create(
            name=request.name,
            description=request.description,
            prompt_suite=request.prompt_suite.value,
        )
        await self._bench_repo.update_status(run.id, "running")
        # Commit before the slow network phase. SQLite allows one writer at a
        # time, and an open write transaction would block every other request
        # that writes for as long as the probes take.
        await self._session.commit()

        prompts = PROMPT_SUITES.get(request.prompt_suite.value, [])
        if not prompts:
            await self._bench_repo.update_status(run.id, "failed")
            return self._build_response(run, result_count=0)

        try:
            result_count = await self._execute_all(
                run.id,
                request.model_configs,
                prompts,
                samples=request.samples,
                stream=request.stream,
            )
            await self._bench_repo.update_status(run.id, "completed", datetime.now(UTC))
        except asyncio.CancelledError:
            # The run was stopped on request. Record that before passing the
            # cancellation on, so the run is not left marked as running.
            with contextlib.suppress(Exception):
                await self._bench_repo.update_status(run.id, "failed")
                await self._session.commit()
            raise
        except Exception:
            logger.exception("Benchmark run %s failed", run.id)
            await self._bench_repo.update_status(run.id, "failed")
            result_count = 0

        updated_run = await self._bench_repo.get_by_id(run.id)
        return self._build_response(updated_run or run, result_count)

    async def _execute_all(
        self,
        run_id: str,
        model_configs: list[ModelConfig],
        prompts: list[dict[str, str]],
        samples: int = 1,
        stream: bool = False,
    ) -> int:
        """Execute all prompts against all models with concurrency limiting.

        Args:
            run_id: The parent benchmark run ID.
            model_configs: List of model configurations.
            prompts: List of prompt dictionaries.
            samples: How many times each prompt is sent to each model.
            stream: Ask for streamed replies so time to first token is measured.

        Returns:
            Total number of results stored.
        """
        semaphore = asyncio.Semaphore(self._max_concurrent)
        tasks: list[asyncio.Task[_Probe]] = []
        adapters: list[ModelAdapter] = []

        for config in model_configs:
            adapter = create_adapter(config)
            adapters.append(adapter)
            for prompt in prompts:
                for sample_index in range(samples):
                    task = asyncio.create_task(
                        self._execute_single(
                            semaphore, adapter, config, prompt, sample_index, stream
                        )
                    )
                    tasks.append(task)

        try:
            completed = await asyncio.gather(*tasks)
        finally:
            await asyncio.gather(
                *(adapter.close() for adapter in adapters),
                return_exceptions=True,
            )

        # AsyncSession is not safe for concurrent writes. Network work runs
        # concurrently above; persistence is intentionally serialized here.
        stored_count = 0
        for config, prompt, sample_index, response in completed:
            await self._store_result(run_id, config, prompt, response, sample_index)
            stored_count += 1
        return stored_count

    async def _execute_single(
        self,
        semaphore: asyncio.Semaphore,
        adapter: ModelAdapter,
        config: ModelConfig,
        prompt: dict[str, str],
        sample_index: int = 0,
        stream: bool = False,
    ) -> _Probe:
        """Execute a single prompt against a single model.

        Args:
            semaphore: Concurrency limiter.
            adapter: The model adapter to use.
            config: Model configuration.
            prompt: Prompt dictionary with 'category' and 'text'.
            sample_index: Which repeat of the prompt this is (0-based).
            stream: Ask for a streamed reply.
        """
        async with semaphore:
            response = await self._safe_complete(adapter, prompt["text"], stream)
            if self._on_probe is not None:
                self._on_probe()
            return config, prompt, sample_index, response

    async def _safe_complete(
        self,
        adapter: ModelAdapter,
        prompt_text: str,
        stream: bool = False,
    ) -> CompletionResponse:
        """Call adapter.complete with error handling.

        Args:
            adapter: The model adapter.
            prompt_text: The prompt to send.
            stream: Ask for a streamed reply.

        Returns:
            A CompletionResponse (may contain an error).
        """
        try:
            return await adapter.complete(prompt_text, stream=stream)
        except Exception as exc:
            logger.warning("Adapter error for %s: %s", adapter.model_name, exc)
            return CompletionResponse(text="", error=str(exc))

    async def _store_result(
        self,
        run_id: str,
        config: ModelConfig,
        prompt: dict[str, str],
        response: CompletionResponse,
        sample_index: int = 0,
    ) -> None:
        """Persist a single result to the database.

        Args:
            run_id: The parent benchmark run ID.
            config: Model configuration.
            prompt: The prompt that was sent.
            response: The response received.
            sample_index: Which repeat of the prompt this is (0-based).
        """
        await self._result_repo.create(
            benchmark_run_id=run_id,
            model_name=config.model_name,
            provider=config.provider,
            api_base_url=config.api_base_url,
            prompt_category=prompt["category"],
            prompt_text=prompt["text"],
            response_text=response.text,
            error_message=response.error,
            latency_ms=response.latency_ms,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
            # Truncated to the column width; a hostile endpoint controls these.
            response_model=response.response_model[:200] if response.response_model else None,
            response_id=response.response_id[:200] if response.response_id else None,
            sample_index=sample_index,
            first_token_ms=response.first_token_ms,
        )

    def _build_response(self, run: BenchmarkRun, result_count: int) -> BenchmarkRunResponse:
        """Build a BenchmarkRunResponse from a BenchmarkRun ORM object.

        Args:
            run: The BenchmarkRun ORM instance.
            result_count: Number of results collected.

        Returns:
            A Pydantic response schema.
        """
        return BenchmarkRunResponse.model_validate(
            {
                "id": run.id,
                "name": run.name,
                "description": run.description,
                "status": run.status,
                "prompt_suite": run.prompt_suite,
                "created_at": run.created_at,
                "completed_at": run.completed_at,
                "result_count": result_count,
            }
        )

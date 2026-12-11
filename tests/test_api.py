"""End-to-end tests: real HTTP requests to the API, real adapters, a fake upstream."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_verify.adapters.base import ModelAdapter
from llm_verify.cli import _check, build_parser
from llm_verify.config import Settings, get_settings
from llm_verify.database import get_session
from llm_verify.main import app
from llm_verify.prompts import PROMPT_SUITES
from llm_verify.repositories.analysis_job_repo import CANCELLED
from llm_verify.services.analysis_jobs import AnalysisJobService, get_job_service

API_KEY = "test-access-key"
AUTH = {"Authorization": f"Bearer {API_KEY}"}
BASE_URL = "https://reseller.example/v1"
MODEL = "claude-opus-4-20250514"
UPSTREAM_KEY = "upstream-key"
ALL_PROMPTS = sum(len(prompts) for prompts in PROMPT_SUITES.values())
IDENTITY_PROMPTS = len(PROMPT_SUITES["identity"])
VERDICTS = {"FRAUD_DETECTED", "SUSPICIOUS", "INCONCLUSIVE", "NO_FRAUD_SIGNALS"}


class Upstream:
    """A fake OpenAI-format API that records what it is sent."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        # When set, only this many requests are answered; the rest wait.
        self.answer_only: int | None = None
        self.release = asyncio.Event()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.answer_only is not None and len(self.requests) > self.answer_only:
            await self.release.wait()
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        prompt_tokens = max(1, len(prompt) // 4)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": body["model"],
                "choices": [
                    {"message": {"role": "assistant", "content": "I am Claude, made by Anthropic."}}
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 12,
                    "total_tokens": prompt_tokens + 12,
                },
            },
        )


def _body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "name": "API test",
        "model_configs": [
            {
                "model_name": MODEL,
                "provider": "generic",
                "api_key": UPSTREAM_KEY,
                "api_base_url": BASE_URL,
            }
        ],
        "suites": ["identity"],
    }
    body.update(overrides)
    return body


async def _until(condition: Callable[[], bool]) -> None:
    """Let background work run until the condition holds."""
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the expected state was not reached")


@pytest.fixture
def upstream(monkeypatch) -> Upstream:
    """Send every adapter's requests to a fake upstream instead of the network."""
    fake = Upstream()

    async def client_for(adapter: ModelAdapter) -> httpx.AsyncClient:
        if adapter._client is None or adapter._client.is_closed:
            adapter._client = httpx.AsyncClient(
                transport=httpx.MockTransport(fake.handle),
                headers=adapter._build_headers(),
            )
        return adapter._client

    monkeypatch.setattr(ModelAdapter, "_get_client", client_for)
    return fake


@pytest.fixture
def session_factory(db_session) -> async_sessionmaker[AsyncSession]:
    """Sessions on the same in-memory database the test's own session uses."""
    return async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture
def jobs(session_factory) -> AnalysisJobService:
    return AnalysisJobService(session_factory)


@pytest_asyncio.fixture
async def client(session_factory, jobs, monkeypatch) -> AsyncGenerator[httpx.AsyncClient, None]:
    """An HTTP client for the app, with its database and settings pointed at the test's."""
    monkeypatch.setenv("ALLOWED_API_HOSTS", "reseller.example")

    async def sessions() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_session] = sessions
    app.dependency_overrides[get_job_service] = lambda: jobs
    app.dependency_overrides[get_settings] = lambda: Settings(
        api_access_key=API_KEY,
        api_requests_per_minute=0,
    )
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            yield http
    finally:
        app.dependency_overrides.clear()


async def test_api_needs_the_access_key(client) -> None:
    response = await client.post("/api/v1/analysis/deep/plan", json=_body())

    assert response.status_code == 401


async def test_plan_endpoint_counts_requests_without_sending_any(client, upstream) -> None:
    response = await client.post("/api/v1/analysis/deep/plan", json=_body(), headers=AUTH)

    assert response.status_code == 200
    plan = response.json()
    assert plan["models"] == [MODEL]
    assert plan["total_requests"] == IDENTITY_PROMPTS
    assert upstream.requests == []


async def test_misspelled_suite_is_a_validation_error(client, upstream) -> None:
    response = await client.post(
        "/api/v1/analysis/deep",
        json=_body(suites=["identiy"]),
        headers=AUTH,
    )

    assert response.status_code == 422
    assert "Unknown suite" in response.text
    assert upstream.requests == []


async def test_deep_analysis_end_to_end(client, upstream) -> None:
    body = _body(suites=["identity", "capability", "fingerprint"])

    response = await client.post("/api/v1/analysis/deep", json=body, headers=AUTH)

    assert response.status_code == 200
    report = response.json()
    model_report = report["model_reports"][0]

    # What reached the upstream API.
    assert len(upstream.requests) == ALL_PROMPTS
    for request in upstream.requests:
        assert str(request.url) == f"{BASE_URL}/chat/completions"
        assert request.headers["authorization"] == f"Bearer {UPSTREAM_KEY}"
        assert json.loads(request.content)["model"] == MODEL

    # What the report made of the answers.
    assert report["verdict"] in VERDICTS
    assert model_report["total_probes"] == ALL_PROMPTS
    assert model_report["successful_probes"] == ALL_PROMPTS
    assert model_report["errors"] == 0
    assert model_report["evidence_quality"] == "SUFFICIENT"
    assert model_report["response_models"] == [MODEL]
    assert model_report["vendor_claims"] == ["anthropic"]
    assert model_report["output_tokens_used"] == ALL_PROMPTS * 12
    assert model_report["input_tokens_used"] > 0
    assert UPSTREAM_KEY not in response.text

    # The report was saved and its raw answers can be fetched.
    saved = await client.get(f"/api/v1/analysis/deep/jobs/{report['report_id']}", headers=AUTH)
    assert saved.status_code == 200
    assert saved.json()["status"] == "completed"
    assert saved.json()["report"]["verdict"] == report["verdict"]

    run_id = model_report["benchmark_run_ids"]["identity"]
    results = await client.get(f"/api/v1/results/{run_id}", headers=AUTH)
    assert results.status_code == 200
    assert len(results.json()) == IDENTITY_PROMPTS


async def test_background_job_can_be_fetched_listed_and_deleted(client, upstream, jobs) -> None:
    started = await client.post("/api/v1/analysis/deep/jobs", json=_body(), headers=AUTH)

    assert started.status_code == 202
    assert started.json()["status"] == "running"
    job_url = f"/api/v1/analysis/deep/jobs/{started.json()['id']}"

    await jobs.wait()
    finished = await client.get(job_url, headers=AUTH)
    listed = await client.get("/api/v1/analysis/deep/jobs", headers=AUTH)

    assert finished.json()["status"] == "completed"
    assert finished.json()["progress"] is None
    assert finished.json()["report"]["model_reports"][0]["total_probes"] == IDENTITY_PROMPTS
    assert [job["status"] for job in listed.json()] == ["completed"]
    assert listed.json()[0]["report"] is None

    deleted = await client.delete(job_url, headers=AUTH)

    assert deleted.status_code == 204
    assert (await client.get(job_url, headers=AUTH)).status_code == 404
    assert (await client.delete(job_url, headers=AUTH)).status_code == 404
    assert (await client.get("/api/v1/analysis/deep/jobs", headers=AUTH)).json() == []


async def test_running_job_shows_progress_and_can_be_cancelled(client, upstream, jobs) -> None:
    upstream.answer_only = 3
    started = await client.post("/api/v1/analysis/deep/jobs", json=_body(), headers=AUTH)
    job_id = started.json()["id"]
    job_url = f"/api/v1/analysis/deep/jobs/{job_id}"

    def three_answered() -> bool:
        progress = jobs.progress(job_id)
        return progress is not None and progress.completed_requests == 3

    try:
        await _until(three_answered)
        running = await client.get(job_url, headers=AUTH)

        assert running.json()["status"] == "running"
        assert running.json()["progress"] == {
            "completed_requests": 3,
            "total_requests": IDENTITY_PROMPTS,
        }
        assert (await client.delete(job_url, headers=AUTH)).status_code == 409

        cancelled = await client.post(f"{job_url}/cancel", headers=AUTH)
    finally:
        upstream.release.set()
        await jobs.wait()

    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["error"] == CANCELLED
    assert cancelled.json()["completed_at"] is not None
    assert cancelled.json()["progress"] is None
    assert cancelled.json()["report"] is None

    # Nothing is left marked as running, and a second cancel is refused.
    runs = await client.get("/api/v1/benchmarks/", headers=AUTH)
    assert [run["status"] for run in runs.json()] == ["failed"]
    assert (await client.post(f"{job_url}/cancel", headers=AUTH)).status_code == 409
    assert (await client.delete(job_url, headers=AUTH)).status_code == 204


async def test_cancelling_an_unknown_job_is_not_found(client) -> None:
    response = await client.post("/api/v1/analysis/deep/jobs/no-such-id/cancel", headers=AUTH)

    assert response.status_code == 404


async def test_check_command_end_to_end(
    upstream, session_factory, monkeypatch, capsys, tmp_path
) -> None:
    async def no_init() -> None:
        return None

    monkeypatch.setenv("ALLOWED_API_HOSTS", "")
    monkeypatch.setenv("RESELLER_KEY", UPSTREAM_KEY)
    monkeypatch.setattr("llm_verify.database.async_session_factory", session_factory)
    monkeypatch.setattr("llm_verify.database.init_db", no_init)
    reference = tmp_path / "reference.json"
    output = tmp_path / "report.json"
    command = ["check", "--base-url", BASE_URL, "--model", MODEL, "--api-key-env", "RESELLER_KEY"]

    first_exit = await _check(
        build_parser().parse_args(
            [*command, "--save-reference", str(reference), "--output", str(output), "--json"]
        )
    )
    first = json.loads(capsys.readouterr().out)

    assert first_exit == first["exit_code"]
    assert first_exit in {0, 1, 2}
    assert len(upstream.requests) == ALL_PROMPTS
    assert upstream.requests[0].headers["authorization"] == f"Bearer {UPSTREAM_KEY}"
    assert first["report"]["model_reports"][0]["successful_probes"] == ALL_PROMPTS
    assert json.loads(output.read_text(encoding="utf-8")) == first
    assert json.loads(reference.read_text(encoding="utf-8"))["model_name"] == MODEL

    second_exit = await _check(
        build_parser().parse_args([*command, "--reference", str(reference), "--json"])
    )
    second = json.loads(capsys.readouterr().out)

    assert second_exit == second["exit_code"]
    assert len(upstream.requests) == ALL_PROMPTS * 2
    assert len(second["reference_comparisons"]) == 1
    assert second["reference_comparisons"][0]["suspect_model"] == MODEL
    assert second["reference_comparisons"][0]["verdict"] in {"MATCH", "MISMATCH", "INCONCLUSIVE"}

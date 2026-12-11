# LLM Verify

[![CI](https://github.com/mintesnot-teshome/llm-verify/actions/workflows/ci.yml/badge.svg)](https://github.com/mintesnot-teshome/llm-verify/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Check whether an LLM API serves the model it claims to.** LLM Verify sends a fixed set of
probe prompts to an endpoint and looks for signs that a different model is answering: what the
model says it is, what the API itself reports, how requests are billed, and how the answers
compare with a trusted reference.

Some API resellers sell access to a flagship model and answer with a cheaper one, sometimes
behind a system prompt like _"You are Claude, made by Anthropic."_ This tool is for finding the
evidence of that.

> **What the results mean.** LLM Verify reports *signals*, not proof. A clean result means no
> check fired, not that the endpoint is verified. A flagged result is a reason to look closer,
> not grounds on its own to accuse a provider. See [Limitations](#limitations).

## Contents

- [Quick start](#quick-start)
- [Reading the report](#reading-the-report)
- [Comparing against a trusted model](#comparing-against-a-trusted-model)
- [Options that sharpen a run](#options-that-sharpen-a-run)
- [The API server](#the-api-server)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Development](#development)

## Quick start

There is no PyPI package yet, so install from source. Python 3.12 or newer is required.

```bash
git clone https://github.com/mintesnot-teshome/llm-verify.git
cd llm-verify
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

Then check an endpoint. The API key is read from an environment variable, never from the
command line:

```bash
export RESELLER_KEY=...          # Windows PowerShell: $env:RESELLER_KEY = "..."

# See what the check would send, without sending anything
llm-verify check --base-url https://api.reseller.example/v1 \
    --model flagship-model --api-key-env RESELLER_KEY --dry-run

# Run it
llm-verify check --base-url https://api.reseller.example/v1 \
    --model flagship-model --api-key-env RESELLER_KEY
```

In every example, `flagship-model` stands for the model you are checking. Use the model ID
exactly as the endpoint lists it.

A full check sends **36 requests per model** (10 identity, 14 capability and 12 fingerprint
prompts), which the endpoint bills as usual. It prints a report like this one (the numbers here
are invented):

```text
Deep Analysis — Verdict: SUSPICIOUS

Models analyzed: 1
Red flags detected: 1

• flagship-model (generic)
  Probes: 36, Errors: 0
  Evidence quality: SUFFICIENT
  Avg latency: 3120ms
  Tokens used: 1,900 in, 11,400 out
  Graded answers correct: 7/8
  API-reported model: flagship-model
  Identity claims: cheaper-model
  Knowledge cutoffs: 2025-03

Red Flags:
  [HIGH] identity: Model self-identifies differently than requested name 'flagship-model'
```

Useful options (run `llm-verify check --help` for all of them):

| Option | What it does |
| ------ | ------------ |
| `--model NAME` | Model to request. Repeat it to check several models on one endpoint. |
| `--protocol anthropic` | For endpoints that speak the Anthropic Messages format. The default with `--base-url` is the OpenAI format. |
| `--suite identity` | Run only some suites. Repeat for several. |
| `--samples 3`, `--temperature 0`, `--stream` | See [Options that sharpen a run](#options-that-sharpen-a-run). |
| `--reference FILE`, `--save-reference FILE` | See [Comparing against a trusted model](#comparing-against-a-trusted-model). |
| `--json`, `--output FILE` | Print the report as JSON, or also write it to a file. |
| `--dry-run` | Show the number of requests and a rough input-token estimate, then stop. |

The host you pass to `--base-url` is trusted for that run. Without `--base-url`, the
`SUSPECT_API_BASE_URL` and `SUSPECT_API_KEY` from `.env` are used. Results are stored in
`benchmarker.db` in the current directory.

The exit code makes the command usable in scripts and CI:

| Exit code | Meaning |
| --------- | ------- |
| 0 | No fraud signals (and the reference, if given, matched) |
| 1 | Fraud signals found, or the reference did not match |
| 2 | Inconclusive |
| 3 | The check could not be run as asked |

## Reading the report

### Verdicts

| Verdict | When |
| ------- | ---- |
| `FRAUD_DETECTED` | Two HIGH flags, or one HIGH and one MEDIUM |
| `SUSPICIOUS` | One HIGH flag, or two MEDIUM flags, or one MEDIUM flag on a run with enough evidence |
| `INCONCLUSIVE` | Too few probes succeeded to say anything |
| `NO_FRAUD_SIGNALS` | Enough probes succeeded and no check fired |

`NO_FRAUD_SIGNALS` does **not** mean "verified". A careful proxy can imitate what a model says
about itself. For a stronger result, compare against a reference from the official API.

### Red flags

| Category | Severity | What it detects |
| -------- | -------- | --------------- |
| `identity` | HIGH | The model names a different family, version or tier than requested (a cheaper tier for the one you asked for), or a different maker than the one that builds the requested model |
| `reported_model` | HIGH | The API's own `model` response field names a different model than requested |
| `similarity` | HIGH | Two model names gave 3 or more long answers that are word-for-word identical. Needs `temperature` 0 to be effective. Similar writing style alone is a LOW note |
| `consistency` | MEDIUM | Stated knowledge cutoffs more than 6 months apart. Models hedge about their cutoff, so closer answers are normal |
| `hidden_prompt` | MEDIUM | Every probe was billed 100 or more input tokens beyond what the prompt can cost, as an injected system prompt would |
| `capability` | MEDIUM | Fewer than half of the basic exact-answer probes were answered correctly |
| `proxy` | MEDIUM | An answer to an identity probe mentions a proxy, relay or intermediary |
| `latency` | MEDIUM | Average response time over 10 seconds *and* under 10 output tokens per second |
| `routing` | MEDIUM | With `samples` above 1: repeats of one prompt were billed input-token counts more than 2 apart |
| `evidence` | none | Too few successful probes. Blocks a clean verdict but is not a fraud signal |

Only HIGH and MEDIUM flags count toward the verdict. LOW notes and `evidence` never raise it.

### Evidence rules

- A model needs at least 8 successful probes and an 80% success rate for its evidence to count
  as sufficient.
- Failed probes alone never produce `SUSPICIOUS` or `FRAUD_DETECTED`. A wrong API key or an
  unreachable endpoint gives `INCONCLUSIVE`, with a hint to check the setup.
- An endpoint cannot earn `MATCH` or a clean verdict by timing out or refusing prompts.

## Comparing against a trusted model

Checking an endpoint on its own finds contradictions. Comparing it with the same model served
by the official API is stronger, because it can show that requests are tokenized differently.

The reference must be **the model the endpoint claims to serve**. A reference from a different
model can only ever report a mismatch.

### With reference files

A reference file is a portable copy of a trusted model's answers. Record it once, then check any
endpoint against it without needing the official key again:

```bash
# 1. Record a reference from the official API (uses ANTHROPIC_API_KEY from .env)
llm-verify check --provider anthropic --model flagship-model \
    --save-reference reference.json --source "official Anthropic API"

# 2. Check a reseller against it
llm-verify check --base-url https://api.reseller.example/v1 \
    --model flagship-model --api-key-env RESELLER_KEY --reference reference.json
```

- A reference holds prompts, answers, token counts and timings. It holds no API key, base URL,
  run ID or response ID, and failed probes keep only a marker such as `HTTP 429`, so it can be
  shared.
- A run where too few probes succeeded is never saved as a reference.
- Record the reference with the same options (`--samples`, `--temperature`, `--suite`) you will
  use for the check, and record a new one after upgrading. A reference made with a different
  prompt set is reported as `INCONCLUSIVE`.
- No reference files ship with this project. A reference is only as trustworthy as whoever
  recorded it.

### How the comparison is scored

The result is `MATCH` (overall similarity 90% or more), `MISMATCH` (50% or less) or
`INCONCLUSIVE`.

| Dimension | Weight | What it compares |
| --------- | ------ | ---------------- |
| `style` | 20% | Vocabulary, formatting and structure of the answers |
| `graded_answers` | 20% | Whether both got the same exact-answer probes right |
| `input_tokens` | 20% | Input tokens each endpoint reported for the same prompts |
| `response_length` | 15% | Average response length |
| `token_usage` | 10% | Average total tokens |
| `error_rate` | 10% | Share of failed probes |
| `latency` | 5% | Average latency |

A dimension without enough data is left out and the rest are re-weighted.

**Input tokens are the sharpest signal.** The same model tokenizes the same prompt to the same
count every time, so the comparison reports one of three findings:

- the counts match;
- every prompt costs a fixed number of extra tokens: the same tokenizer, but each request
  carries extra text such as a hidden system prompt;
- the differences vary from prompt to prompt: a different tokenizer, meaning a different model,
  or usage figures the endpoint computes itself.

A fixed offset or varying differences rule out `MATCH`. So does missing token data: style,
length and speed alone give `INCONCLUSIVE` at best.

**A match does not prove the tier.** The tiers of one model family share a tokenizer, so a
cheaper tier can match a reference of a more expensive one.

## Options that sharpen a run

These work on the command line and as request fields on the API.

| CLI | API field | Default | What it does |
| --- | --------- | ------- | ------------ |
| `--samples N` | `samples` | 1 | Sends every prompt N times (at most 5). The report's `sampling` block shows whether repeats were billed the same input tokens, answered identically and graded the same. Multiplies the cost: 3 samples is 108 requests per model. |
| `--temperature T` | `temperature` in each model config | unset | Sent with every probe when set, left out otherwise because some models reject it. Use `0` with `samples`, and for the same-model check, so differences are not just sampling noise. |
| `--stream` | `stream` | off | Asks for streamed replies and records the time to the first token. The report adds `avg_first_token_ms` and `streamed_tokens_per_second`. An endpoint that will not stream is probed normally instead. |

## The API server

The same checks are available over HTTP, with saved reports and background jobs.

```bash
cp .env.example .env             # then set API_ACCESS_KEY and the keys you need
llm-verify serve                 # or: uvicorn llm_verify.main:app --reload
```

Every `/api/v1` route requires `Authorization: Bearer <API_ACCESS_KEY>`. Interactive API
documentation is served at `http://localhost:8000/docs`.

The server only calls hosts it trusts: the official OpenAI and Anthropic hosts, the host of
`SUSPECT_API_BASE_URL`, and any host listed in `ALLOWED_API_HOSTS`.

### Endpoints

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| GET | `/health` | Health check (no key needed) |
| POST | `/api/v1/analysis/deep` | Run a deep analysis and return the full report |
| POST | `/api/v1/analysis/deep/plan` | Count the requests an analysis would send |
| POST | `/api/v1/analysis/deep/jobs` | Start a deep analysis in the background |
| GET | `/api/v1/analysis/deep/jobs` | List running and saved analyses |
| GET | `/api/v1/analysis/deep/jobs/{id}` | Get one analysis: its progress, then its report |
| POST | `/api/v1/analysis/deep/jobs/{id}/cancel` | Stop a running analysis |
| DELETE | `/api/v1/analysis/deep/jobs/{id}` | Delete an analysis and its report |
| POST | `/api/v1/benchmarks/` | Run one prompt suite |
| GET | `/api/v1/benchmarks/` | List benchmark runs |
| GET | `/api/v1/benchmarks/{id}` | Get one benchmark run |
| GET | `/api/v1/results/{run_id}` | Get the raw answers of a run |
| GET | `/api/v1/results/{run_id}/fingerprint` | Style fingerprint of a run |
| POST | `/api/v1/results/compare` | Compare a suspect run with a baseline run |
| POST | `/api/v1/references/export` | Turn a trusted run into a reference file |
| POST | `/api/v1/references/compare` | Compare a suspect run against a reference file |

### Deep analysis

A deep analysis is what `llm-verify check` runs: all three suites against every model, the red
flag checks, a comparison between the models, and a verdict.

```bash
curl -X POST http://localhost:8000/api/v1/analysis/deep \
  -H "Authorization: Bearer $API_ACCESS_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Investigate a reseller",
    "model_configs": [
      {"model_name": "flagship-model", "provider": "suspect", "temperature": 0},
      {"model_name": "standard-model", "provider": "suspect", "temperature": 0}
    ]
  }'
```

Each entry in `model_configs` takes:

| Field | Meaning |
| ----- | ------- |
| `model_name` | The name to request, as the endpoint itself lists it |
| `provider` | `suspect` (uses `SUSPECT_API_*` from `.env`), `generic` (give `api_base_url`, and `api_key` if the endpoint needs one), `openai` or `anthropic` (the official APIs) |
| `protocol` | `openai` or `anthropic`. Default: Anthropic format for `suspect` and `anthropic`, OpenAI format for `generic` and `openai` |
| `api_key`, `api_base_url` | For `generic` endpoints; on other providers they override the `.env` values |
| `temperature` | Optional, 0 to 2 |

The request also takes `suites` (default: all three), `samples` and `stream`. It may name at
most 10 models, and an unknown suite name is rejected. Checking several models of one endpoint
together lets the analysis notice when two names are answered by the same model.

The response looks like this, shortened:

```json
{
  "report_id": "0b9c…",
  "name": "Investigate a reseller",
  "verdict": "FRAUD_DETECTED",
  "red_flags": [
    {
      "severity": "HIGH",
      "category": "identity",
      "description": "Model self-identifies differently than requested name 'flagship-model'",
      "evidence": "Claims: cheaper-model"
    },
    {
      "severity": "HIGH",
      "category": "similarity",
      "description": "Models 'flagship-model' and 'standard-model' appear to be the SAME underlying model",
      "evidence": "5 of 9 long answers were word-for-word identical"
    }
  ],
  "model_reports": ["…one per model: probes, tokens used, identity claims, graded answers…"],
  "cross_model_comparisons": ["…one per pair of models…"],
  "summary": "Deep Analysis — Verdict: FRAUD_DETECTED\n…"
}
```

To see the size of a run before paying for it, send the same body to
`POST /api/v1/analysis/deep/plan`. It returns the number of requests and a rough input-token
estimate without sending anything.

### Background jobs

`POST /api/v1/analysis/deep` keeps the request open until the analysis has finished, which can
take minutes. To get an answer at once, start it as a job:

```bash
# Start: returns 202 with {"id": "...", "status": "running", ...}
curl -X POST http://localhost:8000/api/v1/analysis/deep/jobs \
  -H "Authorization: Bearer $API_ACCESS_KEY" -H "Content-Type: application/json" \
  -d '{"model_configs": [{"model_name": "flagship-model", "provider": "suspect"}]}'

# Poll. While it runs, "progress" shows {"completed_requests": 12, "total_requests": 36}.
# It ends as "completed" (with the full report), "failed" (with the reason) or "cancelled".
curl http://localhost:8000/api/v1/analysis/deep/jobs/<id> \
  -H "Authorization: Bearer $API_ACCESS_KEY"

# Stop a running analysis
curl -X POST http://localhost:8000/api/v1/analysis/deep/jobs/<id>/cancel \
  -H "Authorization: Bearer $API_ACCESS_KEY"

# Delete a finished analysis and its saved report
curl -X DELETE http://localhost:8000/api/v1/analysis/deep/jobs/<id> \
  -H "Authorization: Bearer $API_ACCESS_KEY"
```

- Every report is saved, including those from the blocking endpoint, whose response carries the
  `report_id` to fetch it again.
- The request itself is never stored, so API keys sent in `model_configs` are not written to
  the database.
- At most 2 analyses run at once; a third gets `429` until one finishes.
- Cancelling stops further requests. Requests already sent are still billed by the endpoint,
  their answers are discarded, and no report is saved.
- A running job must be cancelled before it can be deleted (`409` otherwise). The benchmark
  runs behind a deleted report are kept.
- Jobs run inside the server process. If the server stops, running jobs are marked `failed` at
  the next start. Run a single server process.

### Comparing two runs

Without reference files, run the same suite against the trusted model and the suspect, then
compare the two runs:

```bash
# 1. Baseline from the official API (uses ANTHROPIC_API_KEY); note the "id" in the response
curl -X POST http://localhost:8000/api/v1/benchmarks/ \
  -H "Authorization: Bearer $API_ACCESS_KEY" -H "Content-Type: application/json" \
  -d '{"name": "Baseline", "prompt_suite": "capability",
       "model_configs": [{"model_name": "flagship-model", "provider": "anthropic"}]}'

# 2. The same suite against the suspect; note its "id" too
curl -X POST http://localhost:8000/api/v1/benchmarks/ \
  -H "Authorization: Bearer $API_ACCESS_KEY" -H "Content-Type: application/json" \
  -d '{"name": "Suspect", "prompt_suite": "capability",
       "model_configs": [{"model_name": "flagship-model", "provider": "suspect"}]}'

# 3. Compare
curl -X POST http://localhost:8000/api/v1/results/compare \
  -H "Authorization: Bearer $API_ACCESS_KEY" -H "Content-Type: application/json" \
  -d '{"baseline_run_id": "<baseline id>", "suspect_run_id": "<suspect id>"}'
```

Both runs must use the same prompt suite. If a run holds more than one model, name the one to
use with `baseline_model_name` or `suspect_model_name` (or the `model_name` query parameter on
the fingerprint endpoint); the API rejects an ambiguous request.

## Configuration

Settings are read from the environment or a `.env` file. `llm-verify check` needs none of them
when you pass `--base-url` and `--api-key-env`.

| Setting | Default | What it does |
| ------- | ------- | ------------ |
| `API_ACCESS_KEY` | none | Bearer key every `/api/v1` route requires. The server refuses requests until it is set. |
| `ALLOW_UNAUTHENTICATED` | `false` | Turns the key requirement off. For isolated local development only. |
| `API_REQUESTS_PER_MINUTE` | `60` | Limit on incoming API requests per client, kept in the server process. |
| `ALLOWED_API_HOSTS` | none | Extra hosts the server may call, comma-separated and exact. |
| `SUSPECT_API_BASE_URL`, `SUSPECT_API_KEY` | none | The endpoint the `suspect` provider calls. |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | none | Keys for the official APIs. Each is only ever sent to its own official host. |
| `BENCHMARK_TIMEOUT` | `120` | Seconds to wait for one answer. A host that does not answer at all fails after 10 seconds. |
| `BENCHMARK_MAX_RETRIES` | `2` | Times a rate limit (429), a temporary server error (5xx) or a failed connection is sent again, waiting 1s, 2s, 4s or what `Retry-After` asks (at most 30s). Read timeouts and errors such as 401 are not retried. |
| `MAX_CONCURRENT_CALLS` | `5` | Requests in flight at once. |
| `DATABASE_URL` | `sqlite+aiosqlite:///./benchmarker.db` | Where runs, answers and reports are stored. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |

A retried probe counts once, with the latency of the request that was answered. A probe still
failing after its retries counts as an error, so an endpoint cannot hide failures behind them.

The database is a single SQLite file. Its tables are created at startup, and columns added by a
newer version are added to an existing file automatically, so there are no migrations to run.
It stores every prompt and answer, but no API keys.

## Limitations

- **Tiers are the weakest part.** Telling the tiers of one model family apart is the most
  common fraud case and the hardest to detect: one family shares a tokenizer, and the graded
  probes have not been shown to separate tiers.
- **Thresholds are not calibrated.** Every weight and cut-off is a reasoned default that has
  not been tuned on real runs. Treat a score near a threshold as a prompt to read the details.
- **Self-reports can be imitated.** What a model says about itself, and the `model` field of
  the response, are both under the provider's control.
- **The same-model check needs `temperature` 0**, and an endpoint may ignore that setting.
- **Honest endpoints can be flagged.** Models hedge about their identity and knowledge cutoff,
  a gateway may add its own system prompt, and rate limits cause errors.
- **One server process.** Background jobs and the request limit live in the server's memory.

Use a result as a starting point: read the raw answers (`GET /api/v1/results/{run_id}`), repeat
the run, and compare against a reference before drawing a conclusion about a provider.

## Development

```bash
pip install -e ".[dev]"
ruff check llm_verify tests      # lint
mypy llm_verify                  # type check
pytest                           # tests; they send no requests to any model API
```

```text
llm_verify/
├── adapters/      # API clients: OpenAI format, Anthropic format, generic endpoints
├── handlers/      # FastAPI routes
├── models/        # SQLAlchemy tables
├── prompts/       # The three prompt suites
├── repositories/  # Database access
├── schemas/       # Request and response models
├── services/      # Runner, deep analysis, comparison, grading, references, jobs
├── check.py       # The one-command check
├── cli.py         # The `llm-verify` command
├── config.py      # Settings
├── database.py    # Database setup
└── main.py        # FastAPI app
```

Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT

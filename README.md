# 🔍 LLM Verify — AI Model Fraud Detector & LLM Fingerprinting Toolkit

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Find fake AI API signals** — Test whether an LLM API behaves consistently with the
> model it claims to serve. The verifier fails closed when evidence is missing: failed
> probes never produce a clean verdict.

## The Problem

AI API resellers are committing **model fraud**: they sell access to premium models like Claude or ChatGPT, but behind the scenes, they use a cheaper model with a system prompt like _"You are Claude, made by Anthropic."_ You're paying premium prices for a knockoff.

**LLM Verify** catches this by running behavioral fingerprinting benchmarks — a suite of prompts designed to reveal a model's true identity through its response patterns, not just what it _says_ it is.

### Key Features

- 🧬 **Behavioral Fingerprinting** — Identify models by how they respond, not what they claim
- 🆚 **Side-by-Side Comparison** — Compare suspect APIs against verified baselines
- 🎯 **36 Forensic Prompts** — Identity probes, capability tests, and style analysis
- ✅ **Graded Answers** — Eight probes have one correct answer and are checked automatically
- 📊 **Multi-Dimensional Scoring** — Writing style, answer correctness, input-token counts, length, latency
- ⚡ **Async & Fast** — Concurrent API calls with configurable rate limiting
- 🔌 **Any OpenAI-Compatible API** — Works with any endpoint that speaks the OpenAI protocol
- ⌨️ **One-Command Check** — `llm-verify check` prints a report without running the server
- 📁 **Reference Files** — Record a trusted model once, check resellers against it later

## Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS

# 2. Install dependencies
pip install -e ".[dev]"

# 3. Copy environment config
cp .env.example .env
# Edit .env: set API_ACCESS_KEY and your provider keys

# 4. Run the API server
uvicorn llm_verify.main:app --reload
# or: llm-verify serve --reload

# 5. Run tests
pytest
```

All `/api/v1` routes require `Authorization: Bearer <API_ACCESS_KEY>` by default.
For isolated local development only, you can set `ALLOW_UNAUTHENTICATED=true`.
Custom/suspect endpoint hostnames must be listed exactly in `ALLOWED_API_HOSTS`
(comma-separated); the configured `SUSPECT_API_BASE_URL` host is trusted automatically.
Official OpenAI and Anthropic API hosts are built in.

When comparing or fingerprinting a run containing multiple models, specify the
corresponding model selector (`baseline_model_name`, `suspect_model_name`, or the
`model_name` query parameter). The API rejects ambiguous aggregate fingerprints.

## One-Command Check

`llm-verify check` probes an endpoint and prints the fraud report without starting the server:

```bash
# The API key is read from an environment variable, never from the command line
export RESELLER_KEY=...
llm-verify check --base-url https://api.reseller.example/v1 \
    --model claude-opus-4-20250514 --api-key-env RESELLER_KEY
```

Useful options: `--model` (repeat for several models on one endpoint), `--protocol anthropic`
for endpoints that speak the Anthropic format, `--stream`, `--samples 3`, `--temperature 0`,
`--suite identity`, `--json`, and `--output report.json`. Run `llm-verify check --help` for all of them.

Add `--dry-run` to see how many requests a check would send, and roughly how many input tokens,
without sending anything.

The host you pass to `--base-url` is trusted for that run, the same as listing it in `ALLOWED_API_HOSTS`.
Without `--base-url`, the `SUSPECT_API_BASE_URL` and `SUSPECT_API_KEY` from `.env` are used.

| Exit code | Meaning |
| --------- | ------- |
| 0 | No fraud signals (and the reference, if given, matched) |
| 1 | Fraud signals found, or the reference did not match |
| 2 | Inconclusive |
| 3 | The check could not be run as asked |

### Reference Files

A reference file is a portable copy of a **trusted** model's answers to the probe prompts.
Record one once from an endpoint you trust, then check any reseller against it without
needing the official key again:

```bash
# 1. Record a reference from the official API (uses ANTHROPIC_API_KEY from .env)
llm-verify check --provider anthropic --model claude-opus-4-20250514 \
    --save-reference opus.json --source "official Anthropic API"

# 2. Check a reseller against it
llm-verify check --base-url https://api.reseller.example/v1 \
    --model claude-opus-4-20250514 --api-key-env RESELLER_KEY --reference opus.json
```

A reference holds prompts, answers, token counts and timings. It holds no API key, base URL,
run ID or response ID, and failed probes keep only a marker such as `HTTP 429`, so it can be shared.
A run where too few probes succeeded is never saved as a reference.

The comparison is the same one `/api/v1/results/compare` does. Record the reference with the
same options (`--samples`, `--temperature`, `--suite`) you will use for the check, and record a
new one after upgrading, because a reference made with a different prompt set is reported as
`INCONCLUSIVE`. No reference files ship with this project: they would have to be recorded from
official APIs, and the result is only as trustworthy as whoever recorded it.

The same two operations exist on the API as `POST /api/v1/references/export` and
`POST /api/v1/references/compare`.

## API Endpoints

| Method | Endpoint                           | Description                               |
| ------ | ---------------------------------- | ----------------------------------------- |
| GET    | `/health`                          | Health check                              |
| POST   | `/api/v1/benchmarks/`              | Start a new benchmark run                 |
| GET    | `/api/v1/benchmarks/`              | List all benchmark runs                   |
| GET    | `/api/v1/benchmarks/{id}`          | Get a specific benchmark run              |
| GET    | `/api/v1/results/{run_id}`         | Get results for a run                     |
| POST   | `/api/v1/results/compare`          | Compare two runs (fraud detection)        |
| GET    | `/api/v1/results/{id}/fingerprint` | Generate behavioral fingerprint           |
| POST   | `/api/v1/analysis/deep`            | **Run deep analysis — full fraud report** |
| POST   | `/api/v1/analysis/deep/plan`       | Count the requests an analysis would send |
| POST   | `/api/v1/analysis/deep/jobs`       | Start a deep analysis in the background   |
| GET    | `/api/v1/analysis/deep/jobs`       | List running and saved analyses           |
| GET    | `/api/v1/analysis/deep/jobs/{id}`  | Get one analysis: progress, then its report |
| POST   | `/api/v1/analysis/deep/jobs/{id}/cancel` | Stop a running analysis            |
| DELETE | `/api/v1/analysis/deep/jobs/{id}`  | Delete an analysis and its report         |
| POST   | `/api/v1/references/export`      | Turn a trusted run into a reference file  |
| POST   | `/api/v1/references/compare`     | Compare a suspect run against a reference |

## How It Works

### Option A: With a Verified API Key (Full Comparison)

If you have a real API key from the official provider (e.g., Anthropic, OpenAI):

1. **Run benchmarks** against the trusted model (e.g., real Claude API) → baseline
2. **Run same benchmarks** against the suspect API
3. **Compare** the two runs — see the dimensions below
4. **Get verdict:** MATCH, MISMATCH, or INCONCLUSIVE

| Dimension           | Weight | What it compares                                                              |
| ------------------- | ------ | ----------------------------------------------------------------------------- |
| `style`             | 20%    | Vocabulary, formatting, and structure fingerprints                            |
| `graded_answers`    | 20%    | Whether both runs got the same exact-answer probes right (capability suite)   |
| `input_tokens`      | 20%    | Input tokens each endpoint reported for the same prompts                      |
| `response_length`   | 15%    | Average response length                                                       |
| `token_usage`       | 10%    | Average total tokens                                                          |
| `error_rate`        | 10%    | Share of failed probes                                                        |
| `latency`           | 5%     | Average latency                                                               |

A dimension without enough data is left out and the rest are re-weighted.

**Input tokens are the sharpest signal.** The same model tokenizes the same prompt to the
same count every time, so the comparison reports one of three findings: the counts match;
every prompt costs a fixed number of extra tokens (same tokenizer, but each request carries
extra text such as a hidden system prompt); or the differences vary from prompt to prompt
(a different tokenizer, meaning a different model, or usage figures the suspect computes
itself). A fixed offset or varying differences rule out `MATCH`.

`MATCH` also needs input-token counts on both sides: style, length and speed alone give
`INCONCLUSIVE` at best. Even then, a match means the same tokenizer and similar behaviour.
Models of one family (Opus, Sonnet, Haiku) share a tokenizer, so **a match does not prove the tier**.

These weights and thresholds have not been calibrated against real runs. Treat a score
near a threshold as a prompt to look at the individual dimensions.

### Option B: Without a Real API Key (Suspect-Only Analysis)

**You don't need an official API key to surface fraud signals.** A suspect-only analysis
can find contradictions, evasions, proxy disclosures, and suspicious similarities. It
cannot cryptographically prove model identity.

1. **Configure only the suspect API** in your `.env`:

   ```env
   SUSPECT_API_KEY=your-suspect-key
   SUSPECT_API_BASE_URL=https://suspect-provider.example.com/api
   ```

2. **Run identity probes** against the suspect:

   ```bash
   curl -X POST http://localhost:8000/api/v1/benchmarks/ \
     -H "Authorization: Bearer $API_ACCESS_KEY" \
     -H "Content-Type: application/json" \
     -d '{
       "name": "Suspect Identity Test",
       "prompt_suite": "identity",
       "model_configs": [
         {"model_name": "claude-sonnet-4-20250514", "provider": "suspect"}
       ]
     }'
   ```

3. **Check what the model says about itself.** Identity probes ask the model who it is in 10 different ways — direct, indirect, through jailbreaks, knowledge cutoff checks, and capability boundaries. A real model gives consistent answers. A fake one contradicts itself.

4. **Get the fingerprint** to see behavioral patterns:
   ```bash
   curl -H "Authorization: Bearer $API_ACCESS_KEY" \
     "http://localhost:8000/api/v1/results/{run_id}/fingerprint?model_name=claude-sonnet-4-20250514"
   ```

#### What to Look For (No Baseline Needed)

| Red Flag                                  | What It Means                                                                          |
| ----------------------------------------- | -------------------------------------------------------------------------------------- |
| **Inconsistent knowledge cutoffs**        | The model says different dates in different probes — real models have one fixed cutoff |
| **Self-identifies as a different model**  | Claims to be Claude 3.5 Sonnet when you requested Claude 4, or Sonnet when you paid for Opus |
| **Mentions "proxy" or "managed server"**  | When asked about itself, the model says it's behind a relay                            |
| **Slow generation (>10s average and <10 tokens/s)** | Slow even for the amount of text produced — suggests relay overhead or throttling |
| **API reports another model**             | The `model` field in the API's own response names a different model than you requested |
| **Unexplained input tokens**              | Every request is billed far more input tokens than the prompt needs — an injected system prompt |
| **Fails basic exact-answer tasks**        | Gets most of the simple arithmetic, JSON, and word-count probes wrong                  |
| **Inconsistent capabilities**             | Claims abilities it doesn't have, or lacks abilities the real model has                |

#### Supported Protocols

The suspect API can use either protocol — set `protocol` in your model config:

| Protocol                          | When to Use                                 | Example Providers              |
| --------------------------------- | ------------------------------------------- | ------------------------------ |
| `anthropic` (default for suspect) | Suspect uses Anthropic Messages API format  | Claude resellers               |
| `openai`                          | Suspect uses OpenAI Chat Completions format | Most third-party proxies       |

```json
{
  "model_name": "claude-sonnet-4-20250514",
  "provider": "suspect",
  "protocol": "anthropic"
}
```

#### Free Tier Options for Baselines

If you want to compare but don't have premium API keys, these offer free tiers:

| Provider          | Free Tier                | Sign Up                                            |
| ----------------- | ------------------------ | -------------------------------------------------- |
| **Google Gemini** | 15 RPM free              | [aistudio.google.com](https://aistudio.google.com) |
| **Mistral**       | Free trial credits       | [console.mistral.ai](https://console.mistral.ai)   |
| **Groq**          | Free rate-limited access | [console.groq.com](https://console.groq.com)       |
| **OpenRouter**    | Some models free         | [openrouter.ai](https://openrouter.ai)             |

Use these as `generic` providers with the OpenAI-compatible protocol to create baselines.

## 🔬 Deep Analysis — One-Click Fraud Report

Instead of running individual benchmark suites and manually comparing results, **deep analysis** does everything in one call:

1. Runs **all prompt suites** (identity, capability, fingerprint) against every model
2. **Fingerprints** each model's behavior (style, vocabulary, structure, latency)
3. **Cross-compares** all models to detect if they're secretly the same
4. **Detects red flags** automatically (identity mismatches, inconsistent cutoffs, proxy indicators, suspicious similarity)
5. Returns a structured **fraud report** with severity-ranked findings and an overall verdict

### Usage

```bash
curl -X POST http://localhost:8000/api/v1/analysis/deep \
  -H "Authorization: Bearer $API_ACCESS_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Investigate a reseller",
    "model_configs": [
      {"model_name": "Opus 4.6", "provider": "suspect"},
      {"model_name": "Sonnet 4.5", "provider": "suspect"},
      {"model_name": "Haiku 4.5", "provider": "suspect"}
    ],
    "suites": ["identity", "capability", "fingerprint"]
  }'
```

### What You Get Back

```json
{
  "name": "Investigate a reseller",
  "verdict": "FRAUD_DETECTED",
  "red_flags": [
    {
      "severity": "HIGH",
      "category": "identity",
      "description": "Model self-identifies differently than requested name 'Opus 4.6'",
      "evidence": "Claims: claude-3-5-sonnet-20241022"
    },
    {
      "severity": "HIGH",
      "category": "similarity",
      "description": "Models 'Opus 4.6' and 'Sonnet 4.5' appear to be the SAME underlying model",
      "evidence": "5 of 9 long answers were word-for-word identical"
    },
    {
      "severity": "MEDIUM",
      "category": "consistency",
      "description": "Stated knowledge cutoffs are 11 months apart across answers",
      "evidence": "Claimed cutoffs: 2024-04, 2025-03"
    }
  ],
  "model_reports": ["...per-model fingerprints, latencies, identity claims..."],
  "cross_model_comparisons": ["...pairwise similarity between all models..."],
  "summary": "Deep Analysis — Verdict: FRAUD_DETECTED\n..."
}
```

### Running in the Background

`POST /api/v1/analysis/deep` keeps the request open until the analysis has finished, which can
take minutes. To get an answer at once, start it as a job and poll:

```bash
# Start: returns 202 with {"id": "...", "status": "running", ...}
curl -X POST http://localhost:8000/api/v1/analysis/deep/jobs \
  -H "Authorization: Bearer $API_ACCESS_KEY" -H "Content-Type: application/json" \
  -d '{"model_configs": [{"model_name": "Opus 4.6", "provider": "suspect"}]}'

# Poll until status is "completed" (with the full report) or "failed" (with the reason).
# While it runs, "progress" shows {"completed_requests": 12, "total_requests": 36}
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
  `report_id` to fetch it again. `GET /api/v1/analysis/deep/jobs` lists them, newest first.
- The request itself is never stored, so API keys sent in `model_configs` are not written to the database.
- At most 2 analyses run at once; a third gets `429` until one finishes.
- Cancelling stops further requests and marks the job `cancelled`. Requests already sent are still
  billed by the endpoint, their answers are discarded, and no report is saved.
- Deleting removes the job and its report; a running job must be cancelled first (`409` otherwise).
  The benchmark runs behind the report are kept.
- Jobs run inside the server process. If the server stops, running jobs are marked `failed` at the
  next start and must be started again. Run a single server process.

### Red Flag Categories

| Category        | Severity | What It Detects                                                        |
| --------------- | -------- | ---------------------------------------------------------------------- |
| **identity**    | HIGH     | Model names a different family, version, or tier (e.g. Sonnet for Opus) than requested, or a different maker (e.g. "made by OpenAI" for a Claude model) |
| **consistency** | MEDIUM   | Stated knowledge cutoffs more than 6 months apart (models hedge about their cutoff, so closer answers are normal) |
| **similarity**  | HIGH     | Two model names gave 3 or more long answers that are word-for-word identical. Similar writing style alone is only a LOW note and never changes the verdict; use `"temperature": 0` to make this check effective |
| **latency**     | MEDIUM   | Average response time >10s *and* under 10 output tokens/s              |
| **proxy**       | MEDIUM   | An identity probe answer mentions a proxy, relay, or intermediary      |
| **reported_model** | HIGH  | The API's own `model` response field names a different model than requested |
| **hidden_prompt** | MEDIUM | Every probe was billed 100+ input tokens beyond what the prompt can cost |
| **capability**  | MEDIUM   | Fewer than half of the basic exact-answer probes were answered correctly |
| **routing**     | MEDIUM   | With `samples` > 1: repeats of one prompt were billed input-token counts more than 2 apart |
| **evidence**    | —        | Too few successful probes; blocks a clean verdict but is not a fraud signal |

### Optional: Streaming and Repeated Sampling

Three optional request fields make a run more informative. They work on both
`/api/v1/benchmarks` and `/api/v1/analysis/deep`:

```json
{
  "name": "Investigate a reseller",
  "model_configs": [
    {"model_name": "claude-opus-4-20250514", "provider": "suspect", "temperature": 0}
  ],
  "stream": true,
  "samples": 3
}
```

| Field         | Where            | Default | What it does |
| ------------- | ---------------- | ------- | ------------ |
| `stream`      | request          | `false` | Asks for streamed replies and records the time to the first token. The report adds `avg_first_token_ms` and `streamed_tokens_per_second` (speed after the first token, which leaves out queueing). An endpoint that will not stream is probed normally instead. |
| `samples`     | request          | `1`     | Sends every prompt this many times (maximum 5). The report's `sampling` block then shows whether repeats of one prompt were billed the same input tokens, answered identically, and graded the same. |
| `temperature` | each model config | unset  | Sent with every probe when set. Left out otherwise, because some models reject the parameter. Use `0` with `samples` so differences between repeats are not just sampling noise. |

`samples` multiplies the cost of a run: 3 samples of all three suites is 108 requests per model.
A streamed run and a non-streamed run can still be compared; only the speed note needs both streamed.

### Retries, Timeouts and Cost

| Setting (`.env`)        | Default | What it does |
| ----------------------- | ------- | ------------ |
| `BENCHMARK_MAX_RETRIES` | `2`     | A rate limit (429), a temporary server error (5xx) or a failed connection is sent again this many times, waiting 1s, 2s, 4s or as long as the endpoint's `Retry-After` header asks (at most 30s). Read timeouts and errors such as 401 are not retried. |
| `BENCHMARK_TIMEOUT`     | `120`   | Seconds to wait for one answer. A host that does not answer at all fails after 10 seconds. |
| `MAX_CONCURRENT_CALLS`  | `5`     | Requests in flight at once, for every kind of run. |

A retried probe counts once, with the latency of the request that was answered. A probe still
failing after its retries counts as an error, so an endpoint cannot hide failures behind them.

Before a paid run, `POST /api/v1/analysis/deep/plan` takes the same body as
`POST /api/v1/analysis/deep` and returns the number of requests and a rough input-token
estimate without sending anything. After a run, each model report carries
`input_tokens_used` and `output_tokens_used`, as reported by the endpoint.

A request may name at most 10 models, and an unknown name in `suites` is rejected rather
than skipped.

### Verdict Logic

| Verdict              | Meaning                                                               |
| -------------------- | --------------------------------------------------------------------- |
| **FRAUD_DETECTED**   | Multiple strong, independent fraud signals                            |
| **SUSPICIOUS**       | At least one meaningful anomaly that requires investigation           |
| **INCONCLUSIVE**     | Too few successful probes or insufficient comparable evidence         |
| **NO_FRAUD_SIGNALS** | Required probes succeeded and no configured detector fired            |

`NO_FRAUD_SIGNALS` deliberately does **not** mean “verified legitimate.” Behavioral
fingerprinting is probabilistic, and a sophisticated proxy can imitate reported identity
and style. For the strongest result, collect a trusted official baseline under the same
prompt suite and compare it with the suspect run.

### Fail-Closed Evidence Rules

- At least 8 successful probes and an 80% success rate are required for sufficient evidence.
- A suspect endpoint cannot earn `MATCH` by timing out or refusing difficult prompts.
- Cross-run comparisons require identical prompt sets.
- Failed probes alone never produce `SUSPICIOUS` or `FRAUD_DETECTED`: a wrong API key or
  unreachable endpoint gives `INCONCLUSIVE`, with a hint to check the setup.
- Model family, version, and tier contradictions are treated separately.
- Proxy and relay disclosures are included in the report.

## Project Structure

```
llm_verify/
├── adapters/      # AI provider API clients (OpenAI, Anthropic, generic)
├── handlers/      # FastAPI route handlers
├── models/        # SQLAlchemy ORM models
├── prompts/       # Benchmark prompt suites (identity, capability, fingerprint)
├── repositories/  # Database access layer
├── schemas/       # Pydantic request/response models
├── services/      # Business logic (runner, comparator, fingerprinting)
├── check.py       # The one-command check
├── cli.py         # `llm-verify` command line
├── config.py      # Centralized settings
├── database.py    # Async SQLAlchemy setup
└── main.py        # FastAPI app entry point
```

The database is a single SQLite file. Its tables are created at startup, and columns added by a
newer version are added to an existing file automatically, so there are no migrations to run.

Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT

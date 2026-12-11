# Changelog

All notable changes to LLM Verify are listed here. Versions follow
[Semantic Versioning](https://semver.org/); while the version is below 1.0, a minor
release may change behaviour.

## 0.2.0 — 2026-12-11

Everything since the first working version (0.1.0, which was never tagged).

### Changed — read before upgrading

- **The package is now `llm_verify`** (was `src`). Start the server with
  `uvicorn llm_verify.main:app` or `llm-verify serve`. The `benchmarker` command still works.
- **Verdicts changed.** A report no longer says `LEGITIMATE`; the best result is
  `NO_FRAUD_SIGNALS`, and a run with too few successful probes is `INCONCLUSIVE`.
- **`MATCH` is harder to reach.** It needs matching input-token counts on both sides; style,
  length and speed alone give `INCONCLUSIVE`. A match still does not prove the tier, because
  models of one family share a tokenizer.
- **The "same model" flag** needs three or more long answers that are word-for-word identical.
  Similar writing style alone is a `LOW` note. Use `"temperature": 0` for this check.
- **The knowledge-cutoff flag** is `MEDIUM` and needs stated cutoffs more than 6 months apart.
- **Default timeout** is 120 seconds (was 30), and failed requests are retried twice.
- **Requests are stricter.** An unknown name in `suites` is rejected instead of skipped, and a
  request may name at most 10 models.
- **Environment API keys are only sent to the host they belong to.** An `openai` or `anthropic`
  config pointed at another host must carry its own `api_key`.
- **Alembic was removed.** It was configured but had no migrations. Tables are created at
  startup, and new columns are added to an existing database file automatically.
- **The root scripts were removed** (`test_all_models.py`, `test_deep_analysis.py`,
  `view_results.py`). Use `llm-verify check` instead; raw answers are at
  `GET /api/v1/results/{run_id}`.

### Added

- **`llm-verify check`** probes an endpoint and prints the report without running the server,
  with exit codes for scripts and CI. `--dry-run` shows the size of a run without sending it.
- **Reference files.** Record a trusted run once (`--save-reference`), then compare any
  endpoint against it (`--reference`), or use `/api/v1/references/export` and `/compare`.
- **Background analyses** (`POST /api/v1/analysis/deep/jobs`) with progress, cancel and delete.
  Every report is saved and can be fetched again.
- **`POST /api/v1/analysis/deep/plan`** counts the requests a run would send.
- **Graded answers.** Capability prompts with one correct answer are scored, and a model that
  fails basic ones is flagged.
- **Input-token forensics.** Detects a hidden system prompt and a different tokenizer from the
  token counts the endpoint reports.
- **API metadata checks.** The model name the API itself reports is compared with the one
  requested.
- **Streaming measurements** (`"stream": true`): time to first token and speed after it.
- **Repeated sampling** (`"samples": 2-5`) with a `routing` flag when repeats of one prompt
  are handled differently, and an optional `temperature` per model.
- **Identity checks** recognize more model families (DeepSeek, Qwen, GLM, Grok, Doubao, ERNIE,
  Hunyuan, MiniMax, Gemma) and first-person maker statements such as "made by OpenAI".
- **Retries** for rate limits, temporary server errors and failed connections
  (`BENCHMARK_MAX_RETRIES`).
- **Token totals** per model in every report (`input_tokens_used`, `output_tokens_used`).

### Fixed

- Claude comparisons could never return `MATCH`, because the Anthropic adapter reported no
  token total.
- A cheaper tier answering for the requested one (Sonnet for Opus, `gpt-4o-mini` for `gpt-4o`)
  was not treated as an identity mismatch.
- Failed probes, for example from a wrong API key, were read as fraud.
- Dates in model IDs (`claude-opus-4-20250514`) were read as version numbers.
- Timeouts were stored with an empty message, so the timeout rate was always zero.
- An endpoint that refused streaming had every probe sent twice.
- `POST /api/v1/analysis/deep` and background jobs ignored `MAX_CONCURRENT_CALLS`.
- A database file from an older version failed on the first query after an upgrade.
- Work left running by a stopped server stayed marked as running.

### Known limits

- Telling tiers of one family apart (Opus, Sonnet, Haiku) is still the weakest part.
- Thresholds and weights are reasoned defaults; they have not been calibrated on real runs.
- Background jobs run inside one server process.

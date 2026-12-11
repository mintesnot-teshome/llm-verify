"""Shared setup for the ad-hoc scripts in the repository root.

Builds an HTTP client for a locally running LLM Verify server that sends the
bearer key every /api/v1 route requires, and picks which models to probe.

Environment:
    LLM_VERIFY_URL   Server base URL (default http://127.0.0.1:8001).
    API_ACCESS_KEY   Bearer key; falls back to API_ACCESS_KEY in .env.
"""

import os
import sys
from urllib.parse import urlsplit

import httpx

from llm_verify.config import get_settings

BASE = os.environ.get("LLM_VERIFY_URL", "http://127.0.0.1:8001")

# (display name, model id the suspect endpoint is asked for)
DEFAULT_MODELS = [
    ("Opus 4", "claude-opus-4-20250514"),
    ("Sonnet 4", "claude-sonnet-4-20250514"),
    ("Haiku 4.5", "claude-haiku-4-5-20251001"),
]


def make_client() -> httpx.Client:
    """Return a client for the local server, authenticated with API_ACCESS_KEY."""
    access_key = os.environ.get("API_ACCESS_KEY") or get_settings().api_access_key
    if not access_key:
        sys.exit("API_ACCESS_KEY is not set (environment or .env); the API will reject requests.")
    return httpx.Client(
        base_url=BASE,
        headers={"Authorization": f"Bearer {access_key}"},
        timeout=None,
    )


def models_from_argv() -> list[tuple[str, str]]:
    """Use model ids given on the command line, or the defaults."""
    if len(sys.argv) > 1:
        return [(model_id, model_id) for model_id in sys.argv[1:]]
    return DEFAULT_MODELS


def suspect_host() -> str:
    """Hostname of the configured suspect endpoint, for display."""
    return urlsplit(get_settings().suspect_api_base_url).hostname or "SUSPECT_API_BASE_URL not set"

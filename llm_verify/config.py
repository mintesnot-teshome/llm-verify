"""Centralized application configuration using pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Database ──
    database_url: str = "sqlite+aiosqlite:///./benchmarker.db"

    # ── AI Provider Keys ──
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    suspect_api_key: str = ""
    suspect_api_base_url: str = ""

    # ── Application ──
    api_access_key: str = ""
    allow_unauthenticated: bool = False
    api_requests_per_minute: int = 60
    allowed_api_hosts: str = ""
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # Seconds to wait for one answer; long answers from large models are slow.
    benchmark_timeout: int = Field(default=120, ge=1, le=600)
    # Times a rate-limited or temporarily failing request is sent again.
    benchmark_max_retries: int = Field(default=2, ge=0, le=5)
    max_concurrent_calls: int = Field(default=5, ge=1, le=50)

    @property
    def db_path(self) -> Path:
        """Extract the file path from the SQLite URL."""
        raw = self.database_url.replace("sqlite+aiosqlite:///", "")
        return Path(raw)

    @property
    def outbound_api_hosts(self) -> set[str]:
        """Return explicitly trusted outbound API hostnames."""
        return {
            host.strip().lower().rstrip(".")
            for host in self.allowed_api_hosts.split(",")
            if host.strip()
        }


def get_settings() -> Settings:
    """Create and return a Settings instance (cached at call site via Depends)."""
    return Settings()

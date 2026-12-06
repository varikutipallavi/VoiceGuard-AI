"""
Centralized configuration for VoiceGuard AI.

Keeps runtime parameters, batch limits, database settings, and file paths
decoupled from business logic. Reads overrides from environment variables or .env.
"""

from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables with safe defaults."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VoiceGuard AI"
    app_version: str = "1.0.0"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000

    # SQLite default for local development and prototype evaluation
    database_url: str = f"sqlite:///{(BASE_DIR / 'voiceguard.db').as_posix()}"

    # Bounded batch and payload limits to protect memory and latency
    max_batch_size: int = 1000
    max_transcript_length: int = 100_000
    max_turns_per_conversation: int = 500

    # Externalized deterministic policy rule file
    policy_rules_path: str = str(BASE_DIR / "src" / "rules" / "policy_rules.json")

    # Scikit-learn advisory model toggle (never overrides critical deterministic rules)
    enable_ml_advisor: bool = True

    # Logging
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()

"""Application configuration settings loaded from environment or defaults."""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Runtime settings for JobShield AI FastAPI backend."""

    APP_NAME: str = "JobShield AI API"
    APP_VERSION: str = "1.0.0"
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'backend' / 'jobshield.db').as_posix()}"

    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    MAX_FULL_TEXT_CHARS: int = 30000
    MAX_FIELD_CHARS: int = 15000
    MAX_TITLE_CHARS: int = 300
    MIN_TEXT_CHARS: int = 20

    model_config = SettingsConfigDict(
        env_prefix="JOBSHIELD_",
        extra="ignore",
    )


settings = Settings()

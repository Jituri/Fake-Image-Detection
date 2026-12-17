"""Application settings for the FastAPI backend."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(PROJECT_ROOT / ".env"), extra="ignore")

    data_dir: Path = PROJECT_ROOT / "data"
    model_dir: Path = PROJECT_ROOT / "models"
    database_path: Path = PROJECT_ROOT / "backend" / "predictions.db"
    upload_tmp_dir: Path = PROJECT_ROOT / "backend" / "temp_uploads"

    default_model: str = "xception_freq"
    max_image_size_mb: int = 10
    max_video_size_mb: int = 50
    video_max_frames: int = 12
    uncertainty_margin: float = 0.12
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]


settings = Settings()


"""Application configuration for NEURAWATT backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="NEURAWATT_",
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NEURAWATT"
    version: str = "1.0.0"
    env: str = "development"
    debug: bool = False

    # API Server
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
        ]
    )
    max_upload_mb: int = 100

    # Storage & Database
    data_dir: str = "data"
    models_dir: str = "models"
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'metadata' / 'neurawatt.db').as_posix()}"

    # Dataset & Signal Processing Defaults
    default_sampling_seconds: int = 6
    default_window_length: int = 99
    default_stride: int = 10
    default_normalization: str = "minmax"
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42

    # Training Defaults
    default_batch_size: int = 32
    default_epochs: int = 20
    default_learning_rate: float = 0.001
    device: str = "cpu"

    # Simulation Defaults
    simulation_tick_seconds: float = 1.0
    simulation_speed: float = 1.0

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else BACKEND_ROOT / p

    @property
    def models_path(self) -> Path:
        p = Path(self.models_dir)
        return p if p.is_absolute() else BACKEND_ROOT / p

    @property
    def raw_data_path(self) -> Path:
        return self.data_path / "raw"

    @property
    def processed_data_path(self) -> Path:
        return self.data_path / "processed"

    @property
    def synthetic_data_path(self) -> Path:
        return self.data_path / "synthetic"

    @property
    def windows_data_path(self) -> Path:
        return self.data_path / "windows"

    @property
    def reports_path(self) -> Path:
        return self.data_path / "reports"

    @property
    def metadata_path(self) -> Path:
        return self.data_path / "metadata"

    @property
    def checkpoints_path(self) -> Path:
        return self.models_path / "checkpoints"

    @property
    def exported_models_path(self) -> Path:
        return self.models_path / "exported"

    def ensure_directories(self) -> None:
        """Create all required data and model directories if absent."""
        dirs = [
            self.raw_data_path / "redd",
            self.raw_data_path / "ukdale",
            self.processed_data_path / "redd",
            self.processed_data_path / "ukdale",
            self.synthetic_data_path / "households",
            self.synthetic_data_path / "scenarios",
            self.windows_data_path / "train",
            self.windows_data_path / "validation",
            self.windows_data_path / "test",
            self.reports_path,
            self.metadata_path,
            self.checkpoints_path,
            self.exported_models_path,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings

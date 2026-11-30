"""Pytest fixtures for isolated NEURAWATT testing."""

from __future__ import annotations

import os
from pathlib import Path

# Preload onnx & onnxruntime before torch on Windows to avoid C++ runtime DLL init conflicts
import onnx  # noqa: F401
import onnxruntime  # noqa: F401
import pytest


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point NEURAWATT data/models/database to a temporary directory per test."""
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    db_path = data_dir / "metadata" / "test_neurawatt.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("NEURAWATT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("NEURAWATT_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("NEURAWATT_DATABASE_URL", f"sqlite:///{db_path.as_posix()}")

    from app.core.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()
    settings.ensure_directories()

    # Rebind SQLAlchemy engine/SessionLocal for the temp DB
    import app.database.session as db_session
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(settings.database_url, connect_args={"check_same_thread": False}, future=True)
    db_session.engine = engine
    db_session.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=db_session.Session)
    db_session.init_db()

    yield settings
    get_settings.cache_clear()

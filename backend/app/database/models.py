"""SQLAlchemy ORM models for NEURAWATT metadata persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    """Registered NILM dataset (real benchmark or synthetic)."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)  # redd, ukdale, csv, parquet, synthetic
    data_origin: Mapped[str] = mapped_column(String(32), nullable=False)  # real_benchmark, user_measured, synthetic
    source_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    sampling_frequency_hz: Mapped[float] = mapped_column(Float, default=1.0 / 6.0)
    measurement_units: Mapped[str] = mapped_column(String(16), default="watts")
    download_status: Mapped[str] = mapped_column(String(32), default="local")
    processing_status: Mapped[str] = mapped_column(String(32), default="raw")
    quality_status: Mapped[str] = mapped_column(String(32), default="unvalidated")
    file_location: Mapped[str] = mapped_column(String(512), nullable=False)
    appliance_availability: Mapped[list] = mapped_column(JSON, default=list)
    household_identifiers: Mapped[list] = mapped_column(JSON, default=list)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    versions: Mapped[list["DatasetVersion"]] = relationship(back_populates="dataset", cascade="all, delete-orphan")
    quality_reports: Mapped[list["DatasetQualityReport"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class DatasetVersion(Base):
    """Immutable snapshot/version of a processed or windowed dataset."""

    __tablename__ = "dataset_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    manifest_path: Mapped[str] = mapped_column(String(512), nullable=False)
    checksum: Mapped[str] = mapped_column(String(128), nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    window_length: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    normalization_method: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    dataset: Mapped["Dataset"] = relationship(back_populates="versions")


class DatasetProcessingJob(Base):
    """Tracks asynchronous dataset ingestion, cleaning, or windowing jobs."""

    __tablename__ = "dataset_processing_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Pending")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    output_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DatasetQualityReport(Base):
    """Quality and preprocessing report metadata for a dataset."""

    __tablename__ = "dataset_quality_reports"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, default=0)
    valid_rows: Mapped[int] = mapped_column(Integer, default=0)
    invalid_rows: Mapped[int] = mapped_column(Integer, default=0)
    duplicate_timestamps: Mapped[int] = mapped_column(Integer, default=0)
    missing_values: Mapped[int] = mapped_column(Integer, default=0)
    missing_intervals: Mapped[int] = mapped_column(Integer, default=0)
    sampling_frequency_hz: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    time_coverage_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    warnings_json: Mapped[list] = mapped_column(JSON, default=list)
    cleaning_actions_json: Mapped[list] = mapped_column(JSON, default=list)
    report_file_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    dataset: Mapped["Dataset"] = relationship(back_populates="quality_reports")


class Household(Base):
    """Household profile metadata (real or synthetic)."""

    __tablename__ = "households"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    profile_type: Mapped[str] = mapped_column(String(64), default="medium")
    data_origin: Mapped[str] = mapped_column(String(32), default="synthetic")
    appliances_json: Mapped[list] = mapped_column(JSON, default=list)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Appliance(Base):
    """Appliance taxonomy entry persisted in SQLite."""

    __tablename__ = "appliances"

    appliance_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    canonical_name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    operational_type: Mapped[str] = mapped_column(String(64), nullable=False)
    rated_power_range_watts: Mapped[list] = mapped_column(JSON, default=list)
    typical_operating_power_range: Mapped[list] = mapped_column(JSON, default=list)
    standby_power_range: Mapped[list] = mapped_column(JSON, default=list)
    configuration_json: Mapped[dict] = mapped_column(JSON, default=dict)


class SyntheticScenario(Base):
    """Tracks generated synthetic NILM scenarios."""

    __tablename__ = "synthetic_scenarios"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    scenario_type: Mapped[str] = mapped_column(String(64), nullable=False)
    household_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    noise_level: Mapped[str] = mapped_column(String(32), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    sampling_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    validation_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Model(Base):
    """Registered ML model artifact and metadata."""

    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)  # cnn1d, autoencoder_cnn1d
    dataset_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    target_appliances: Mapped[list] = mapped_column(JSON, default=list)
    window_length: Mapped[int] = mapped_column(Integer, default=99)
    sampling_seconds: Mapped[int] = mapped_column(Integer, default=6)
    normalization_method: Mapped[str] = mapped_column(String(32), default="minmax")
    normalization_params_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    checkpoint_path: Mapped[str] = mapped_column(String(512), nullable=False)
    onnx_fp32_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    onnx_int8_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="trained")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    metrics: Mapped[list["ModelMetrics"]] = relationship(back_populates="model", cascade="all, delete-orphan")


class TrainingJob(Base):
    """Tracks asynchronous model training runs."""

    __tablename__ = "training_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    architecture: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Pending")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    epochs_requested: Mapped[int] = mapped_column(Integer, default=20)
    epochs_completed: Mapped[int] = mapped_column(Integer, default=0)
    best_val_loss: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelMetrics(Base):
    """Stored evaluation metrics for a trained model."""

    __tablename__ = "model_metrics"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id"), nullable=False)
    split: Mapped[str] = mapped_column(String(32), default="test")
    mae_watts: Mapped[float] = mapped_column(Float, nullable=False)
    mse_watts2: Mapped[float] = mapped_column(Float, nullable=False)
    rmse_watts: Mapped[float] = mapped_column(Float, nullable=False)
    per_appliance_json: Mapped[dict] = mapped_column(JSON, default=dict)
    baseline_comparison_json: Mapped[dict] = mapped_column(JSON, default=dict)
    report_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    model: Mapped["Model"] = relationship(back_populates="metrics")


class SimulationSession(Base):
    """Metadata for a simulated household real-time stream."""

    __tablename__ = "simulation_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    household_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="stopped")
    speed: Mapped[float] = mapped_column(Float, default=1.0)
    seed: Mapped[int] = mapped_column(Integer, default=42)
    is_simulation: Mapped[bool] = mapped_column(Boolean, default=True)
    appliances_json: Mapped[list] = mapped_column(JSON, default=list)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    stopped_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class InferenceRecord(Base):
    """Summary metadata for a disaggregation inference request."""

    __tablename__ = "inference_records"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)  # ai_model, uninitialized
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    sampling_rate_hz: Mapped[float] = mapped_column(Float, default=1.0 / 6.0)
    total_energy_kwh: Mapped[float] = mapped_column(Float, default=0.0)
    appliance_summary_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

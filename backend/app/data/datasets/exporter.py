"""Multi-format dataset exporter (CSV, Parquet, NPZ, PyTorch .pt) and manifest generator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from app.utils.timestamps import utc_now_iso


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_timeseries_dataset(
    df: pd.DataFrame,
    output_dir: Path,
    basename: str,
) -> Dict[str, str]:
    """Export tabular NILM time-series to CSV and Parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{basename}.csv"
    pq_path = output_dir / f"{basename}.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)
    return {"csv": str(csv_path), "parquet": str(pq_path)}


def export_window_split(
    split_dir: Path,
    X: np.ndarray,
    Y: np.ndarray,
    appliances: List[str],
    metadata: List[Dict[str, Any]],
) -> Dict[str, str]:
    """Export windowed split to NPZ, PyTorch .pt, and Parquet."""
    split_dir.mkdir(parents=True, exist_ok=True)
    npz_path = split_dir / "windows.npz"
    pt_path = split_dir / "windows.pt"
    meta_path = split_dir / "windows_metadata.json"

    np.savez_compressed(npz_path, X=X, Y=Y, appliances=np.array(appliances, dtype=object))
    torch.save({"X": torch.as_tensor(X, dtype=torch.float32), "Y": torch.as_tensor(Y, dtype=torch.float32), "appliances": appliances}, pt_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Also export flattened Parquet for inspection/analytics
    paths = {"npz": str(npz_path), "pt": str(pt_path), "metadata": str(meta_path)}
    if len(X) > 0 and Y.ndim == 3:
        w = X.shape[-1]
        cols: Dict[str, Any] = {f"x_{i}": X[:, 0, i] for i in range(w)}
        for a_idx, app in enumerate(appliances):
            for i in range(w):
                cols[f"y_{app}_{i}"] = Y[:, a_idx, i]
        pq_path = split_dir / "windows.parquet"
        pd.DataFrame(cols).to_parquet(pq_path, index=False)
        paths["parquet"] = str(pq_path)

    return paths


def write_dataset_manifest(
    manifest_path: Path,
    dataset_id: str,
    version: str,
    data_source: str,
    data_origin: str,
    household_count: int,
    sample_count: int,
    appliances: List[str],
    sampling_seconds: int,
    window_length: int,
    stride: int,
    noise_config: str,
    normalization_method: str,
    split_sizes: Dict[str, int],
    seed: int,
    primary_artifact_path: Path,
    quality_report_ref: str | None = None,
) -> Dict[str, Any]:
    """Create and persist a dataset manifest JSON with SHA-256 checksum."""
    checksum = compute_sha256(primary_artifact_path) if primary_artifact_path.exists() else ""
    manifest = {
        "dataset_id": dataset_id,
        "dataset_version": version,
        "created_at": utc_now_iso(),
        "data_source": data_source,
        "data_origin": data_origin,
        "household_count": household_count,
        "sample_count": sample_count,
        "appliance_list": appliances,
        "sampling_seconds": sampling_seconds,
        "window_size": window_length,
        "stride": stride,
        "noise_configuration": noise_config,
        "normalization_method": normalization_method,
        "split_sizes": split_sizes,
        "random_seed": seed,
        "checksum_sha256": checksum,
        "quality_report_ref": quality_report_ref,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

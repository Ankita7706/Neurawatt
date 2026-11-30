"""Input and path security validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ALLOWED_DATA_EXTENSIONS = {".csv", ".parquet", ".pq", ".dat", ".txt"}


def safe_resolve_path(base_dir: Path, target_path: str | Path) -> Path:
    """Resolve target_path inside base_dir and block path traversal."""
    base_resolved = base_dir.resolve()
    candidate = Path(target_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_resolved / candidate).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path '{target_path}' escapes allowed directory.") from exc
    return resolved


def validate_file_extension(filename: str, allowed: Iterable[str] = ALLOWED_DATA_EXTENSIONS) -> str:
    """Validate that a file extension is in the allowed allowlist."""
    ext = Path(filename).suffix.lower()
    allowed_set = {e.lower() for e in allowed}
    if ext not in allowed_set:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(allowed_set)}")
    return ext


def validate_power_array(values: Sequence[float], allow_negative: bool = False) -> np.ndarray:
    """Validate a numeric power array for finiteness and physical non-negativity."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Power series must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Power series contains NaN or infinite values.")
    if not allow_negative and np.any(arr < 0):
        raise ValueError("Power series contains negative values where physically invalid.")
    return arr

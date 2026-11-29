"""Centralized data service managing datasets, inference results, and live simulation."""

from __future__ import annotations

import base64
import io
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import (
    APPLIANCE_CATALOG,
    APPLIANCE_KEYS,
    SAMPLE_DATA_DIR,
    UPLOADS_DIR,
    load_settings,
    save_settings,
)
from backend.data_processing.adapters import adapt_dataset
from backend.data_processing.preprocessor import ValidationReport, validate_and_clean
from backend.data_processing.sample_generator import ensure_sample_csvs, generate_demo_household_data
from backend.inference.engine import InferenceResult, NILMInferenceEngine


class CentralizedDataService:
    """Single source of truth for all NEURAWATT dashboard pages and REST APIs."""

    def __init__(self) -> None:
        ensure_sample_csvs()
        self.engine = NILMInferenceEngine()
        self._datasets: Dict[str, pd.DataFrame] = {}
        self._validation_reports: Dict[str, Dict[str, Any]] = {}
        self._dataset_meta: Dict[str, Dict[str, str]] = {}
        self._inference_cache: Dict[str, InferenceResult] = {}

        # Live simulator state (Demonstration Mode)
        self.live_running: bool = False
        self.live_paused: bool = False
        self.live_history: pd.DataFrame = pd.DataFrame()
        self.live_events: List[Dict[str, str]] = []
        self._live_step_idx: int = 0

        self._load_initial_datasets()
        self.reset_live_simulation()

    def _load_initial_datasets(self) -> None:
        demo_df = generate_demo_household_data(days=30, freq_minutes=5, seed=42)
        self._datasets["demo_odisha_home"] = demo_df
        self._validation_reports["demo_odisha_home"] = {
            "total_rows": len(demo_df),
            "valid_rows": len(demo_df),
            "missing_timestamps": 0,
            "missing_power_values": 0,
            "negative_power_values": 0,
            "outlier_count": 0,
            "sampling_interval_sec": 300.0,
            "has_ground_truth": False,
        }
        self._dataset_meta["demo_odisha_home"] = {
            "adapter_used": "demo_generator",
            "timestamp_source": "timestamp",
            "aggregate_source": "aggregate_power_w",
            "ground_truth_appliances": "none (synthetic demo)",
        }

        # Load any CSVs already in data/uploads/
        for csv_path in UPLOADS_DIR.glob("*.csv"):
            try:
                raw = pd.read_csv(csv_path)
                self.register_dataframe(csv_path.stem, raw, adapter="auto")
            except Exception:
                pass

    def list_datasets(self) -> List[str]:
        return list(self._datasets.keys())

    def register_dataframe(
        self,
        name: str,
        raw_df: pd.DataFrame,
        adapter: str = "auto",
        column_mapping: Optional[Dict[str, str]] = None,
        missing_strategy: str = "interpolate",
    ) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
        """Adapt, validate, clean, and register a dataset."""
        adapted, meta = adapt_dataset(raw_df, adapter=adapter, column_mapping=column_mapping)
        cleaned, report = validate_and_clean(adapted, missing_strategy=missing_strategy)  # type: ignore[arg-type]
        clean_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in name).strip("_") or "uploaded_dataset"
        self._datasets[clean_name] = cleaned
        self._validation_reports[clean_name] = report.to_dict()
        self._dataset_meta[clean_name] = meta
        self._inference_cache.pop(clean_name, None)

        # Persist uploaded CSV
        cleaned.to_csv(UPLOADS_DIR / f"{clean_name}.csv", index=False)
        return clean_name, report.to_dict(), meta

    def ingest_base64_csv(
        self,
        contents: str,
        filename: str,
        adapter: str = "auto",
        column_mapping: Optional[Dict[str, str]] = None,
        missing_strategy: str = "interpolate",
    ) -> Tuple[str, Dict[str, Any], Dict[str, str], pd.DataFrame]:
        """Decode a Dash dcc.Upload base64 CSV string and register it."""
        _, content_string = contents.split(",", 1)
        decoded = base64.b64decode(content_string)
        raw_df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
        stem = Path(filename).stem
        dataset_id, report, meta = self.register_dataframe(
            stem, raw_df, adapter=adapter, column_mapping=column_mapping, missing_strategy=missing_strategy
        )
        return dataset_id, report, meta, raw_df

    def get_active_result(self) -> InferenceResult:
        """Return InferenceResult for the currently configured dataset & model settings."""
        settings = load_settings()
        dataset_id = settings.get("active_dataset", "demo_odisha_home")
        if dataset_id not in self._datasets:
            dataset_id = "demo_odisha_home"

        backend = settings.get("model_backend", "demo")
        window_size = int(settings.get("window_size", 59))
        norm = settings.get("normalization", "zscore")
        cache_key = f"{dataset_id}:{backend}:{window_size}:{norm}"

        if cache_key not in self._inference_cache:
            df = self._datasets[dataset_id]
            res = self.engine.run(df, requested_backend=backend, window_size=window_size, normalization=norm)
            self._inference_cache[cache_key] = res
        return self._inference_cache[cache_key]

    def get_dataset_info(self, dataset_id: Optional[str] = None) -> Dict[str, Any]:
        settings = load_settings()
        ds = dataset_id or settings.get("active_dataset", "demo_odisha_home")
        if ds not in self._datasets:
            ds = "demo_odisha_home"
        return {
            "dataset_id": ds,
            "validation": self._validation_reports.get(ds, {}),
            "meta": self._dataset_meta.get(ds, {}),
            "rows": len(self._datasets[ds]),
        }

    def set_active_dataset(self, dataset_id: str) -> None:
        if dataset_id in self._datasets:
            save_settings({"active_dataset": dataset_id})
            self._inference_cache.clear()

    # --- Live Simulation Controls (Demonstration Mode) ---
    def reset_live_simulation(self) -> None:
        """Reset live stream buffer to the latest 30 points of demo data."""
        base_df = self._datasets["demo_odisha_home"].tail(30).copy().reset_index(drop=True)
        now = datetime.now().replace(microsecond=0)
        base_df["timestamp"] = [now - timedelta(seconds=2 * (len(base_df) - 1 - i)) for i in range(len(base_df))]
        self.live_history = base_df
        self.live_events = [
            {
                "timestamp": now.strftime("%H:%M:%S"),
                "appliance": "System",
                "event": "Simulation initialized (DEMO MODE)",
                "power_w": f"{base_df['aggregate_power_w'].iloc[-1]:.0f} W",
            }
        ]
        self._live_step_idx = 0
        self.live_running = False
        self.live_paused = False

    def step_live_simulation(self) -> pd.DataFrame:
        """Advance live demonstration stream by one tick if running and not paused."""
        if not self.live_running or self.live_paused:
            return self.live_history

        self._live_step_idx += 1
        rng = np.random.default_rng(1000 + self._live_step_idx)
        prev = self.live_history.iloc[-1].copy()
        now = datetime.now().replace(microsecond=0)

        new_row: Dict[str, Any] = {"timestamp": now}
        # Simulate realistic small variations + occasional appliance switching
        for key in APPLIANCE_KEYS:
            val = float(prev[key])
            # Occasional state toggle for Microwave or Water Heater
            if key == "microwave" and self._live_step_idx % 12 == 0:
                val = 1140.0 if val < 50.0 else 2.0
            elif key == "air_conditioner" and self._live_step_idx % 18 == 0:
                val = 1280.0 if val < 80.0 else 3.0
            elif val > 20.0:
                val = max(0.0, val + float(rng.normal(0, max(2.0, val * 0.025))))
            new_row[key] = round(val, 2)

            thresh = float(APPLIANCE_CATALOG[key]["active_threshold_w"])
            was_on = float(prev[key]) >= thresh
            is_on = val >= thresh
            if was_on != is_on:
                self.live_events.insert(
                    0,
                    {
                        "timestamp": now.strftime("%H:%M:%S"),
                        "appliance": APPLIANCE_CATALOG[key]["name"],
                        "event": "Activated" if is_on else "Deactivated",
                        "power_w": f"{val:.0f} W",
                    },
                )

        new_row["aggregate_power_w"] = round(sum(new_row[k] for k in APPLIANCE_KEYS) + float(rng.normal(0, 6.0)), 2)
        new_row["reactive_power_var"] = round(new_row["aggregate_power_w"] * 0.22, 2)
        new_row["voltage_v"] = round(231.0 + float(rng.normal(0, 0.5)), 2)
        new_row["current_a"] = round(new_row["aggregate_power_w"] / 231.0, 3)

        self.live_history = pd.concat([self.live_history, pd.DataFrame([new_row])], ignore_index=True).tail(120)
        self.live_events = self.live_events[:20]
        return self.live_history


data_service = CentralizedDataService()

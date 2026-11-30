"""Automated physical and mathematical validation for synthetic NILM datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from app.data.synthetic.household_generator import GeneratedHouseholdData
from app.data.synthetic.noise_generator import NOISE_PRESETS, NoiseSeverity
from app.schemas.appliance import get_appliance_registry


@dataclass
class SyntheticValidationResult:
    passed: bool
    checks_run: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks_run": self.checks_run,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_synthetic_dataset(generated: GeneratedHouseholdData) -> SyntheticValidationResult:
    """Validate physical, temporal, and registry consistency of synthetic NILM data."""
    df = generated.dataframe
    state_df = generated.state_dataframe
    apps = generated.appliance_columns
    registry = get_appliance_registry()

    checks: List[str] = []
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Registry check
    checks.append("appliance_registry_match")
    for app in apps:
        if registry.get(app) is None:
            errors.append(f"Appliance '{app}' is not present in the NEURAWATT appliance registry.")

    # 2. Timestamp validity & monotonicity
    checks.append("monotonic_valid_timestamps")
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        errors.append("Dataset contains invalid/NaT timestamps.")
    elif not ts.is_monotonic_increasing:
        errors.append("Timestamps are not monotonically increasing.")

    # 3. Non-negativity of all power columns
    checks.append("non_negative_power")
    for col in ["aggregate_active_power"] + apps:
        if col not in df.columns:
            errors.append(f"Missing expected power column '{col}'.")
            continue
        vals = df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            errors.append(f"Column '{col}' contains non-finite values.")
        if np.any(vals < 0):
            errors.append(f"Column '{col}' contains negative values.")

    # 4. Aggregate vs appliance sum consistency
    checks.append("aggregate_vs_appliance_sum")
    if not errors:
        app_sum = df[apps].sum(axis=1).to_numpy(dtype=np.float64)
        agg = df["aggregate_active_power"].to_numpy(dtype=np.float64)
        diff = agg - app_sum

        sev = NoiseSeverity(generated.noise_level)
        cfg = NOISE_PRESETS[sev]
        max_expected_neg_dev = max(5.0, 5.0 * cfg.gaussian_std_watts + cfg.drift_amplitude_watts + cfg.low_freq_amplitude_watts)
        if sev == NoiseSeverity.CLEAN and np.max(np.abs(diff)) > 1e-2:
            errors.append(f"Clean aggregate deviates from appliance sum (max abs diff={np.max(np.abs(diff)):.4f} W).")
        elif np.min(diff) < -max_expected_neg_dev:
            errors.append(
                f"Aggregate power is significantly lower than sum of appliances (min diff={np.min(diff):.2f} W)."
            )

    # 5. OFF state power consistency
    checks.append("off_state_power_bounds")
    for app in apps:
        state_col = f"{app}_state"
        if state_col in state_df.columns and app in df.columns:
            defn = registry.get(app)
            max_standby = (defn.standby_power_range[1] * 2.0 + 1.0) if defn else 15.0
            off_mask = state_df[state_col].isin(["off", "standby", "idle"])
            if off_mask.any():
                off_max = float(df.loc[off_mask, app].max())
                if off_max > max_standby:
                    errors.append(
                        f"Appliance '{app}' OFF/standby power ({off_max:.2f} W) exceeds expected standby bound ({max_standby:.2f} W)."
                    )

    # 6. Washing machine state transition order check
    if "washing_machine_state" in state_df.columns:
        checks.append("washing_machine_state_transitions")
        valid_order = {"idle": 0, "fill": 1, "wash": 2, "heat": 3, "rinse": 4, "spin": 5, "complete": 6}
        seq = state_df["washing_machine_state"].tolist()
        for i in range(1, len(seq)):
            prev_s, curr_s = seq[i - 1], seq[i]
            if prev_s != curr_s and curr_s != "idle" and prev_s != "idle":
                if valid_order.get(curr_s, 0) < valid_order.get(prev_s, 0):
                    warnings.append(f"Unexpected washing_machine transition {prev_s} -> {curr_s} at index {i}.")

    return SyntheticValidationResult(
        passed=len(errors) == 0,
        checks_run=checks,
        errors=errors,
        warnings=warnings,
    )

"""Synthetic household timeline generator for NEURAWATT."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.data.synthetic.appliance_state_machines import ApplianceTrace, generate_appliance_trace
from app.data.synthetic.noise_generator import NoiseSeverity, generate_measurement_noise


@dataclass
class HouseholdProfileConfig:
    profile_name: str
    appliances: List[str]
    activity_multiplier: float = 1.0
    default_noise: NoiseSeverity = NoiseSeverity.LOW


HOUSEHOLD_PROFILES: Dict[str, HouseholdProfileConfig] = {
    "small": HouseholdProfileConfig(
        profile_name="small",
        appliances=["refrigerator", "ceiling_fan", "led_lighting", "television", "electric_kettle"],
        activity_multiplier=0.85,
        default_noise=NoiseSeverity.LOW,
    ),
    "medium": HouseholdProfileConfig(
        profile_name="medium",
        appliances=[
            "refrigerator",
            "ceiling_fan",
            "led_lighting",
            "television",
            "washing_machine",
            "electric_kettle",
            "induction_cooktop",
            "water_heater",
            "laptop_computer",
        ],
        activity_multiplier=1.0,
        default_noise=NoiseSeverity.LOW,
    ),
    "high_consumption": HouseholdProfileConfig(
        profile_name="high_consumption",
        appliances=[
            "refrigerator",
            "air_conditioner",
            "water_heater",
            "washing_machine",
            "electric_kettle",
            "induction_cooktop",
            "ceiling_fan",
            "led_lighting",
            "television",
            "microwave",
            "iron",
            "water_pump",
            "laptop_computer",
        ],
        activity_multiplier=1.25,
        default_noise=NoiseSeverity.MODERATE,
    ),
}


@dataclass
class GeneratedHouseholdData:
    household_id: str
    profile_name: str
    dataframe: pd.DataFrame
    state_dataframe: pd.DataFrame
    appliance_columns: List[str]
    noise_level: str
    seed: int
    sampling_seconds: int
    data_origin: str = "synthetic"
    metadata: Dict[str, object] = field(default_factory=dict)


def generate_household_timeline(
    household_id: str = "synth_hh_1",
    profile_name: str = "medium",
    duration_seconds: int = 86400,
    sampling_seconds: int = 6,
    appliances: Optional[List[str]] = None,
    noise_level: Optional[str] = None,
    seed: int = 42,
    start_time: Optional[datetime] = None,
    forced_hours: Optional[List[int]] = None,
    n_events_override: Optional[int] = None,
) -> GeneratedHouseholdData:
    """Generate a physically consistent synthetic household timeline."""
    if duration_seconds <= 0 or sampling_seconds <= 0:
        raise ValueError("duration_seconds and sampling_seconds must be positive.")

    profile = HOUSEHOLD_PROFILES.get(profile_name.lower(), HOUSEHOLD_PROFILES["medium"])
    app_list = appliances if appliances else list(profile.appliances)
    sev = NoiseSeverity(noise_level) if noise_level else profile.default_noise
    rng = np.random.default_rng(seed)

    t0 = start_time or datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    n_samples = max(10, duration_seconds // sampling_seconds)
    timestamps = pd.date_range(start=t0, periods=n_samples, freq=f"{sampling_seconds}s", tz="UTC")

    power_data: Dict[str, object] = {"timestamp": timestamps, "household_id": household_id}
    state_data: Dict[str, object] = {"timestamp": timestamps}
    total_appliance_power = np.zeros(n_samples, dtype=np.float64)

    for app in app_list:
        trace: ApplianceTrace = generate_appliance_trace(
            appliance_name=app,
            timestamps=timestamps,
            sampling_seconds=sampling_seconds,
            rng=rng,
            forced_hours=forced_hours,
            n_events=n_events_override,
        )
        power_data[app] = np.round(trace.power_watts, 3)
        state_data[f"{app}_state"] = trace.states
        total_appliance_power += power_data[app]  # type: ignore[operator]

    noise = generate_measurement_noise(n_samples, severity=sev, rng=rng)
    # Keep ground-truth sum intact; aggregate is strictly sum(appliances) + noise, clipped >= 0
    aggregate = np.clip(total_appliance_power + noise, 0.0, None)
    power_data["aggregate_active_power"] = np.round(aggregate, 3)
    power_data["data_origin"] = "synthetic"

    df = pd.DataFrame(power_data)
    state_df = pd.DataFrame(state_data)

    return GeneratedHouseholdData(
        household_id=household_id,
        profile_name=profile.profile_name,
        dataframe=df,
        state_dataframe=state_df,
        appliance_columns=app_list,
        noise_level=sev.value,
        seed=seed,
        sampling_seconds=sampling_seconds,
        metadata={
            "duration_seconds": duration_seconds,
            "n_samples": n_samples,
            "noise_mean_watts": round(float(np.mean(noise)), 4),
            "noise_std_watts": round(float(np.std(noise)), 4),
        },
    )

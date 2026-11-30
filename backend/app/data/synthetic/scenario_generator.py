"""Scenario-based synthetic NILM dataset generator."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional

from app.data.synthetic.household_generator import GeneratedHouseholdData, generate_household_timeline


class ScenarioType(str, Enum):
    SINGLE_APPLIANCE = "single_appliance"
    TWO_OVERLAPPING = "two_overlapping"
    MULTIPLE_OVERLAPPING = "multiple_overlapping"
    HIGH_LOAD = "high_load"
    LOW_LOAD = "low_load"
    NIGHT_TIME = "night_time"
    MORNING_ROUTINE = "morning_routine"
    EVENING_ROUTINE = "evening_routine"
    COOKING = "cooking"
    COOLING = "cooling"
    LAUNDRY = "laundry"
    LONG_DURATION = "long_duration"
    RANDOMIZED_PLAUSIBLE = "randomized_plausible"


SCENARIO_PRESETS: Dict[ScenarioType, Dict[str, object]] = {
    ScenarioType.SINGLE_APPLIANCE: {
        "appliances": ["refrigerator"],
        "duration_seconds": 7200,
        "forced_hours": None,
        "n_events": 3,
    },
    ScenarioType.TWO_OVERLAPPING: {
        "appliances": ["refrigerator", "electric_kettle"],
        "duration_seconds": 3600,
        "forced_hours": [8],
        "n_events": 2,
    },
    ScenarioType.MULTIPLE_OVERLAPPING: {
        "appliances": ["refrigerator", "air_conditioner", "induction_cooktop", "ceiling_fan", "led_lighting"],
        "duration_seconds": 14400,
        "forced_hours": [19, 20, 21],
        "n_events": 3,
    },
    ScenarioType.HIGH_LOAD: {
        "profile": "high_consumption",
        "duration_seconds": 21600,
        "forced_hours": [18, 19, 20, 21],
        "n_events": 3,
    },
    ScenarioType.LOW_LOAD: {
        "appliances": ["refrigerator", "ceiling_fan", "led_lighting"],
        "duration_seconds": 14400,
        "forced_hours": [2, 3, 4],
        "n_events": 1,
    },
    ScenarioType.NIGHT_TIME: {
        "appliances": ["refrigerator", "air_conditioner", "ceiling_fan"],
        "duration_seconds": 28800,
        "forced_hours": [23, 0, 1, 2, 3, 4, 5],
        "n_events": 2,
    },
    ScenarioType.MORNING_ROUTINE: {
        "appliances": ["refrigerator", "water_heater", "electric_kettle", "induction_cooktop", "water_pump", "iron"],
        "duration_seconds": 14400,
        "forced_hours": [6, 7, 8, 9],
        "n_events": 2,
    },
    ScenarioType.EVENING_ROUTINE: {
        "appliances": ["refrigerator", "led_lighting", "ceiling_fan", "television", "induction_cooktop", "air_conditioner"],
        "duration_seconds": 18000,
        "forced_hours": [18, 19, 20, 21, 22],
        "n_events": 2,
    },
    ScenarioType.COOKING: {
        "appliances": ["refrigerator", "induction_cooktop", "microwave", "electric_kettle"],
        "duration_seconds": 7200,
        "forced_hours": [12, 13, 19, 20],
        "n_events": 2,
    },
    ScenarioType.COOLING: {
        "appliances": ["refrigerator", "air_conditioner", "ceiling_fan"],
        "duration_seconds": 21600,
        "forced_hours": [13, 14, 15, 16, 22, 23],
        "n_events": 2,
    },
    ScenarioType.LAUNDRY: {
        "appliances": ["refrigerator", "washing_machine", "iron"],
        "duration_seconds": 10800,
        "forced_hours": [8, 9, 10],
        "n_events": 1,
    },
    ScenarioType.LONG_DURATION: {
        "profile": "medium",
        "duration_seconds": 172800,  # 48 hours
        "forced_hours": None,
        "n_events": None,
    },
    ScenarioType.RANDOMIZED_PLAUSIBLE: {
        "profile": "medium",
        "duration_seconds": 86400,
        "forced_hours": None,
        "n_events": None,
    },
}


def generate_scenario(
    scenario_type: ScenarioType | str = ScenarioType.RANDOMIZED_PLAUSIBLE,
    household_id: str = "synth_hh_1",
    household_profile: str = "medium",
    sampling_seconds: int = 6,
    noise_level: str = "low",
    seed: int = 42,
    duration_seconds: Optional[int] = None,
    appliances: Optional[List[str]] = None,
) -> GeneratedHouseholdData:
    """Generate a named synthetic NILM scenario with deterministic reproducibility."""
    st = ScenarioType(scenario_type) if isinstance(scenario_type, str) else scenario_type
    preset = SCENARIO_PRESETS[st]

    prof = str(preset.get("profile", household_profile))
    dur = int(duration_seconds or preset["duration_seconds"])  # type: ignore[arg-type]
    apps = appliances or preset.get("appliances")  # type: ignore[assignment]
    forced_hours = preset.get("forced_hours")  # type: ignore[assignment]
    n_events = preset.get("n_events")  # type: ignore[assignment]

    start_dt = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    if forced_hours:
        start_dt = start_dt.replace(hour=int(forced_hours[0]))

    res = generate_household_timeline(
        household_id=household_id,
        profile_name=prof,
        duration_seconds=dur,
        sampling_seconds=sampling_seconds,
        appliances=apps,  # type: ignore[arg-type]
        noise_level=noise_level,
        seed=seed,
        start_time=start_dt,
        forced_hours=forced_hours,  # type: ignore[arg-type]
        n_events_override=n_events,  # type: ignore[arg-type]
    )
    res.metadata["scenario_type"] = st.value
    return res

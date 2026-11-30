"""Tests for synthetic appliance state machines, scenarios, and validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.synthetic.appliance_profiles import DEFAULT_SIM_CONFIGS
from app.data.synthetic.appliance_state_machines import generate_appliance_trace
from app.data.synthetic.household_generator import generate_household_timeline
from app.data.synthetic.scenario_generator import ScenarioType, generate_scenario
from app.data.synthetic.validation import validate_synthetic_dataset


def test_all_appliance_state_machines_and_washing_machine_stages() -> None:
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=600, freq="6s")
    rng = np.random.default_rng(123)
    for app_name in DEFAULT_SIM_CONFIGS:
        trace = generate_appliance_trace(app_name, ts, sampling_seconds=6, rng=rng)
        assert len(trace.power_watts) == 600
        assert len(trace.states) == 600
        assert np.all(trace.power_watts >= 0.0)

    wm = generate_appliance_trace("washing_machine", ts, sampling_seconds=6, rng=np.random.default_rng(7), n_events=1)
    unique_states = set(wm.states)
    assert "wash" in unique_states or "spin" in unique_states


def test_household_aggregate_consistency_and_validation() -> None:
    gen_clean = generate_household_timeline(
        household_id="hh_clean",
        profile_name="medium",
        duration_seconds=3600,
        sampling_seconds=6,
        noise_level="clean",
        seed=42,
    )
    df = gen_clean.dataframe
    app_sum = df[gen_clean.appliance_columns].sum(axis=1).to_numpy()
    agg = df["aggregate_active_power"].to_numpy()
    assert np.allclose(agg, app_sum, atol=1e-2)

    val_res = validate_synthetic_dataset(gen_clean)
    assert val_res.passed, f"Validation errors: {val_res.errors}"


def test_scenarios_generation_and_validation() -> None:
    for st in [ScenarioType.COOKING, ScenarioType.COOLING, ScenarioType.LAUNDRY, ScenarioType.TWO_OVERLAPPING]:
        scen = generate_scenario(scenario_type=st, seed=99, noise_level="low")
        res = validate_synthetic_dataset(scen)
        assert res.passed, f"Scenario {st} failed validation: {res.errors}"

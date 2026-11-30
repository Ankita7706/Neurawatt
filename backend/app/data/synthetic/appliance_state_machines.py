"""Behavioral state-machine generators for residential NILM appliances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.data.synthetic.appliance_profiles import ApplianceSimConfig, DEFAULT_SIM_CONFIGS


@dataclass
class ApplianceTrace:
    """Generated power trace and matching state labels for one appliance."""

    appliance_name: str
    power_watts: np.ndarray
    states: List[str]


def _standby_baseline(n: int, cfg: ApplianceSimConfig, rng: np.random.Generator) -> np.ndarray:
    low, high = cfg.standby_power_watts
    if high <= 0.0:
        return np.zeros(n, dtype=np.float64)
    base = rng.uniform(low, high)
    return np.clip(base + rng.normal(0.0, 0.15, size=n), 0.0, high * 1.2)


def _pick_event_starts(
    timestamps: pd.DatetimeIndex,
    cfg: ApplianceSimConfig,
    sampling_seconds: int,
    rng: np.random.Generator,
    n_events: Optional[int] = None,
    forced_hours: Optional[List[int]] = None,
) -> List[int]:
    n = len(timestamps)
    total_days = max(1.0, (n * sampling_seconds) / 86400.0)
    if n_events is None:
        lo, hi = cfg.daily_activations
        count = max(1, int(round(rng.uniform(lo, hi) * total_days)))
    else:
        count = max(0, n_events)

    if count == 0 or n < 4:
        return []

    hours = timestamps.hour.to_numpy()
    allowed_hrs = set(forced_hours if forced_hours is not None else cfg.preferred_hours)
    weights = np.array([3.0 if h in allowed_hrs else 0.25 for h in hours], dtype=np.float64)
    weights /= weights.sum()
    chosen = rng.choice(n, size=min(count, n), replace=False, p=weights)
    return sorted(int(i) for i in chosen)


def _generate_refrigerator(
    timestamps: pd.DatetimeIndex,
    cfg: ApplianceSimConfig,
    sampling_seconds: int,
    rng: np.random.Generator,
    **kwargs: object,
) -> ApplianceTrace:
    n = len(timestamps)
    power = _standby_baseline(n, cfg, rng)
    states = ["standby"] * n

    nominal = rng.uniform(*cfg.operating_power_watts)
    idx = int(rng.integers(0, max(1, int(600 / sampling_seconds))))
    while idx < n:
        on_steps = max(3, int(rng.integers(cfg.min_cycle_seconds, cfg.max_cycle_seconds) / sampling_seconds))
        off_steps = max(3, int(rng.integers(1500, 3200) / sampling_seconds))
        end = min(n, idx + on_steps)
        # Optional defrost cycle (~8% chance)
        is_defrost = rng.random() < 0.08
        if is_defrost:
            defrost_end = min(n, idx + max(2, int(900 / sampling_seconds)))
            power[idx:defrost_end] = rng.uniform(280.0, 340.0, size=defrost_end - idx)
            for k in range(idx, defrost_end):
                states[k] = "defrost"
        else:
            # Startup inrush spike + gradual compressor stabilization
            spike_n = min(cfg.startup_spike_samples, end - idx)
            power[idx : idx + spike_n] = nominal * cfg.startup_spike_multiplier
            if end - idx > spike_n:
                decay = np.linspace(1.06, 0.96, end - idx - spike_n)
                noise = rng.normal(0.0, 3.0, size=end - idx - spike_n)
                power[idx + spike_n : end] = np.clip(nominal * decay + noise, 60.0, 350.0)
            for k in range(idx, end):
                states[k] = "compressor_on"
        idx = end + off_steps

    return ApplianceTrace("refrigerator", np.clip(power, 0.0, None), states)


def _generate_air_conditioner(
    timestamps: pd.DatetimeIndex,
    cfg: ApplianceSimConfig,
    sampling_seconds: int,
    rng: np.random.Generator,
    forced_hours: Optional[List[int]] = None,
    n_events: Optional[int] = None,
    **kwargs: object,
) -> ApplianceTrace:
    n = len(timestamps)
    power = _standby_baseline(n, cfg, rng)
    states = ["off"] * n
    starts = _pick_event_starts(timestamps, cfg, sampling_seconds, rng, n_events=n_events, forced_hours=forced_hours)

    for s in starts:
        dur_steps = max(6, int(rng.integers(cfg.min_cycle_seconds, cfg.max_cycle_seconds) / sampling_seconds))
        end = min(n, s + dur_steps)
        nominal = rng.uniform(*cfg.operating_power_watts)
        # Startup ramp
        ramp_n = min(cfg.startup_spike_samples, end - s)
        power[s : s + ramp_n] = nominal * cfg.startup_spike_multiplier
        for k in range(s, s + ramp_n):
            states[k] = "startup"
        # Inverter modulation + cooling cycles
        rem = end - (s + ramp_n)
        if rem > 0:
            t = np.linspace(0.0, 3.0 * np.pi, rem)
            mod = 0.85 + 0.20 * np.sin(t) + rng.normal(0.0, 0.02, size=rem)
            power[s + ramp_n : end] = np.clip(nominal * mod, 450.0, 2200.0)
            for k in range(s + ramp_n, end):
                states[k] = "cooling_inverter"

    return ApplianceTrace("air_conditioner", np.clip(power, 0.0, None), states)


def _generate_water_heater(
    timestamps: pd.DatetimeIndex,
    cfg: ApplianceSimConfig,
    sampling_seconds: int,
    rng: np.random.Generator,
    forced_hours: Optional[List[int]] = None,
    n_events: Optional[int] = None,
    **kwargs: object,
) -> ApplianceTrace:
    n = len(timestamps)
    power = _standby_baseline(n, cfg, rng)
    states = ["off"] * n
    starts = _pick_event_starts(timestamps, cfg, sampling_seconds, rng, n_events=n_events, forced_hours=forced_hours)

    for s in starts:
        dur_steps = max(4, int(rng.integers(cfg.min_cycle_seconds, cfg.max_cycle_seconds) / sampling_seconds))
        end = min(n, s + dur_steps)
        heating_w = rng.uniform(*cfg.operating_power_watts)
        power[s:end] = heating_w + rng.normal(0.0, 8.0, size=end - s)
        for k in range(s, end):
            states[k] = "heating"
        # Optional reheat burst
        if rng.random() < 0.3 and end + 10 < n:
            rs = end + int(rng.integers(5, 15))
            re_end = min(n, rs + max(2, dur_steps // 4))
            power[rs:re_end] = heating_w + rng.normal(0.0, 8.0, size=re_end - rs)
            for k in range(rs, re_end):
                states[k] = "reheating"

    return ApplianceTrace("water_heater", np.clip(power, 0.0, None), states)


def _generate_washing_machine(
    timestamps: pd.DatetimeIndex,
    cfg: ApplianceSimConfig,
    sampling_seconds: int,
    rng: np.random.Generator,
    forced_hours: Optional[List[int]] = None,
    n_events: Optional[int] = None,
    **kwargs: object,
) -> ApplianceTrace:
    n = len(timestamps)
    power = _standby_baseline(n, cfg, rng)
    states = ["idle"] * n
    starts = _pick_event_starts(timestamps, cfg, sampling_seconds, rng, n_events=n_events, forced_hours=forced_hours)

    stage_specs = [
        ("fill", 0.08, (60.0, 110.0)),
        ("wash", 0.32, (220.0, 420.0)),
        ("heat", 0.22, (1500.0, 1950.0)),
        ("rinse", 0.20, (180.0, 350.0)),
        ("spin", 0.15, (480.0, 820.0)),
        ("complete", 0.03, (5.0, 15.0)),
    ]

    for s in starts:
        total_steps = max(12, int(rng.integers(cfg.min_cycle_seconds, cfg.max_cycle_seconds) / sampling_seconds))
        cursor = s
        for stage_name, frac, p_range in stage_specs:
            if cursor >= n:
                break
            st_steps = max(1, int(round(total_steps * frac)))
            end = min(n, cursor + st_steps)
            base_p = rng.uniform(*p_range)
            if stage_name == "wash":
                # Agitation pulses
                pulses = base_p * (0.65 + 0.55 * (np.arange(end - cursor) % 2))
                power[cursor:end] = pulses + rng.normal(0.0, 12.0, size=end - cursor)
            else:
                power[cursor:end] = base_p + rng.normal(0.0, 8.0, size=end - cursor)
            for k in range(cursor, end):
                states[k] = stage_name
            cursor = end

    return ApplianceTrace("washing_machine", np.clip(power, 0.0, None), states)


def _generate_pulsed_or_step_appliance(
    name: str,
    timestamps: pd.DatetimeIndex,
    cfg: ApplianceSimConfig,
    sampling_seconds: int,
    rng: np.random.Generator,
    mode: str,
    forced_hours: Optional[List[int]] = None,
    n_events: Optional[int] = None,
) -> ApplianceTrace:
    n = len(timestamps)
    power = _standby_baseline(n, cfg, rng)
    states = ["off"] * n
    starts = _pick_event_starts(timestamps, cfg, sampling_seconds, rng, n_events=n_events, forced_hours=forced_hours)

    for s in starts:
        dur_steps = max(2, int(rng.integers(cfg.min_cycle_seconds, cfg.max_cycle_seconds) / sampling_seconds))
        end = min(n, s + dur_steps)
        seg_len = end - s
        if mode == "steady_step":
            w = rng.uniform(*cfg.operating_power_watts)
            power[s:end] = w + rng.normal(0.0, max(1.0, w * 0.01), size=seg_len)
            label = "on"
        elif mode == "induction":
            levels = [400.0, 800.0, 1200.0, 1600.0, 2000.0]
            lvl = float(rng.choice(levels))
            duty = 0.65 if lvl <= 800.0 else 0.90
            mask = rng.random(seg_len) < duty
            vals = np.where(mask, lvl + rng.normal(0.0, 15.0, size=seg_len), rng.uniform(5.0, 25.0, size=seg_len))
            power[s:end] = vals
            label = f"cooking_{int(lvl)}w"
        elif mode == "ceiling_fan":
            speed_watts = float(rng.choice([28.0, 45.0, 62.0, 78.0]))
            power[s:end] = speed_watts + rng.normal(0.0, 1.2, size=seg_len)
            label = f"speed_{int(speed_watts)}w"
        elif mode == "led_lighting":
            groups = int(rng.integers(1, 4))
            group_w = sum(float(rng.choice([9.0, 15.0, 22.0])) for _ in range(groups))
            power[s:end] = group_w + rng.normal(0.0, 0.4, size=seg_len)
            label = f"lights_{groups}_groups"
        elif mode == "television":
            base_w = rng.uniform(*cfg.operating_power_watts)
            power[s:end] = base_w + rng.normal(0.0, 6.0, size=seg_len)
            label = "active_viewing"
        elif mode == "iron":
            w = rng.uniform(*cfg.operating_power_watts)
            # Thermostat cycling every few samples
            cycle = np.array([(i // 3) % 2 == 0 for i in range(seg_len)])
            power[s:end] = np.where(cycle, w + rng.normal(0.0, 6.0, size=seg_len), 0.0)
            label = "thermostat_cycling"
        elif mode == "water_pump":
            w = rng.uniform(*cfg.operating_power_watts)
            spike_n = min(cfg.startup_spike_samples, seg_len)
            power[s : s + spike_n] = w * cfg.startup_spike_multiplier
            if seg_len > spike_n:
                power[s + spike_n : end] = w + rng.normal(0.0, 10.0, size=seg_len - spike_n)
            label = "pumping"
        elif mode == "laptop":
            # Mix of active workload + charging taper
            taper = np.linspace(1.15, 0.70, seg_len)
            w = rng.uniform(*cfg.operating_power_watts)
            power[s:end] = w * taper + rng.normal(0.0, 4.0, size=seg_len)
            label = "active_charging"
        else:
            w = rng.uniform(*cfg.operating_power_watts)
            power[s:end] = w
            label = "on"

        for k in range(s, end):
            states[k] = label

    return ApplianceTrace(name, np.clip(power, 0.0, None), states)


def generate_appliance_trace(
    appliance_name: str,
    timestamps: pd.DatetimeIndex,
    sampling_seconds: int = 6,
    rng: Optional[np.random.Generator] = None,
    forced_hours: Optional[List[int]] = None,
    n_events: Optional[int] = None,
) -> ApplianceTrace:
    """Dispatch behavioral state-machine generation for a canonical appliance."""
    gen = rng if rng is not None else np.random.default_rng(42)
    name = appliance_name.lower().strip()
    cfg = DEFAULT_SIM_CONFIGS.get(name)
    if cfg is None:
        raise ValueError(f"No synthetic behavioral model configured for appliance '{appliance_name}'.")

    special_dispatch: Dict[str, Callable[..., ApplianceTrace]] = {
        "refrigerator": _generate_refrigerator,
        "air_conditioner": _generate_air_conditioner,
        "water_heater": _generate_water_heater,
        "washing_machine": _generate_washing_machine,
    }
    if name in special_dispatch:
        return special_dispatch[name](
            timestamps, cfg, sampling_seconds, gen, forced_hours=forced_hours, n_events=n_events
        )

    mode_map = {
        "electric_kettle": "steady_step",
        "microwave": "steady_step",
        "induction_cooktop": "induction",
        "ceiling_fan": "ceiling_fan",
        "led_lighting": "led_lighting",
        "television": "television",
        "iron": "iron",
        "water_pump": "water_pump",
        "laptop_computer": "laptop",
    }
    return _generate_pulsed_or_step_appliance(
        name,
        timestamps,
        cfg,
        sampling_seconds,
        gen,
        mode=mode_map.get(name, "steady_step"),
        forced_hours=forced_hours,
        n_events=n_events,
    )

"""Realistic synthetic NILM dataset generator for Demonstration Mode."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backend.config import APPLIANCE_KEYS, SAMPLE_DATA_DIR


def generate_demo_household_data(
    days: int = 30,
    freq_minutes: int = 5,
    seed: int = 42,
    end_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """Generate realistic multi-appliance time-series data for Demonstration Mode.

    Returns a DataFrame with columns:
        timestamp, aggregate_power_w, reactive_power_var, voltage_v, current_a,
        and each of the 8 appliance columns in Watts, plus `is_demo` = True.
    """
    rng = np.random.default_rng(seed)
    if end_time is None:
        end_time = datetime.now().replace(second=0, microsecond=0)
    periods = int((days * 24 * 60) / freq_minutes)
    start_time = end_time - timedelta(minutes=freq_minutes * (periods - 1))
    timestamps = pd.date_range(start=start_time, periods=periods, freq=f"{freq_minutes}min")

    minutes_of_day = timestamps.hour * 60 + timestamps.minute
    day_index = (timestamps - timestamps[0]).days
    is_weekend = timestamps.day_of_week >= 5

    # 1. Refrigerator: cyclic compressor (~25 min ON, ~25 min OFF)
    fridge_phase = (minutes_of_day + day_index * 7) % 50
    refrigerator = np.where(fridge_phase < 24, 152.0 + rng.normal(0, 4.0, periods), 5.0)
    refrigerator = np.clip(refrigerator, 0.0, 220.0)

    # 2. Air Conditioner: afternoon (13:00-17:00) & night (22:00-05:30)
    ac_afternoon = (minutes_of_day >= 13 * 60) & (minutes_of_day < 17 * 60)
    ac_night = (minutes_of_day >= 22 * 60) | (minutes_of_day < 5 * 60 + 30)
    ac_active = ac_afternoon | ac_night
    # Inverter modulation wave
    ac_mod = 1150.0 + 320.0 * np.sin(2 * np.pi * minutes_of_day / 180.0) + rng.normal(0, 35.0, periods)
    air_conditioner = np.where(ac_active, np.clip(ac_mod, 450.0, 1650.0), 3.0)

    # 3. Washing Machine: runs 4 days a week around 08:00-08:45
    wm_day = (day_index % 2 == 0) | is_weekend
    wm_window = (minutes_of_day >= 8 * 60) & (minutes_of_day < 8 * 60 + 45) & wm_day
    wm_spin = (minutes_of_day >= 8 * 60 + 30) & (minutes_of_day < 8 * 60 + 45) & wm_day
    washing_machine = np.where(
        wm_spin,
        520.0 + rng.normal(0, 20.0, periods),
        np.where(wm_window, 180.0 + rng.normal(0, 15.0, periods), 2.0),
    )

    # 4. Television: evening 19:00-22:30 (+ weekend afternoon)
    tv_evening = (minutes_of_day >= 19 * 60) & (minutes_of_day < 22 * 60 + 30)
    tv_weekend = is_weekend & (minutes_of_day >= 14 * 60) & (minutes_of_day < 16 * 60 + 30)
    television = np.where(tv_evening | tv_weekend, 115.0 + rng.normal(0, 5.0, periods), 4.0)

    # 5. Lighting: morning 05:30-07:00 and evening 18:00-23:15
    light_morn = (minutes_of_day >= 5 * 60 + 30) & (minutes_of_day < 7 * 60)
    light_eve = (minutes_of_day >= 18 * 60) & (minutes_of_day < 23 * 60 + 15)
    lighting = np.where(
        light_eve,
        155.0 + rng.normal(0, 8.0, periods),
        np.where(light_morn, 95.0 + rng.normal(0, 5.0, periods), 0.0),
    )

    # 6. Microwave: short high-power bursts (breakfast & dinner)
    mw_morn = (minutes_of_day >= 8 * 60 + 15) & (minutes_of_day < 8 * 60 + 25)
    mw_eve = (minutes_of_day >= 20 * 60 + 30) & (minutes_of_day < 20 * 60 + 40)
    microwave = np.where(mw_morn | mw_eve, 1140.0 + rng.normal(0, 18.0, periods), 2.0)

    # 7. Water Heater: morning 06:30-07:00
    wh_morn = (minutes_of_day >= 6 * 60 + 30) & (minutes_of_day < 7 * 60)
    water_heater = np.where(wh_morn, 1980.0 + rng.normal(0, 25.0, periods), 0.0)

    # 8. Other Loads: router/standby + daytime laptop/fan
    daytime = (minutes_of_day >= 9 * 60) & (minutes_of_day < 21 * 60)
    other_loads = np.where(daytime, 145.0 + rng.normal(0, 15.0, periods), 55.0 + rng.normal(0, 6.0, periods))
    other_loads = np.clip(other_loads, 20.0, 350.0)

    appliance_arrays = {
        "refrigerator": np.clip(refrigerator, 0.0, None),
        "air_conditioner": np.clip(air_conditioner, 0.0, None),
        "washing_machine": np.clip(washing_machine, 0.0, None),
        "television": np.clip(television, 0.0, None),
        "lighting": np.clip(lighting, 0.0, None),
        "microwave": np.clip(microwave, 0.0, None),
        "water_heater": np.clip(water_heater, 0.0, None),
        "other_loads": np.clip(other_loads, 0.0, None),
    }

    aggregate_power_w = sum(appliance_arrays.values()) + rng.normal(0, 10.0, periods)
    aggregate_power_w = np.clip(aggregate_power_w, 25.0, None)

    voltage_v = 231.0 + 2.5 * np.sin(2 * np.pi * minutes_of_day / 1440.0) + rng.normal(0, 0.8, periods)
    inductive_w = appliance_arrays["air_conditioner"] + appliance_arrays["refrigerator"] + appliance_arrays["washing_machine"]
    reactive_power_var = inductive_w * 0.32 + rng.normal(0, 5.0, periods)
    reactive_power_var = np.clip(reactive_power_var, 0.0, None)
    apparent_power_va = np.sqrt(aggregate_power_w ** 2 + reactive_power_var ** 2)
    current_a = apparent_power_va / np.clip(voltage_v, 180.0, 260.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "aggregate_power_w": np.round(aggregate_power_w, 2),
            "reactive_power_var": np.round(reactive_power_var, 2),
            "voltage_v": np.round(voltage_v, 2),
            "current_a": np.round(current_a, 3),
        }
    )
    for key in APPLIANCE_KEYS:
        df[key] = np.round(appliance_arrays[key], 2)

    return df


def ensure_sample_csvs() -> dict[str, Path]:
    """Create default sample CSV files in data/sample/ if they do not exist."""
    SAMPLE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    demo_path = SAMPLE_DATA_DIR / "demo_odisha_home.csv"
    redd_path = SAMPLE_DATA_DIR / "redd_sample.csv"

    if not demo_path.exists():
        df = generate_demo_household_data(days=7, freq_minutes=5, seed=42)
        df.to_csv(demo_path, index=False)

    if not redd_path.exists():
        df = generate_demo_household_data(days=2, freq_minutes=5, seed=99)
        redd_df = pd.DataFrame(
            {
                "unix_timestamp": (df["timestamp"].astype("int64") // 10**9),
                "mains": df["aggregate_power_w"],
                "refrigerator": df["refrigerator"],
                "air_conditioner": df["air_conditioner"],
                "washer_dryer": df["washing_machine"],
                "lighting": df["lighting"],
                "microwave": df["microwave"],
            }
        )
        redd_df.to_csv(redd_path, index=False)

    return {"demo_odisha_home": demo_path, "redd_sample": redd_path}

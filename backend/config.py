"""Central configuration and appliance metadata for NEURAWATT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
UPLOADS_DIR = DATA_DIR / "uploads"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "backend" / "models" / "weights"
SETTINGS_FILE = DATA_DIR / "settings.json"

for _dir in (DATA_DIR, SAMPLE_DATA_DIR, UPLOADS_DIR, REPORTS_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

APPLIANCE_CATALOG: Dict[str, Dict[str, Any]] = {
    "refrigerator": {
        "name": "Refrigerator",
        "name_or": "ରେଫ୍ରିଜରେଟର",
        "rated_power_w": 160.0,
        "standby_w": 5.0,
        "active_threshold_w": 25.0,
        "color": "#6C9A8B",
        "icon": "bi-snow",
        "category": "Continuous / Compressor",
    },
    "air_conditioner": {
        "name": "Air Conditioner",
        "name_or": "ଏୟାର କଣ୍ଡିସନର",
        "rated_power_w": 1500.0,
        "standby_w": 3.0,
        "active_threshold_w": 80.0,
        "color": "#5B7A63",
        "icon": "bi-wind",
        "category": "HVAC / Variable Inverter",
    },
    "washing_machine": {
        "name": "Washing Machine",
        "name_or": "ୱାଶିଂ ମେସିନ୍",
        "rated_power_w": 550.0,
        "standby_w": 2.0,
        "active_threshold_w": 30.0,
        "color": "#C2B28F",
        "icon": "bi-droplet-half",
        "category": "Multi-phase Motor",
    },
    "television": {
        "name": "Television",
        "name_or": "ଟେଲିଭିଜନ୍",
        "rated_power_w": 120.0,
        "standby_w": 4.0,
        "active_threshold_w": 15.0,
        "color": "#F0B78D",
        "icon": "bi-tv",
        "category": "Entertainment",
    },
    "lighting": {
        "name": "Lighting",
        "name_or": "ଆଲୋକୀକରଣ",
        "rated_power_w": 180.0,
        "standby_w": 0.0,
        "active_threshold_w": 10.0,
        "color": "#E6D6AE",
        "icon": "bi-lightbulb",
        "category": "Steady Resistive / LED",
    },
    "microwave": {
        "name": "Microwave",
        "name_or": "ମାଇକ୍ରୋୱେଭ୍",
        "rated_power_w": 1150.0,
        "standby_w": 2.0,
        "active_threshold_w": 50.0,
        "color": "#E89D6B",
        "icon": "bi-lightning-charge",
        "category": "High-Power Transient",
    },
    "water_heater": {
        "name": "Water Heater",
        "name_or": "ୱାଟର ହିଟର",
        "rated_power_w": 2000.0,
        "standby_w": 0.0,
        "active_threshold_w": 100.0,
        "color": "#DC8B81",
        "icon": "bi-thermometer-sun",
        "category": "Resistive Heating",
    },
    "other_loads": {
        "name": "Other Loads",
        "name_or": "ଅନ୍ୟାନ୍ୟ ଲୋଡ୍",
        "rated_power_w": 220.0,
        "standby_w": 15.0,
        "active_threshold_w": 20.0,
        "color": "#525B56",
        "icon": "bi-plug",
        "category": "Background / Misc",
    },
}

APPLIANCE_KEYS = list(APPLIANCE_CATALOG.keys())

DEFAULT_SETTINGS: Dict[str, Any] = {
    "household_name": "Bhubaneswar Smart Home #01",
    "tariff_inr_per_kwh": 5.80,
    "currency": "INR",
    "currency_symbol": "₹",
    "power_unit": "W",
    "refresh_interval_ms": 2000,
    "language": "en",
    "notifications_enabled": True,
    "high_load_threshold_w": 3500.0,
    "active_dataset": "demo_odisha_home",
    "window_size": 59,
    "normalization": "zscore",
    "model_backend": "demo",
}


def load_settings() -> Dict[str, Any]:
    """Load persisted settings from disk, falling back to defaults."""
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            with SETTINGS_FILE.open("r", encoding="utf-8") as fh:
                stored = json.load(fh)
            if isinstance(stored, dict):
                settings.update(stored)
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def save_settings(new_settings: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and persist settings to disk."""
    current = load_settings()
    current.update(new_settings)
    current["tariff_inr_per_kwh"] = max(0.5, float(current.get("tariff_inr_per_kwh", 5.8)))
    current["refresh_interval_ms"] = max(500, int(current.get("refresh_interval_ms", 2000)))
    current["high_load_threshold_w"] = max(500.0, float(current.get("high_load_threshold_w", 3500.0)))
    current["window_size"] = int(current.get("window_size", 59))
    if current.get("language") not in ("en", "or"):
        current["language"] = "en"
    if current.get("power_unit") not in ("W", "kW"):
        current["power_unit"] = "W"
    if current.get("normalization") not in ("minmax", "zscore"):
        current["normalization"] = "zscore"

    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SETTINGS_FILE.open("w", encoding="utf-8") as fh:
        json.dump(current, fh, indent=2, ensure_ascii=False)
    return current

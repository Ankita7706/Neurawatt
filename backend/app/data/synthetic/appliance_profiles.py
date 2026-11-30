"""Configurable synthetic appliance behavioral parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class ApplianceSimConfig:
    """Parameters governing synthetic power trace generation for one appliance."""

    canonical_name: str
    operating_power_watts: Tuple[float, float]
    standby_power_watts: Tuple[float, float] = (0.0, 1.0)
    startup_spike_multiplier: float = 1.0
    startup_spike_samples: int = 2
    min_cycle_seconds: int = 120
    max_cycle_seconds: int = 1800
    preferred_hours: List[int] = field(default_factory=lambda: list(range(6, 23)))
    daily_activations: Tuple[int, int] = (1, 4)


DEFAULT_SIM_CONFIGS: Dict[str, ApplianceSimConfig] = {
    "refrigerator": ApplianceSimConfig(
        canonical_name="refrigerator",
        operating_power_watts=(105.0, 185.0),
        standby_power_watts=(2.0, 6.0),
        startup_spike_multiplier=2.3,
        startup_spike_samples=2,
        min_cycle_seconds=900,
        max_cycle_seconds=2400,
        preferred_hours=list(range(0, 24)),
        daily_activations=(12, 20),
    ),
    "air_conditioner": ApplianceSimConfig(
        canonical_name="air_conditioner",
        operating_power_watts=(750.0, 1650.0),
        standby_power_watts=(1.5, 5.0),
        startup_spike_multiplier=1.55,
        startup_spike_samples=3,
        min_cycle_seconds=3600,
        max_cycle_seconds=18000,
        preferred_hours=[12, 13, 14, 15, 16, 17, 21, 22, 23, 0, 1, 2, 3],
        daily_activations=(1, 3),
    ),
    "water_heater": ApplianceSimConfig(
        canonical_name="water_heater",
        operating_power_watts=(1900.0, 2600.0),
        standby_power_watts=(0.0, 1.0),
        min_cycle_seconds=600,
        max_cycle_seconds=1800,
        preferred_hours=[6, 7, 8, 9, 19, 20, 21],
        daily_activations=(1, 3),
    ),
    "washing_machine": ApplianceSimConfig(
        canonical_name="washing_machine",
        operating_power_watts=(180.0, 1850.0),
        standby_power_watts=(1.0, 3.0),
        min_cycle_seconds=2100,
        max_cycle_seconds=4500,
        preferred_hours=[7, 8, 9, 10, 11, 17, 18],
        daily_activations=(1, 2),
    ),
    "electric_kettle": ApplianceSimConfig(
        canonical_name="electric_kettle",
        operating_power_watts=(1400.0, 2100.0),
        standby_power_watts=(0.0, 0.2),
        min_cycle_seconds=120,
        max_cycle_seconds=360,
        preferred_hours=[6, 7, 8, 16, 17, 20, 21],
        daily_activations=(2, 5),
    ),
    "induction_cooktop": ApplianceSimConfig(
        canonical_name="induction_cooktop",
        operating_power_watts=(600.0, 2000.0),
        standby_power_watts=(1.0, 3.0),
        min_cycle_seconds=600,
        max_cycle_seconds=2400,
        preferred_hours=[7, 8, 12, 13, 19, 20, 21],
        daily_activations=(2, 4),
    ),
    "ceiling_fan": ApplianceSimConfig(
        canonical_name="ceiling_fan",
        operating_power_watts=(32.0, 78.0),
        standby_power_watts=(0.0, 0.5),
        min_cycle_seconds=3600,
        max_cycle_seconds=28800,
        preferred_hours=list(range(0, 24)),
        daily_activations=(2, 4),
    ),
    "led_lighting": ApplianceSimConfig(
        canonical_name="led_lighting",
        operating_power_watts=(9.0, 75.0),
        standby_power_watts=(0.0, 0.2),
        min_cycle_seconds=1800,
        max_cycle_seconds=14400,
        preferred_hours=[5, 6, 18, 19, 20, 21, 22, 23],
        daily_activations=(2, 5),
    ),
    "television": ApplianceSimConfig(
        canonical_name="television",
        operating_power_watts=(65.0, 145.0),
        standby_power_watts=(1.0, 3.5),
        min_cycle_seconds=1800,
        max_cycle_seconds=10800,
        preferred_hours=[18, 19, 20, 21, 22, 23],
        daily_activations=(1, 3),
    ),
    "microwave": ApplianceSimConfig(
        canonical_name="microwave",
        operating_power_watts=(950.0, 1400.0),
        standby_power_watts=(1.0, 3.0),
        min_cycle_seconds=60,
        max_cycle_seconds=420,
        preferred_hours=[7, 8, 12, 13, 19, 20, 21],
        daily_activations=(1, 4),
    ),
    "iron": ApplianceSimConfig(
        canonical_name="iron",
        operating_power_watts=(1100.0, 1750.0),
        standby_power_watts=(0.0, 0.2),
        min_cycle_seconds=600,
        max_cycle_seconds=1800,
        preferred_hours=[7, 8, 9, 18, 19],
        daily_activations=(1, 2),
    ),
    "water_pump": ApplianceSimConfig(
        canonical_name="water_pump",
        operating_power_watts=(500.0, 950.0),
        standby_power_watts=(0.0, 0.5),
        startup_spike_multiplier=2.5,
        startup_spike_samples=2,
        min_cycle_seconds=600,
        max_cycle_seconds=2100,
        preferred_hours=[6, 7, 8, 17, 18, 19],
        daily_activations=(1, 3),
    ),
    "laptop_computer": ApplianceSimConfig(
        canonical_name="laptop_computer",
        operating_power_watts=(28.0, 95.0),
        standby_power_watts=(0.5, 3.0),
        min_cycle_seconds=1800,
        max_cycle_seconds=18000,
        preferred_hours=list(range(8, 23)),
        daily_activations=(1, 3),
    ),
}

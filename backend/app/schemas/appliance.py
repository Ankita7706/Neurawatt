"""Configurable Appliance Taxonomy and Registry for NEURAWATT."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class OperationalModality(str, Enum):
    STEADY_RESISTIVE = "steady_resistive"
    SWITCHED_INDUCTIVE = "switched_inductive"
    COMPRESSOR_BASED = "compressor_based"
    VARIABLE_FREQUENCY_INVERTER = "variable_frequency_inverter"
    MULTI_STAGE_CYCLE = "multi_stage_cycle"
    INTERMITTENT = "intermittent"
    STANDBY = "standby"
    VARIABLE_POWER_ELECTRONIC = "variable_power_electronic"


class ApplianceDefinition(BaseModel):
    """Schema describing a single appliance class in the NEURAWATT taxonomy."""

    appliance_id: str
    canonical_name: str
    display_name: str
    category: str
    rated_power_range_watts: Tuple[float, float]
    typical_operating_power_range: Tuple[float, float]
    standby_power_range: Tuple[float, float]
    operational_type: OperationalModality
    typical_cycle_duration: str
    duty_cycle_characteristics: str
    supported_model_outputs: List[str] = Field(default_factory=lambda: ["power_watts", "on_off_state"])
    description: str
    configuration: Dict[str, Any] = Field(default_factory=dict)


DEFAULT_APPLIANCE_TAXONOMY: List[ApplianceDefinition] = [
    ApplianceDefinition(
        appliance_id="app_refrigerator",
        canonical_name="refrigerator",
        display_name="Refrigerator",
        category="cooling_cold_storage",
        rated_power_range_watts=(80.0, 350.0),
        typical_operating_power_range=(90.0, 220.0),
        standby_power_range=(1.0, 8.0),
        operational_type=OperationalModality.COMPRESSOR_BASED,
        typical_cycle_duration="15-45 min ON / 25-60 min OFF",
        duty_cycle_characteristics="Periodic compressor cycling with startup inrush spike and optional defrost heater.",
        description="Continuous cold-storage appliance with compressor startup transients and periodic cooling cycles.",
        configuration={"startup_spike_multiplier": 2.4, "defrost_power_watts": 320.0},
    ),
    ApplianceDefinition(
        appliance_id="app_air_conditioner",
        canonical_name="air_conditioner",
        display_name="Air Conditioner",
        category="hvac_cooling",
        rated_power_range_watts=(700.0, 2500.0),
        typical_operating_power_range=(600.0, 1850.0),
        standby_power_range=(1.0, 10.0),
        operational_type=OperationalModality.VARIABLE_FREQUENCY_INVERTER,
        typical_cycle_duration="1-8 hours",
        duty_cycle_characteristics="Startup ramp followed by compressor modulation or cycling.",
        description="High-power residential cooling load supporting both fixed-speed and inverter modulation.",
        configuration={"startup_spike_multiplier": 1.6, "inverter_modulation": True},
    ),
    ApplianceDefinition(
        appliance_id="app_water_heater",
        canonical_name="water_heater",
        display_name="Water Heater / Geyser",
        category="thermal_heating",
        rated_power_range_watts=(1500.0, 3500.0),
        typical_operating_power_range=(1800.0, 3000.0),
        standby_power_range=(0.0, 2.0),
        operational_type=OperationalModality.STEADY_RESISTIVE,
        typical_cycle_duration="10-35 min",
        duty_cycle_characteristics="High-power resistive heating until thermostat cutoff with optional reheating.",
        description="Storage or instant electric geyser with high steady resistive draw.",
        configuration={"reheat_probability": 0.25},
    ),
    ApplianceDefinition(
        appliance_id="app_washing_machine",
        canonical_name="washing_machine",
        display_name="Washing Machine",
        category="laundry",
        rated_power_range_watts=(300.0, 2200.0),
        typical_operating_power_range=(150.0, 2000.0),
        standby_power_range=(0.5, 5.0),
        operational_type=OperationalModality.MULTI_STAGE_CYCLE,
        typical_cycle_duration="35-90 min",
        duty_cycle_characteristics="Multi-stage state machine: fill, wash agitation, optional heat, rinse, high-speed spin.",
        description="Sequential multi-stage motor and optional heating load.",
        configuration={"stages": ["idle", "fill", "wash", "heat", "rinse", "spin", "complete"]},
    ),
    ApplianceDefinition(
        appliance_id="app_electric_kettle",
        canonical_name="electric_kettle",
        display_name="Electric Kettle",
        category="kitchen_heating",
        rated_power_range_watts=(1000.0, 2400.0),
        typical_operating_power_range=(1200.0, 2200.0),
        standby_power_range=(0.0, 0.5),
        operational_type=OperationalModality.STEADY_RESISTIVE,
        typical_cycle_duration="2-6 min",
        duty_cycle_characteristics="Short high-power step pulse with automatic boil shutoff.",
        description="Short-duration high-power resistive kitchen appliance.",
        configuration={},
    ),
    ApplianceDefinition(
        appliance_id="app_induction_cooktop",
        canonical_name="induction_cooktop",
        display_name="Induction Cooktop",
        category="kitchen_cooking",
        rated_power_range_watts=(400.0, 2200.0),
        typical_operating_power_range=(500.0, 2000.0),
        standby_power_range=(1.0, 4.0),
        operational_type=OperationalModality.INTERMITTENT,
        typical_cycle_duration="10-45 min",
        duty_cycle_characteristics="Stepped power levels with rapid PWM/intermittent pulsing at lower settings.",
        description="Variable-level electromagnetic cooking appliance with intermittent duty cycling.",
        configuration={"power_levels_watts": [400, 800, 1200, 1600, 2000]},
    ),
    ApplianceDefinition(
        appliance_id="app_ceiling_fan",
        canonical_name="ceiling_fan",
        display_name="Ceiling Fan",
        category="air_circulation",
        rated_power_range_watts=(25.0, 90.0),
        typical_operating_power_range=(30.0, 80.0),
        standby_power_range=(0.0, 1.0),
        operational_type=OperationalModality.SWITCHED_INDUCTIVE,
        typical_operating_duration="1-12 hours",
        typical_cycle_duration="1-12 hours",
        duty_cycle_characteristics="Discrete speed levels with long steady operating durations.",
        description="Low-power inductive motor load common in residential households.",
        configuration={"speed_levels_watts": [28.0, 45.0, 62.0, 78.0]},
    ),
    ApplianceDefinition(
        appliance_id="app_led_lighting",
        canonical_name="led_lighting",
        display_name="LED Lighting",
        category="lighting",
        rated_power_range_watts=(5.0, 120.0),
        typical_operating_power_range=(7.0, 90.0),
        standby_power_range=(0.0, 0.5),
        operational_type=OperationalModality.VARIABLE_POWER_ELECTRONIC,
        typical_cycle_duration="30 min - 6 hours",
        duty_cycle_characteristics="Combined room lighting groups switching on during morning and evening hours.",
        description="Aggregated or grouped low-power residential LED lighting circuits.",
        configuration={"max_groups": 4, "per_group_watts": [9.0, 15.0, 20.0]},
    ),
    ApplianceDefinition(
        appliance_id="app_television",
        canonical_name="television",
        display_name="Television",
        category="entertainment",
        rated_power_range_watts=(40.0, 220.0),
        typical_operating_power_range=(55.0, 160.0),
        standby_power_range=(0.5, 4.0),
        operational_type=OperationalModality.VARIABLE_POWER_ELECTRONIC,
        typical_cycle_duration="30 min - 4 hours",
        duty_cycle_characteristics="Active viewing with subtle scene-brightness power variations and standby draw.",
        description="Electronic entertainment load with standby and variable active power.",
        configuration={},
    ),
    ApplianceDefinition(
        appliance_id="app_microwave",
        canonical_name="microwave",
        display_name="Microwave",
        category="kitchen_heating",
        rated_power_range_watts=(700.0, 1600.0),
        typical_operating_power_range=(900.0, 1450.0),
        standby_power_range=(1.0, 4.0),
        operational_type=OperationalModality.INTERMITTENT,
        typical_cycle_duration="1-8 min",
        duty_cycle_characteristics="Short high-power magnetron bursts with optional duty-cycle modulation.",
        description="Short-duration high-power kitchen appliance.",
        configuration={},
    ),
    ApplianceDefinition(
        appliance_id="app_iron",
        canonical_name="iron",
        display_name="Electric Iron",
        category="laundry",
        rated_power_range_watts=(800.0, 2200.0),
        typical_operating_power_range=(1000.0, 1800.0),
        standby_power_range=(0.0, 0.5),
        operational_type=OperationalModality.INTERMITTENT,
        typical_cycle_duration="10-30 min",
        duty_cycle_characteristics="Thermostat-driven ON/OFF square-wave heating pulses.",
        description="Thermostatically controlled resistive pressing iron.",
        configuration={},
    ),
    ApplianceDefinition(
        appliance_id="app_water_pump",
        canonical_name="water_pump",
        display_name="Water Pump",
        category="utilities",
        rated_power_range_watts=(370.0, 1500.0),
        typical_operating_power_range=(450.0, 1100.0),
        standby_power_range=(0.0, 1.0),
        operational_type=OperationalModality.SWITCHED_INDUCTIVE,
        typical_cycle_duration="10-40 min",
        duty_cycle_characteristics="Pronounced motor startup surge followed by steady pumping load.",
        description="Residential overhead-tank or borewell water pump motor.",
        configuration={"startup_spike_multiplier": 2.6},
    ),
    ApplianceDefinition(
        appliance_id="app_laptop_computer",
        canonical_name="laptop_computer",
        display_name="Laptop / Computer",
        category="computing",
        rated_power_range_watts=(15.0, 180.0),
        typical_operating_power_range=(25.0, 110.0),
        standby_power_range=(0.5, 5.0),
        operational_type=OperationalModality.VARIABLE_POWER_ELECTRONIC,
        typical_cycle_duration="30 min - 8 hours",
        duty_cycle_characteristics="Idle, active workload spikes, and battery charging taper.",
        description="Variable electronic computing and battery-charging load.",
        configuration={},
    ),
    ApplianceDefinition(
        appliance_id="app_other",
        canonical_name="other",
        display_name="Other / Unknown",
        category="unclassified",
        rated_power_range_watts=(0.0, 3500.0),
        typical_operating_power_range=(10.0, 500.0),
        standby_power_range=(0.0, 5.0),
        operational_type=OperationalModality.VARIABLE_POWER_ELECTRONIC,
        typical_cycle_duration="variable",
        duty_cycle_characteristics="Residual or uncategorized household electrical loads.",
        description="Catch-all category for unmapped or residual household loads.",
        configuration={},
    ),
]


class ApplianceRegistry:
    """In-memory and extensible registry for NEURAWATT appliance definitions."""

    def __init__(self, definitions: Optional[List[ApplianceDefinition]] = None) -> None:
        items = definitions if definitions is not None else DEFAULT_APPLIANCE_TAXONOMY
        self._by_name: Dict[str, ApplianceDefinition] = {d.canonical_name: d for d in items}

    def list_all(self) -> List[ApplianceDefinition]:
        return list(self._by_name.values())

    def get(self, canonical_name: str) -> Optional[ApplianceDefinition]:
        return self._by_name.get(canonical_name.lower().strip())

    def register(self, definition: ApplianceDefinition) -> None:
        self._by_name[definition.canonical_name.lower().strip()] = definition

    def canonical_names(self) -> List[str]:
        return list(self._by_name.keys())


def get_appliance_registry() -> ApplianceRegistry:
    """Return a configured ApplianceRegistry instance."""
    return ApplianceRegistry()

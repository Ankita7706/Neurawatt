"""Rule-based and consumption-derived energy insights engine."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.analytics.energy_analytics import compute_appliance_breakdown, compute_overview_kpis
from backend.config import APPLIANCE_CATALOG


def generate_insights(
    df: pd.DataFrame,
    tariff_inr_per_kwh: float,
    high_load_threshold_w: float = 3500.0,
    is_demo: bool = True,
    lang: str = "en",
) -> Dict[str, Any]:
    """Generate actionable insights strictly from observed consumption data.

    Clearly distinguishes Rule-Based Analytics from ML-generated patterns.
    """
    if df.empty:
        return {"insights": [], "recommendations": [], "potential_monthly_savings_inr": 0.0}

    kpis = compute_overview_kpis(df, tariff_inr_per_kwh, lang=lang)
    breakdown = compute_appliance_breakdown(df, tariff_inr_per_kwh, lang=lang)
    sorted_apps = sorted(breakdown, key=lambda x: x["daily_kwh"], reverse=True)

    insights: List[Dict[str, str]] = []
    recommendations: List[Dict[str, Any]] = []
    origin_tag = "Rule-Based Analytics (Demo Data)" if is_demo else "Rule-Based Analytics (Model Output)"

    # 1. Top consuming appliance
    if sorted_apps:
        top = sorted_apps[0]
        insights.append(
            {
                "title": f"{top['name']} is the highest-consuming appliance",
                "detail": (
                    f"Accounted for {top['daily_kwh']:.2f} kWh ({top['share_pct']:.1f}% of today's usage), "
                    f"costing an estimated ₹{top['daily_cost_inr']:.2f}/day."
                ),
                "severity": "info",
                "source": origin_tag,
            }
        )

    # 2. Continuous background load (e.g. Refrigerator)
    fridge = next((a for a in breakdown if a["key"] == "refrigerator"), None)
    if fridge and fridge["daily_kwh"] > 0:
        insights.append(
            {
                "title": f"{fridge['name']} shows continuous cyclic background load",
                "detail": (
                    f"Consumed {fridge['daily_kwh']:.2f} kWh over the last 24h "
                    f"(~{fridge['share_pct']:.1f}% of daily energy) from compressor cycling."
                ),
                "severity": "success",
                "source": origin_tag,
            }
        )

    # 3. Day-over-day comparison
    delta = kpis["prev_day_delta_pct"]
    if abs(delta) >= 2.0:
        direction = "increased" if delta > 0 else "decreased"
        insights.append(
            {
                "title": f"Daily consumption {direction} by {abs(delta):.1f}% vs. previous day",
                "detail": (
                    f"Today's usage is {kpis['today_energy_kwh']:.2f} kWh compared to "
                    f"{kpis['prev_day_energy_kwh']:.2f} kWh in the prior 24-hour window."
                ),
                "severity": "warning" if delta > 10.0 else "info",
                "source": origin_tag,
            }
        )

    # 4. Peak load period & unusual spike detection
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    agg = work["aggregate_power_w"].to_numpy(dtype=float)
    mean_w = float(np.mean(agg))
    std_w = float(np.std(agg))
    spike_cutoff = max(high_load_threshold_w, mean_w + 2.5 * std_w)
    spikes = work[work["aggregate_power_w"] > spike_cutoff]

    insights.append(
        {
            "title": f"Peak demand window observed at {kpis['peak_period']}",
            "detail": f"Hourly average peaked at {kpis['peak_power_w']:.0f} W.",
            "severity": "info",
            "source": origin_tag,
        }
    )

    if not spikes.empty:
        max_row = spikes.loc[spikes["aggregate_power_w"].idxmax()]
        insights.append(
            {
                "title": f"High-load spike detected ({max_row['aggregate_power_w']:.0f} W)",
                "detail": (
                    f"{len(spikes)} readings exceeded {spike_cutoff:.0f} W; "
                    f"highest occurred on {max_row['timestamp'].strftime('%b %d at %I:%M %p')}."
                ),
                "severity": "danger",
                "source": origin_tag,
            }
        )

    # 5. Actionable recommendations with transparent savings math
    total_savings = 0.0
    ac = next((a for a in breakdown if a["key"] == "air_conditioner"), None)
    if ac and ac["monthly_kwh"] > 30.0:
        # 12% savings by raising thermostat 1-2°C / timer optimization
        save_kwh = ac["monthly_kwh"] * 0.12
        save_inr = save_kwh * tariff_inr_per_kwh
        total_savings += save_inr
        recommendations.append(
            {
                "appliance": ac["name"],
                "action": "Set Air Conditioner to 25°C and enable sleep timer at night",
                "estimated_savings_kwh": round(save_kwh, 1),
                "estimated_savings_inr": round(save_inr, 2),
                "basis": "12% reduction on measured AC monthly usage",
            }
        )

    wh = next((a for a in breakdown if a["key"] == "water_heater"), None)
    if wh and wh["monthly_kwh"] > 10.0:
        save_kwh = wh["monthly_kwh"] * 0.15
        save_inr = save_kwh * tariff_inr_per_kwh
        total_savings += save_inr
        recommendations.append(
            {
                "appliance": wh["name"],
                "action": "Switch off Water Heater immediately after morning heating cycle",
                "estimated_savings_kwh": round(save_kwh, 1),
                "estimated_savings_inr": round(save_inr, 2),
                "basis": "15% reduction on measured Water Heater usage",
            }
        )

    other = next((a for a in breakdown if a["key"] == "other_loads"), None)
    if other and other["monthly_kwh"] > 15.0:
        save_kwh = other["monthly_kwh"] * 0.20
        save_inr = save_kwh * tariff_inr_per_kwh
        total_savings += save_inr
        recommendations.append(
            {
                "appliance": other["name"],
                "action": "Eliminate overnight phantom/standby loads using smart power strips",
                "estimated_savings_kwh": round(save_kwh, 1),
                "estimated_savings_inr": round(save_inr, 2),
                "basis": "20% reduction on measured standby/misc load",
            }
        )

    return {
        "insights": insights,
        "recommendations": recommendations,
        "potential_monthly_savings_inr": round(total_savings, 2),
    }

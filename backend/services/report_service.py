"""CSV and PDF energy report generation service."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.analytics.energy_analytics import compute_appliance_breakdown, compute_overview_kpis
from backend.config import REPORTS_DIR


def _filter_period(df: pd.DataFrame, report_type: str) -> pd.DataFrame:
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp")
    if work.empty:
        return work
    end_ts = work["timestamp"].iloc[-1]
    if report_type == "daily":
        return work[work["timestamp"] > end_ts - pd.Timedelta(hours=24)]
    if report_type == "weekly":
        return work[work["timestamp"] > end_ts - pd.Timedelta(days=7)]
    return work


def generate_report_csv(
    df: pd.DataFrame,
    report_type: Literal["daily", "weekly", "monthly", "appliance", "cost"],
    tariff_inr_per_kwh: float,
    household_name: str,
    is_demo: bool = True,
) -> bytes:
    """Generate a CSV report and save a copy in reports/."""
    filtered = _filter_period(df, report_type)
    breakdown = compute_appliance_breakdown(filtered, tariff_inr_per_kwh)
    report_df = pd.DataFrame(breakdown)[
        ["name_en", "category", "current_power_w", "daily_kwh", "weekly_kwh", "monthly_kwh", "share_pct", "daily_cost_inr", "monthly_cost_inr"]
    ]
    report_df.insert(0, "household", household_name)
    report_df.insert(1, "report_type", report_type)
    report_df.insert(2, "data_mode", "DEMONSTRATION DATA" if is_demo else "MODEL INFERENCE")

    filename = f"neurawatt_{report_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    out_path = REPORTS_DIR / filename
    report_df.to_csv(out_path, index=False)
    return report_df.to_csv(index=False).encode("utf-8")


def generate_report_pdf(
    df: pd.DataFrame,
    report_type: Literal["daily", "weekly", "monthly", "appliance", "cost"],
    tariff_inr_per_kwh: float,
    household_name: str,
    is_demo: bool = True,
) -> bytes:
    """Generate a formatted PDF energy report using ReportLab."""
    filtered = _filter_period(df, report_type)
    kpis = compute_overview_kpis(filtered, tariff_inr_per_kwh)
    breakdown = compute_appliance_breakdown(filtered, tariff_inr_per_kwh)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm)
    styles = getSampleStyleSheet()
    elements = []

    title_map = {
        "daily": "Daily Household Energy Report",
        "weekly": "Weekly Energy Consumption Report",
        "monthly": "Monthly Energy Consumption Report",
        "appliance": "Appliance-Wise Consumption Report",
        "cost": "Estimated Electricity Cost Report",
    }

    elements.append(Paragraph(f"NEURAWATT — {title_map.get(report_type, 'Energy Report')}", styles["Title"]))
    elements.append(Spacer(1, 4 * mm))

    mode_text = "DEMONSTRATION DATA (Synthetic / No Trained Model Loaded)" if is_demo else "AI Model Inference Output"
    ts_start = pd.to_datetime(filtered["timestamp"]).min().strftime("%Y-%m-%d %H:%M") if not filtered.empty else "N/A"
    ts_end = pd.to_datetime(filtered["timestamp"]).max().strftime("%Y-%m-%d %H:%M") if not filtered.empty else "N/A"

    meta_lines = [
        f"<b>Household:</b> {household_name}",
        f"<b>Reporting Period:</b> {ts_start} to {ts_end}",
        f"<b>Configured Tariff:</b> INR {tariff_inr_per_kwh:.2f} / kWh",
        f"<b>Data Source:</b> {mode_text}",
        f"<b>Generated At:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    for line in meta_lines:
        elements.append(Paragraph(line, styles["Normal"]))
    elements.append(Spacer(1, 5 * mm))

    summary_data = [
        ["Metric", "Value"],
        ["Current Aggregate Power", f"{kpis['current_power_w']:.1f} W"],
        ["24h Energy Consumption", f"{kpis['today_energy_kwh']:.2f} kWh"],
        ["24h Estimated Cost", f"INR {kpis['today_cost_inr']:.2f}"],
        ["Projected Monthly Energy", f"{kpis['est_monthly_kwh']:.1f} kWh"],
        ["Projected Monthly Bill (Estimate)", f"INR {kpis['est_monthly_bill_inr']:.2f}"],
        ["Peak Demand Period", f"{kpis['peak_period']} ({kpis['peak_power_w']:.0f} W)"],
    ]
    sum_table = Table(summary_data, colWidths=[90 * mm, 80 * mm])
    sum_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(sum_table)
    elements.append(Spacer(1, 6 * mm))

    app_rows = [["Appliance", "Daily (kWh)", "Monthly (kWh)", "Share (%)", "Est. Monthly Cost (INR)"]]
    for item in breakdown:
        app_rows.append(
            [
                item["name_en"],
                f"{item['daily_kwh']:.2f}",
                f"{item['monthly_kwh']:.1f}",
                f"{item['share_pct']:.1f}%",
                f"INR {item['monthly_cost_inr']:.2f}",
            ]
        )
    app_table = Table(app_rows, colWidths=[50 * mm, 28 * mm, 32 * mm, 25 * mm, 35 * mm])
    app_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16A34A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(app_table)
    elements.append(Spacer(1, 5 * mm))
    elements.append(
        Paragraph(
            "<i>Disclaimer: Cost figures are estimates based on user-configured tariff rates and are not an official utility electricity bill.</i>",
            styles["Normal"],
        )
    )

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    filename = f"neurawatt_{report_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    (REPORTS_DIR / filename).write_bytes(pdf_bytes)
    return pdf_bytes

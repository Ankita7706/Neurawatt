"""Appliance Analytics page for NEURAWATT."""

from __future__ import annotations

from typing import List

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from backend.analytics.energy_analytics import compute_appliance_breakdown
from backend.config import APPLIANCE_CATALOG, APPLIANCE_KEYS, load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import base_plotly_layout, demo_mode_banner


def render_appliance_analytics() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    tariff = settings["tariff_inr_per_kwh"]
    res = data_service.get_active_result()
    breakdown = compute_appliance_breakdown(res.predictions_df, tariff, lang=lang)

    options = [{"label": APPLIANCE_CATALOG[k]["name"], "value": k} for k in APPLIANCE_KEYS]

    table_rows = [
        html.Tr(
            [
                html.Td(
                    html.Div(
                        className="d-flex align-items-center gap-2",
                        children=[
                            html.I(className=f"bi {a['icon']}", style={"color": a["color"]}),
                            html.Span(a["name"], className="fw-semibold"),
                        ],
                    )
                ),
                html.Td(f"{a['current_power_w']:.1f} W"),
                html.Td(f"{a['daily_kwh']:.2f} kWh"),
                html.Td(f"{a['weekly_kwh']:.2f} kWh"),
                html.Td(f"{a['monthly_kwh']:.1f} kWh"),
                html.Td(f"{a['share_pct']:.1f}%"),
                html.Td(f"₹{a['monthly_cost_inr']:,.2f}"),
            ]
        )
        for a in breakdown
    ]

    return html.Div(
        [
            demo_mode_banner(res.is_demo, lang),
            html.Div(
                className="nw-card mb-4",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center flex-wrap gap-3 mb-3",
                        children=[
                            html.H5(t("appliances_title", lang), className="mb-0 fw-semibold"),
                            html.Div(
                                style={"minWidth": "320px", "maxWidth": "560px", "flex": "1"},
                                children=dcc.Dropdown(
                                    id="appliance-compare-select",
                                    options=options,
                                    value=["air_conditioner", "refrigerator", "water_heater", "lighting"],
                                    multi=True,
                                    placeholder="Select appliances to compare...",
                                ),
                            ),
                        ],
                    ),
                    dbc.Row(
                        className="g-3",
                        children=[
                            dbc.Col(xs=12, lg=6, children=dcc.Graph(id="appliance-comparison-bar", config={"displayModeBar": False})),
                            dbc.Col(xs=12, lg=6, children=dcc.Graph(id="appliance-trend-line", config={"displayModeBar": False})),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="nw-card",
                children=[
                    html.H6("Detailed Appliance Breakdown & Estimated Cost", className="fw-semibold mb-3"),
                    dbc.Table(
                        [
                            html.Thead(
                                html.Tr(
                                    [
                                        html.Th("Appliance"),
                                        html.Th("Current Power"),
                                        html.Th("Daily (kWh)"),
                                        html.Th("Weekly (kWh)"),
                                        html.Th("Monthly Est. (kWh)"),
                                        html.Th("Share"),
                                        html.Th("Est. Monthly Cost"),
                                    ]
                                )
                            ),
                            html.Tbody(table_rows),
                        ],
                        hover=True,
                        responsive=True,
                        className="mb-2",
                    ),
                    html.Small(t("estimate_disclaimer", lang), className="text-muted"),
                ],
            ),
        ]
    )


@callback(
    Output("appliance-comparison-bar", "figure"),
    Output("appliance-trend-line", "figure"),
    Input("appliance-compare-select", "value"),
)
def update_appliance_charts(selected: List[str]):
    selected_keys = selected or ["air_conditioner", "refrigerator"]
    settings = load_settings()
    res = data_service.get_active_result()
    df = res.predictions_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    breakdown = compute_appliance_breakdown(df, settings["tariff_inr_per_kwh"], settings["language"])
    filtered_b = [b for b in breakdown if b["key"] in selected_keys]

    bar_fig = go.Figure(
        data=[
            go.Bar(
                x=[b["name"] for b in filtered_b],
                y=[b["daily_kwh"] for b in filtered_b],
                name="Daily kWh",
                marker_color=[b["color"] for b in filtered_b],
                text=[f"{b['daily_kwh']:.2f} kWh" for b in filtered_b],
                textposition="auto",
            )
        ]
    )
    bar_layout = base_plotly_layout("Daily Energy Comparison (kWh)", height=320)
    bar_layout["yaxis"]["title"] = "Energy (kWh)"
    bar_fig.update_layout(**bar_layout)

    # Last 24h trend
    cutoff = df["timestamp"].max() - pd.Timedelta(hours=24)
    recent = df[df["timestamp"] >= cutoff]
    line_fig = go.Figure()
    for key in selected_keys:
        if key in recent.columns:
            meta = APPLIANCE_CATALOG[key]
            line_fig.add_trace(
                go.Scatter(
                    x=recent["timestamp"],
                    y=recent[key],
                    mode="lines",
                    name=meta["name"],
                    line={"color": meta["color"], "width": 2},
                )
            )
    line_layout = base_plotly_layout("24-Hour Power Profile (W)", height=320)
    line_layout["yaxis"]["title"] = "Power (W)"
    line_fig.update_layout(**line_layout)

    return bar_fig, line_fig

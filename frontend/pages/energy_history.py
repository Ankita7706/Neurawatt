"""Energy History page for NEURAWATT."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from backend.analytics.energy_analytics import compute_historical_aggregations
from backend.config import APPLIANCE_CATALOG, APPLIANCE_KEYS, load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import base_plotly_layout, demo_mode_banner


def render_energy_history() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    res = data_service.get_active_result()
    df = res.predictions_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()

    return html.Div(
        [
            demo_mode_banner(res.is_demo, lang),
            html.Div(
                className="nw-card mb-4",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center flex-wrap gap-3",
                        children=[
                            html.H5(t("history_title", lang), className="mb-0 fw-semibold"),
                            html.Div(
                                className="d-flex align-items-center gap-3 flex-wrap",
                                children=[
                                    dcc.DatePickerRange(
                                        id="history-date-range",
                                        min_date_allowed=min_date,
                                        max_date_allowed=max_date,
                                        start_date=min_date,
                                        end_date=max_date,
                                        display_format="YYYY-MM-DD",
                                    ),
                                    dbc.RadioItems(
                                        id="history-granularity",
                                        options=[
                                            {"label": "Daily", "value": "daily"},
                                            {"label": "Weekly", "value": "weekly"},
                                            {"label": "Monthly", "value": "monthly"},
                                        ],
                                        value="daily",
                                        inline=True,
                                        className="btn-group btn-group-sm",
                                        inputClassName="btn-check",
                                        labelClassName="btn btn-outline-success btn-sm",
                                        labelCheckedClassName="active",
                                    ),
                                ],
                            ),
                        ],
                    )
                ],
            ),
            dbc.Row(
                className="g-3 mb-4",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=6,
                        children=html.Div(
                            className="nw-card",
                            children=[dcc.Graph(id="history-agg-vs-disagg", config={"displayModeBar": False})],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=6,
                        children=html.Div(
                            className="nw-card",
                            children=[dcc.Graph(id="history-appliance-stacked", config={"displayModeBar": False})],
                        ),
                    ),
                ],
            ),
        ]
    )


@callback(
    Output("history-agg-vs-disagg", "figure"),
    Output("history-appliance-stacked", "figure"),
    Input("history-granularity", "value"),
    Input("history-date-range", "start_date"),
    Input("history-date-range", "end_date"),
)
def update_history_charts(granularity: str, start_date: str, end_date: str):
    res = data_service.get_active_result()
    df = res.predictions_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if start_date:
        df = df[df["timestamp"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["timestamp"] <= pd.to_datetime(end_date) + pd.Timedelta(days=1)]

    aggs = compute_historical_aggregations(df)
    agg_df = aggs.get(granularity, aggs["daily"])

    cmp_fig = go.Figure()
    if not agg_df.empty:
        cmp_fig.add_trace(
            go.Bar(
                x=agg_df["timestamp"],
                y=agg_df["aggregate_kwh"],
                name="Aggregate Meter (kWh)",
                marker_color="#0F172A",
            )
        )
        cmp_fig.add_trace(
            go.Bar(
                x=agg_df["timestamp"],
                y=agg_df["disaggregated_sum_kwh"],
                name="Disaggregated Sum (kWh)",
                marker_color="#5B7A63",
            )
        )
    cmp_layout = base_plotly_layout(f"{granularity.capitalize()} Aggregate vs. Disaggregated Energy", height=360)
    cmp_layout["barmode"] = "group"
    cmp_layout["yaxis"]["title"] = "Energy (kWh)"
    cmp_fig.update_layout(**cmp_layout)

    stack_fig = go.Figure()
    if not agg_df.empty:
        for key in APPLIANCE_KEYS:
            if key in agg_df.columns:
                meta = APPLIANCE_CATALOG[key]
                stack_fig.add_trace(
                    go.Bar(
                        x=agg_df["timestamp"],
                        y=agg_df[key],
                        name=meta["name"],
                        marker_color=meta["color"],
                    )
                )
    stack_layout = base_plotly_layout(f"{granularity.capitalize()} Appliance-Wise Trends (kWh)", height=360)
    stack_layout["barmode"] = "stack"
    stack_layout["yaxis"]["title"] = "Energy (kWh)"
    stack_fig.update_layout(**stack_layout)

    return cmp_fig, stack_fig

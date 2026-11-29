"""Overview page for NEURAWATT dashboard."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from backend.analytics.energy_analytics import compute_appliance_breakdown, compute_overview_kpis
from backend.config import load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import base_plotly_layout, demo_mode_banner, format_power, kpi_card


def render_overview() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    unit = settings["power_unit"]
    tariff = settings["tariff_inr_per_kwh"]
    res = data_service.get_active_result()
    df = res.predictions_df

    kpis = compute_overview_kpis(df, tariff, lang=lang)
    breakdown = compute_appliance_breakdown(df, tariff, lang=lang)

    # Donut chart
    donut_fig = go.Figure(
        data=[
            go.Pie(
                labels=[a["name"] for a in breakdown],
                values=[max(a["daily_kwh"], 0.001) for a in breakdown],
                hole=0.62,
                marker={"colors": [a["color"] for a in breakdown]},
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>%{value:.2f} kWh (%{percent})<extra></extra>",
            )
        ]
    )
    donut_fig.update_layout(
        **{
            **base_plotly_layout(height=310),
            "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
            "showlegend": True,
            "legend": {"orientation": "v", "y": 0.5, "x": 1.02, "font": {"size": 11}},
        }
    )

    # 8 Appliance Status Cards
    appliance_cards = []
    for item in breakdown:
        status_pill = html.Span(
            t("active", lang) if item["is_active"] else t("inactive", lang),
            className=f"nw-pill {'nw-pill-live' if item['is_active'] else 'nw-pill-inactive'}",
        )
        appliance_cards.append(
            dbc.Col(
                xs=12,
                sm=6,
                lg=3,
                className="mb-3",
                children=html.Div(
                    className="nw-appliance-card h-100 d-flex flex-column justify-content-between",
                    children=[
                        html.Div(
                            children=[
                                html.Div(
                                    className="d-flex justify-content-between align-items-center mb-2",
                                    children=[
                                        html.I(
                                            className=f"bi {item['icon']}",
                                            style={"color": item["color"], "fontSize": "1.2rem"},
                                        ),
                                        status_pill,
                                    ],
                                ),
                                html.Div(
                                    item["name"],
                                    className="fw-semibold mb-1",
                                    style={"fontSize": "0.92rem", "color": "#1E293B"},
                                ),
                            ]
                        ),
                        html.Div(
                            children=[
                                html.Div(
                                    format_power(item["current_power_w"], unit),
                                    className="fw-bold",
                                    style={"fontSize": "1.25rem", "color": "#0F172A"},
                                ),
                                html.Div(
                                    className="d-flex justify-content-between text-muted mt-1 gap-2",
                                    style={"fontSize": "0.78rem"},
                                    children=[
                                        html.Span(f"{item['daily_kwh']:.2f} kWh today"),
                                        html.Span(f"{item['share_pct']:.1f}% share"),
                                    ],
                                ),
                            ]
                        ),
                    ],
                ),
            )
        )

    delta_sign = "+" if kpis["prev_day_delta_pct"] >= 0 else ""

    return html.Div(
        [
            demo_mode_banner(res.is_demo, lang),
            # 4 Major KPI Cards
            dbc.Row(
                className="g-3 mb-4",
                children=[
                    dbc.Col(
                        xs=12,
                        sm=6,
                        xl=3,
                        children=kpi_card(
                            t("kpi_total_power", lang),
                            format_power(kpis["current_power_w"], unit),
                            "Aggregate household meter",
                            "bi-lightning-charge-fill",
                            "#5B7A63",
                            badge_text=t("demo_badge", lang) if res.is_demo else "LIVE",
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        sm=6,
                        xl=3,
                        children=kpi_card(
                            t("kpi_today_energy", lang),
                            f"{kpis['today_energy_kwh']:.2f} kWh",
                            f"{delta_sign}{kpis['prev_day_delta_pct']:.1f}% {t('prev_day_cmp', lang)}",
                            "bi-bar-chart-line-fill",
                            "#C2B28F",
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        sm=6,
                        xl=3,
                        children=kpi_card(
                            t("kpi_est_bill", lang),
                            f"₹{kpis['est_monthly_bill_inr']:,.0f}",
                            f"Today: ₹{kpis['today_cost_inr']:.2f} (@ ₹{tariff:.2f}/kWh)",
                            "bi-currency-rupee",
                            "#D9B675",
                            badge_text="Estimate",
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        sm=6,
                        xl=3,
                        children=kpi_card(
                            t("kpi_active_appliances", lang),
                            f"{kpis['active_appliances_count']} / {len(breakdown)}",
                            "Currently drawing load",
                            "bi-cpu-fill",
                            "#DC8B81",
                        ),
                    ),
                ],
            ),
            # Row 2: Aggregate Power Chart & Appliance Distribution Donut
            dbc.Row(
                className="g-3 mb-4",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=8,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.Div(
                                    className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-2",
                                    children=[
                                        html.H5(t("agg_power_title", lang), className="mb-0 fw-semibold"),
                                        dbc.RadioItems(
                                            id="overview-time-filter",
                                            options=[
                                                {"label": "1H", "value": "1h"},
                                                {"label": "6H", "value": "6h"},
                                                {"label": "24H", "value": "24h"},
                                                {"label": "7D", "value": "7d"},
                                            ],
                                            value="24h",
                                            inline=True,
                                            className="btn-group btn-group-sm",
                                            inputClassName="btn-check",
                                            labelClassName="btn btn-outline-success btn-sm",
                                            labelCheckedClassName="active",
                                        ),
                                    ],
                                ),
                                dcc.Graph(id="overview-agg-chart", config={"displayModeBar": False}),
                            ],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=4,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5(t("dist_title", lang), className="mb-2 fw-semibold"),
                                dcc.Graph(figure=donut_fig, config={"displayModeBar": False}),
                            ],
                        ),
                    ),
                ],
            ),
            # Row 3: Appliance Status Cards + Energy Summary
            dbc.Row(
                className="g-3",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=8,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5(t("appliance_status_title", lang), className="mb-3 fw-semibold"),
                                dbc.Row(appliance_cards),
                            ],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=4,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5(t("energy_summary_title", lang), className="mb-3 fw-semibold"),
                                html.Div(
                                    className="d-flex flex-column gap-3",
                                    children=[
                                        _summary_row(t("daily_consumption", lang), f"{kpis['today_energy_kwh']:.2f} kWh"),
                                        _summary_row(
                                            t("prev_day_cmp", lang),
                                            f"{kpis['prev_day_energy_kwh']:.2f} kWh ({delta_sign}{kpis['prev_day_delta_pct']:.1f}%)",
                                        ),
                                        _summary_row(t("peak_period", lang), f"{kpis['peak_period']} ({kpis['peak_power_w']:.0f} W)"),
                                        _summary_row(t("est_monthly", lang), f"{kpis['est_monthly_kwh']:.1f} kWh"),
                                        _summary_row("Projected Monthly Cost", f"₹{kpis['est_monthly_bill_inr']:,.2f}"),
                                    ],
                                ),
                                html.Hr(),
                                html.Small(t("estimate_disclaimer", lang), className="text-muted"),
                            ],
                        ),
                    ),
                ],
            ),
        ]
    )


def _summary_row(label: str, value: str) -> html.Div:
    return html.Div(
        className="d-flex justify-content-between align-items-center py-2 border-bottom",
        children=[
            html.Span(label, className="text-muted", style={"fontSize": "0.86rem"}),
            html.Span(value, className="fw-semibold", style={"fontSize": "0.9rem"}),
        ],
    )


@callback(
    Output("overview-agg-chart", "figure"),
    Input("overview-time-filter", "value"),
)
def update_overview_agg_chart(window: str):
    res = data_service.get_active_result()
    df = res.predictions_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    end_ts = df["timestamp"].iloc[-1]

    delta_map = {
        "1h": pd.Timedelta(hours=1),
        "6h": pd.Timedelta(hours=6),
        "24h": pd.Timedelta(hours=24),
        "7d": pd.Timedelta(days=7),
    }
    cutoff = end_ts - delta_map.get(window, pd.Timedelta(hours=24))
    sub = df[df["timestamp"] >= cutoff]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["timestamp"],
            y=sub["aggregate_power_w"],
            mode="lines",
            name="Aggregate Power (W)",
            line={"color": "#5B7A63", "width": 2.2},
            fill="tozeroy",
            fillcolor="rgba(91, 122, 99, 0.14)",
            hovertemplate="%{x|%b %d %H:%M}<br><b>%{y:.1f} W</b><extra></extra>",
        )
    )
    layout = base_plotly_layout(height=300)
    layout["yaxis"]["title"] = "Power (W)"
    fig.update_layout(**layout)
    return fig

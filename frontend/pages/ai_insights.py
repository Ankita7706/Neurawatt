"""AI Insights page for NEURAWATT."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import html

from backend.analytics.insights_engine import generate_insights
from backend.config import load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import demo_mode_banner


def render_ai_insights() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    res = data_service.get_active_result()
    data = generate_insights(
        res.predictions_df,
        tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
        high_load_threshold_w=settings["high_load_threshold_w"],
        is_demo=res.is_demo,
        lang=lang,
    )

    insight_cards = []
    for item in data["insights"]:
        color = item.get("severity", "info")
        insight_cards.append(
            dbc.Alert(
                color=color,
                className="mb-3 border",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center mb-1 flex-wrap gap-2",
                        children=[
                            html.Strong(item["title"]),
                            dbc.Badge(item["source"], color="light", text_color="dark", className="border"),
                        ],
                    ),
                    html.Div(item["detail"], style={"fontSize": "0.9rem"}),
                ],
            )
        )

    rec_rows = []
    for rec in data["recommendations"]:
        rec_rows.append(
            html.Div(
                className="p-3 border rounded mb-3 bg-white",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center mb-1",
                        children=[
                            html.Strong(rec["appliance"]),
                            dbc.Badge(
                                f"Save ~₹{rec['estimated_savings_inr']:.0f}/mo ({rec['estimated_savings_kwh']:.1f} kWh)",
                                color="success",
                            ),
                        ],
                    ),
                    html.Div(rec["action"], className="mb-1"),
                    html.Small(f"Calculation basis: {rec['basis']}", className="text-muted"),
                ],
            )
        )

    return html.Div(
        [
            demo_mode_banner(res.is_demo, lang),
            dbc.Row(
                className="g-3",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=7,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.Div(
                                    className="d-flex justify-content-between align-items-center mb-3",
                                    children=[
                                        html.H5(t("insights_title", lang), className="mb-0 fw-semibold"),
                                        dbc.Badge("Rule-Based Consumption Analysis", color="secondary"),
                                    ],
                                ),
                                *insight_cards,
                            ],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=5,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5("Energy-Saving Recommendations", className="mb-2 fw-semibold"),
                                html.Div(
                                    className="p-3 rounded mb-3",
                                    style={"backgroundColor": "#DCFCE7", "color": "#166534"},
                                    children=[
                                        html.Div("Estimated Potential Monthly Savings", className="small fw-semibold"),
                                        html.Div(
                                            f"₹{data['potential_monthly_savings_inr']:,.2f} / month",
                                            className="fs-3 fw-bold",
                                        ),
                                    ],
                                ),
                                *(rec_rows or [html.P("No high-consumption savings opportunities flagged.", className="text-muted")]),
                            ],
                        ),
                    ),
                ],
            ),
        ]
    )

"""Reports & Export page for NEURAWATT."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, ctx, dcc, html

from backend.analytics.energy_analytics import compute_appliance_breakdown, compute_overview_kpis
from backend.config import load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from backend.services.report_service import generate_report_csv, generate_report_pdf
from frontend.components.layout import demo_mode_banner


def render_reports() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    res = data_service.get_active_result()
    kpis = compute_overview_kpis(res.predictions_df, settings["tariff_inr_per_kwh"], lang)
    breakdown = compute_appliance_breakdown(res.predictions_df, settings["tariff_inr_per_kwh"], lang)

    return html.Div(
        [
            demo_mode_banner(res.is_demo, lang),
            dcc.Download(id="report-download-target"),
            dbc.Row(
                className="g-3",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=5,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5(t("reports_title", lang), className="fw-semibold mb-3"),
                                dbc.Label("Select Report Type", className="small fw-semibold"),
                                dcc.Dropdown(
                                    id="report-type-select",
                                    options=[
                                        {"label": "Daily Household Energy Report", "value": "daily"},
                                        {"label": "Weekly Energy Report", "value": "weekly"},
                                        {"label": "Monthly Energy Report", "value": "monthly"},
                                        {"label": "Appliance-Wise Consumption Report", "value": "appliance"},
                                        {"label": "Electricity Cost Report", "value": "cost"},
                                    ],
                                    value="daily",
                                    clearable=False,
                                    className="mb-3",
                                ),
                                html.Div(
                                    className="d-flex gap-2 flex-wrap",
                                    children=[
                                        dbc.Button(
                                            [html.I(className="bi bi-filetype-csv me-2"), "Download CSV"],
                                            id="btn-download-csv",
                                            color="success",
                                        ),
                                        dbc.Button(
                                            [html.I(className="bi bi-file-earmark-pdf me-2"), "Download PDF"],
                                            id="btn-download-pdf",
                                            color="dark",
                                            outline=True,
                                        ),
                                    ],
                                ),
                                html.Div(id="report-feedback", className="mt-3"),
                                html.Hr(),
                                html.Small(t("estimate_disclaimer", lang), className="text-muted"),
                            ],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=7,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5("Report Summary Preview", className="fw-semibold mb-3"),
                                html.Div(
                                    className="p-3 bg-light rounded border mb-3 small",
                                    children=[
                                        html.Div([html.Strong("Household: "), html.Span(settings["household_name"])]),
                                        html.Div([html.Strong("24h Energy: "), html.Span(f"{kpis['today_energy_kwh']:.2f} kWh (₹{kpis['today_cost_inr']:.2f})")]),
                                        html.Div([html.Strong("Projected Monthly: "), html.Span(f"{kpis['est_monthly_kwh']:.1f} kWh (₹{kpis['est_monthly_bill_inr']:,.2f})")]),
                                        html.Div([html.Strong("Data Source: "), html.Span("DEMONSTRATION DATA" if res.is_demo else "AI MODEL OUTPUT")]),
                                    ],
                                ),
                                dbc.Table(
                                    [
                                        html.Thead(html.Tr([html.Th("Appliance"), html.Th("Daily kWh"), html.Th("Share"), html.Th("Monthly Est. Cost")])),
                                        html.Tbody(
                                            [
                                                html.Tr(
                                                    [
                                                        html.Td(a["name"]),
                                                        html.Td(f"{a['daily_kwh']:.2f}"),
                                                        html.Td(f"{a['share_pct']:.1f}%"),
                                                        html.Td(f"₹{a['monthly_cost_inr']:,.2f}"),
                                                    ]
                                                )
                                                for a in breakdown
                                            ]
                                        ),
                                    ],
                                    size="sm",
                                    hover=True,
                                    responsive=True,
                                ),
                            ],
                        ),
                    ),
                ],
            ),
        ]
    )


@callback(
    Output("report-download-target", "data"),
    Output("report-feedback", "children"),
    Input("btn-download-csv", "n_clicks"),
    Input("btn-download-pdf", "n_clicks"),
    State("report-type-select", "value"),
    prevent_initial_call=True,
)
def handle_report_download(csv_clicks, pdf_clicks, report_type):
    triggered = ctx.triggered_id
    settings = load_settings()
    res = data_service.get_active_result()
    rtype = report_type or "daily"

    if triggered == "btn-download-pdf":
        pdf_bytes = generate_report_pdf(
            res.predictions_df,
            report_type=rtype,
            tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
            household_name=settings["household_name"],
            is_demo=res.is_demo,
        )
        return (
            dcc.send_bytes(pdf_bytes, f"neurawatt_{rtype}_report.pdf"),
            dbc.Alert(f"Generated {rtype} PDF report.", color="success", className="py-2 small"),
        )

    csv_bytes = generate_report_csv(
        res.predictions_df,
        report_type=rtype,
        tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
        household_name=settings["household_name"],
        is_demo=res.is_demo,
    )
    return (
        dcc.send_bytes(csv_bytes, f"neurawatt_{rtype}_report.csv"),
        dbc.Alert(f"Generated {rtype} CSV report.", color="success", className="py-2 small"),
    )

"""Settings page for NEURAWATT."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, dcc, html

from backend.config import load_settings, save_settings
from backend.i18n import t
from backend.services.data_service import data_service


def render_settings() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    datasets = data_service.list_datasets()

    return html.Div(
        [
            html.Div(
                className="nw-card",
                style={"maxWidth": "880px"},
                children=[
                    html.H5(t("settings_title", lang), className="fw-semibold mb-3"),
                    dbc.Row(
                        className="g-3",
                        children=[
                            dbc.Col(
                                md=6,
                                children=[
                                    dbc.Label("Household / Device Name", className="small fw-semibold"),
                                    dbc.Input(id="set-household", value=settings["household_name"], type="text"),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Label("Electricity Tariff (₹ / kWh)", className="small fw-semibold"),
                                    dbc.Input(
                                        id="set-tariff",
                                        value=settings["tariff_inr_per_kwh"],
                                        type="number",
                                        min=0.5,
                                        step=0.1,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Label("Currency", className="small fw-semibold"),
                                    dbc.Input(value="INR (₹)", disabled=True),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                children=[
                                    dbc.Label("Power Measurement Unit", className="small fw-semibold"),
                                    dcc.Dropdown(
                                        id="set-power-unit",
                                        options=[{"label": "Watts (W)", "value": "W"}, {"label": "Kilowatts (kW)", "value": "kW"}],
                                        value=settings["power_unit"],
                                        clearable=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                children=[
                                    dbc.Label("Live Refresh Interval (ms)", className="small fw-semibold"),
                                    dbc.Input(
                                        id="set-refresh-ms",
                                        value=settings["refresh_interval_ms"],
                                        type="number",
                                        min=500,
                                        step=500,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                children=[
                                    dbc.Label("Dashboard Language", className="small fw-semibold"),
                                    dcc.Dropdown(
                                        id="set-language",
                                        options=[
                                            {"label": "English", "value": "en"},
                                            {"label": "ଓଡ଼ିଆ (Odia)", "value": "or"},
                                        ],
                                        value=settings["language"],
                                        clearable=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                children=[
                                    dbc.Label("Active Dataset", className="small fw-semibold"),
                                    dcc.Dropdown(
                                        id="set-dataset",
                                        options=[{"label": d, "value": d} for d in datasets],
                                        value=settings["active_dataset"],
                                        clearable=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                children=[
                                    dbc.Label("Inference Backend", className="small fw-semibold"),
                                    dcc.Dropdown(
                                        id="set-model-backend",
                                        options=[
                                            {"label": "Demonstration Mode", "value": "demo"},
                                            {"label": "ONNX INT8 (Edge NPU/ARM)", "value": "onnx_int8"},
                                            {"label": "ONNX FP32", "value": "onnx_fp32"},
                                            {"label": "PyTorch (1D-CNN + AE)", "value": "pytorch"},
                                        ],
                                        value=settings["model_backend"],
                                        clearable=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                children=[
                                    dbc.Label("High Load Alert Threshold (W)", className="small fw-semibold"),
                                    dbc.Input(
                                        id="set-threshold-w",
                                        value=settings["high_load_threshold_w"],
                                        type="number",
                                        min=500,
                                        step=100,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=12,
                                children=dbc.Switch(
                                    id="set-notifications",
                                    label="Enable High-Load & Anomaly Notifications",
                                    value=bool(settings["notifications_enabled"]),
                                ),
                            ),
                        ],
                    ),
                    html.Div(
                        className="mt-4 d-flex align-items-center gap-3",
                        children=[
                            dbc.Button("Save Settings", id="btn-save-settings", color="success"),
                            html.Div(id="settings-save-feedback"),
                        ],
                    ),
                    html.Hr(),
                    html.Small(t("estimate_disclaimer", lang), className="text-muted"),
                ],
            )
        ]
    )


@callback(
    Output("settings-save-feedback", "children"),
    Output("global-settings-refresh", "data"),
    Input("btn-save-settings", "n_clicks"),
    State("set-household", "value"),
    State("set-tariff", "value"),
    State("set-power-unit", "value"),
    State("set-refresh-ms", "value"),
    State("set-language", "value"),
    State("set-dataset", "value"),
    State("set-model-backend", "value"),
    State("set-threshold-w", "value"),
    State("set-notifications", "value"),
    State("global-settings-refresh", "data"),
    prevent_initial_call=True,
)
def handle_save_settings(
    n_clicks,
    household,
    tariff,
    power_unit,
    refresh_ms,
    language,
    dataset,
    model_backend,
    threshold_w,
    notifications,
    current_tick,
):
    save_settings(
        {
            "household_name": household or "Bhubaneswar Smart Home #01",
            "tariff_inr_per_kwh": float(tariff or 5.8),
            "power_unit": power_unit or "W",
            "refresh_interval_ms": int(refresh_ms or 2000),
            "language": language or "en",
            "active_dataset": dataset or "demo_odisha_home",
            "model_backend": model_backend or "demo",
            "high_load_threshold_w": float(threshold_w or 3500.0),
            "notifications_enabled": bool(notifications),
        }
    )
    data_service._inference_cache.clear()
    return (
        dbc.Badge("Settings saved & applied!", color="success", className="px-3 py-2"),
        (current_tick or 0) + 1,
    )

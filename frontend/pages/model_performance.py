"""AI Model Performance & Edge Deployment Status page for NEURAWATT."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from backend.config import APPLIANCE_CATALOG, APPLIANCE_KEYS, load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import base_plotly_layout, demo_mode_banner


def render_model_performance() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    backend_name = settings.get("model_backend", "demo")
    status = data_service.engine.get_model_status(backend_name)
    res = data_service.get_active_result()

    status_badge = dbc.Badge(
        status["status_label"],
        color="success" if status["model_available"] else "warning",
        className="fs-6 px-3 py-2",
    )

    info_rows = [
        ("Primary Architecture", status["primary_model"]),
        ("Secondary Architecture", status["secondary_model"]),
        ("Training Framework", "PyTorch (Adam + MSE/MAE loss)"),
        ("Edge Export Format", status["export_format"]),
        ("Quantization Pipeline", status["quantization"]),
        ("Target Deployment", status["target_hardware"]),
        ("PyTorch Runtime Installed", "Yes" if status["torch_available"] else "No (Optional)"),
        ("ONNX Runtime Installed", "Yes" if status["onnxruntime_available"] else "No (Optional)"),
        ("Last Inference Timestamp", res.last_inference_ts),
        ("Measured Inference Latency", f"{res.latency_ms} ms" if res.latency_ms is not None else "N/A (Demo Mode)"),
    ]

    metrics_section: html.Div
    if res.metrics:
        m = res.metrics
        per_app = m["per_appliance"]
        mae_fig = go.Figure(
            data=[
                go.Bar(
                    x=[a["appliance_name"] for a in per_app],
                    y=[a["mae_w"] for a in per_app],
                    marker_color="#5B7A63",
                    text=[f"{a['mae_w']} W" for a in per_app],
                    textposition="auto",
                )
            ]
        )
        mae_layout = base_plotly_layout("Appliance-Wise Mean Absolute Error (MAE in Watts)", height=300)
        mae_layout["yaxis"]["title"] = "MAE (W)"
        mae_fig.update_layout(**mae_layout)

        # Actual vs Predicted for first available GT appliance
        first_key = per_app[0]["appliance_key"]
        df = res.predictions_df.tail(200)
        cmp_fig = go.Figure()
        cmp_fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df[f"gt_{first_key}"], name="Ground Truth (W)", line={"color": "#0F172A", "width": 2})
        )
        cmp_fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df[first_key], name="Predicted (W)", line={"color": "#5B7A63", "width": 2, "dash": "dot"})
        )
        cmp_layout = base_plotly_layout(f"Actual vs. Predicted: {APPLIANCE_CATALOG[first_key]['name']}", height=300)
        cmp_layout["yaxis"]["title"] = "Power (W)"
        cmp_fig.update_layout(**cmp_layout)

        metrics_section = html.Div(
            [
                dbc.Row(
                    className="g-3 mb-4",
                    children=[
                        dbc.Col(md=4, children=html.Div(className="nw-card", children=[html.Div("Overall MAE", className="nw-kpi-label"), html.Div(f"{m['overall_mae_w']} W", className="nw-kpi-value")])),
                        dbc.Col(md=4, children=html.Div(className="nw-card", children=[html.Div("Overall MSE", className="nw-kpi-label"), html.Div(f"{m['overall_mse_w2']} W²", className="nw-kpi-value")])),
                        dbc.Col(md=4, children=html.Div(className="nw-card", children=[html.Div("Overall RMSE", className="nw-kpi-label"), html.Div(f"{m['overall_rmse_w']} W", className="nw-kpi-value")])),
                    ],
                ),
                dbc.Row(
                    className="g-3",
                    children=[
                        dbc.Col(lg=6, children=html.Div(className="nw-card", children=[dcc.Graph(figure=cmp_fig, config={"displayModeBar": False})])),
                        dbc.Col(lg=6, children=html.Div(className="nw-card", children=[dcc.Graph(figure=mae_fig, config={"displayModeBar": False})])),
                    ],
                ),
            ]
        )
    else:
        metrics_section = html.Div(
            className="nw-card",
            children=[
                dbc.Alert(
                    color="warning",
                    className="mb-0",
                    children=[
                        html.H6("Evaluation Metrics Unavailable (No Ground-Truth / Trained Model)", className="fw-bold"),
                        html.P(
                            "NEURAWATT only displays MAE, MSE, and Actual-vs-Predicted charts when both ground-truth "
                            "sub-metered columns (e.g., from REDD/UK-DALE) and model predictions are present. "
                            "Upload a labeled dataset in Data Management and place trained weights in "
                            f"`{status['weights_dir']}` to enable live model evaluation.",
                            className="mb-0 small",
                        ),
                    ],
                )
            ],
        )

    return html.Div(
        [
            demo_mode_banner(res.is_demo, lang),
            html.Div(
                className="nw-card mb-4",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3",
                        children=[
                            html.H5(t("model_title", lang), className="mb-0 fw-semibold"),
                            status_badge,
                        ],
                    ),
                    dbc.Row(
                        [
                            dbc.Col(
                                md=6,
                                children=dbc.Table(
                                    html.Tbody([html.Tr([html.Th(k, style={"width": "48%"}), html.Td(v)]) for k, v in info_rows[:5]]),
                                    bordered=False,
                                    size="sm",
                                    className="mb-0",
                                ),
                            ),
                            dbc.Col(
                                md=6,
                                children=dbc.Table(
                                    html.Tbody([html.Tr([html.Th(k, style={"width": "48%"}), html.Td(v)]) for k, v in info_rows[5:]]),
                                    bordered=False,
                                    size="sm",
                                    className="mb-0",
                                ),
                            ),
                        ]
                    ),
                ],
            ),
            metrics_section,
        ]
    )

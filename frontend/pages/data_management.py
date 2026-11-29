"""Data Management & CSV Ingestion page for NEURAWATT."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, State, callback, dash_table, dcc, html

from backend.config import load_settings
from backend.data_processing.preprocessor import create_sliding_windows, normalize_signal
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import demo_mode_banner


def render_data_management() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    datasets = data_service.list_datasets()
    active_ds = settings.get("active_dataset", "demo_odisha_home")
    info = data_service.get_dataset_info(active_ds)

    return html.Div(
        [
            demo_mode_banner(True if settings.get("model_backend", "demo") == "demo" else False, lang),
            dbc.Row(
                className="g-3 mb-4",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=7,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5(t("data_title", lang), className="fw-semibold mb-3"),
                                dcc.Upload(
                                    id="csv-upload-widget",
                                    children=html.Div(
                                        [
                                            html.I(className="bi bi-cloud-arrow-up fs-2 text-success d-block mb-2"),
                                            html.Span("Drag & drop a CSV file here, or "),
                                            html.A("browse files", className="text-success fw-semibold"),
                                            html.Div(
                                                "Supports Standard CSV, REDD, and UK-DALE formats.",
                                                className="small text-muted mt-1",
                                            ),
                                        ]
                                    ),
                                    style={
                                        "borderWidth": "2px",
                                        "borderStyle": "dashed",
                                        "borderColor": "#CBD5E1",
                                        "borderRadius": "10px",
                                        "padding": "28px 16px",
                                        "textAlign": "center",
                                        "cursor": "pointer",
                                        "backgroundColor": "#F8FAFC",
                                    },
                                    multiple=False,
                                ),
                                dbc.Row(
                                    className="g-2 mt-3",
                                    children=[
                                        dbc.Col(
                                            md=4,
                                            children=[
                                                dbc.Label("Dataset Adapter", className="small fw-semibold"),
                                                dcc.Dropdown(
                                                    id="upload-adapter-select",
                                                    options=[
                                                        {"label": "Auto-Detect", "value": "auto"},
                                                        {"label": "Standard CSV", "value": "standard"},
                                                        {"label": "REDD Format", "value": "redd"},
                                                        {"label": "UK-DALE Format", "value": "uk_dale"},
                                                    ],
                                                    value="auto",
                                                    clearable=False,
                                                ),
                                            ],
                                        ),
                                        dbc.Col(
                                            md=4,
                                            children=[
                                                dbc.Label("Missing Values", className="small fw-semibold"),
                                                dcc.Dropdown(
                                                    id="upload-missing-strategy",
                                                    options=[
                                                        {"label": "Linear Interpolate", "value": "interpolate"},
                                                        {"label": "Drop Invalid Rows", "value": "drop"},
                                                        {"label": "Zero Fill", "value": "zero"},
                                                    ],
                                                    value="interpolate",
                                                    clearable=False,
                                                ),
                                            ],
                                        ),
                                        dbc.Col(
                                            md=4,
                                            children=[
                                                dbc.Label("Sliding Window / Norm", className="small fw-semibold"),
                                                dbc.InputGroup(
                                                    size="sm",
                                                    children=[
                                                        dbc.Select(
                                                            id="preprocess-window-size",
                                                            options=[
                                                                {"label": "59 samples", "value": "59"},
                                                                {"label": "99 samples", "value": "99"},
                                                            ],
                                                            value=str(settings.get("window_size", 59)),
                                                        ),
                                                        dbc.Select(
                                                            id="preprocess-norm-method",
                                                            options=[
                                                                {"label": "Z-Score", "value": "zscore"},
                                                                {"label": "MinMax", "value": "minmax"},
                                                            ],
                                                            value=settings.get("normalization", "zscore"),
                                                        ),
                                                    ],
                                                ),
                                            ],
                                        ),
                                    ],
                                ),
                                dbc.Row(
                                    className="g-2 mt-2",
                                    children=[
                                        dbc.Col(
                                            md=6,
                                            children=[
                                                dbc.Label("Optional Timestamp Column Override", className="small text-muted"),
                                                dbc.Input(id="map-ts-col", placeholder="e.g., timestamp or unix_timestamp", size="sm"),
                                            ],
                                        ),
                                        dbc.Col(
                                            md=6,
                                            children=[
                                                dbc.Label("Optional Aggregate Power Column Override", className="small text-muted"),
                                                dbc.Input(id="map-agg-col", placeholder="e.g., aggregate_power_w or mains", size="sm"),
                                            ],
                                        ),
                                    ],
                                ),
                                html.Div(id="upload-status-output", className="mt-3"),
                            ],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=5,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H5("Active Dataset & Preprocessing Status", className="fw-semibold mb-3"),
                                dbc.Label("Select Active Dataset", className="small fw-semibold"),
                                dcc.Dropdown(
                                    id="active-dataset-dropdown",
                                    options=[{"label": d, "value": d} for d in datasets],
                                    value=active_ds,
                                    clearable=False,
                                    className="mb-3",
                                ),
                                dbc.Button(
                                    "Run Sliding-Window Preprocessing & Disaggregation",
                                    id="btn-run-preprocess",
                                    color="success",
                                    size="sm",
                                    className="w-100 mb-3",
                                ),
                                html.Div(
                                    id="dataset-validation-summary",
                                    children=_render_validation_card(info),
                                ),
                            ],
                        ),
                    ),
                ],
            ),
            html.Div(
                className="nw-card",
                children=[
                    html.H6("Dataset Preview (First 15 Rows)", className="fw-semibold mb-3"),
                    html.Div(id="dataset-preview-table", children=_render_preview_table()),
                ],
            ),
        ]
    )


def _render_validation_card(info: dict) -> html.Div:
    v = info.get("validation", {})
    m = info.get("meta", {})
    return html.Div(
        className="p-3 bg-light rounded border small",
        children=[
            html.Div([html.Strong("Dataset ID: "), html.Span(info.get("dataset_id", ""))]),
            html.Div([html.Strong("Adapter Used: "), html.Span(m.get("adapter_used", "N/A"))]),
            html.Div([html.Strong("Valid Rows: "), html.Span(f"{v.get('valid_rows', 0)} / {v.get('total_rows', 0)}")]),
            html.Div([html.Strong("Missing Timestamps: "), html.Span(str(v.get("missing_timestamps", 0)))]),
            html.Div([html.Strong("Missing Power Values: "), html.Span(str(v.get("missing_power_values", 0)))]),
            html.Div([html.Strong("Negative / Clipped Outliers: "), html.Span(f"{v.get('negative_power_values', 0)} / {v.get('outlier_count', 0)}")]),
            html.Div([html.Strong("Sampling Interval: "), html.Span(f"{v.get('sampling_interval_sec', 300)} s")]),
            html.Div([html.Strong("Ground Truth Columns: "), html.Span(m.get("ground_truth_appliances", "none"))]),
        ],
    )


def _render_preview_table() -> dash_table.DataTable:
    res = data_service.get_active_result()
    preview = res.predictions_df.head(15).copy()
    preview["timestamp"] = preview["timestamp"].astype(str)
    return dash_table.DataTable(
        data=preview.to_dict("records"),
        columns=[{"name": c, "id": c} for c in preview.columns],
        style_table={"overflowX": "auto"},
        style_cell={"fontSize": "12px", "padding": "6px 10px", "textAlign": "left"},
        style_header={"backgroundColor": "#F1F5F9", "fontWeight": "600"},
        page_size=10,
    )


@callback(
    Output("upload-status-output", "children"),
    Output("active-dataset-dropdown", "options"),
    Output("active-dataset-dropdown", "value"),
    Output("dataset-validation-summary", "children"),
    Output("dataset-preview-table", "children"),
    Input("csv-upload-widget", "contents"),
    State("csv-upload-widget", "filename"),
    State("upload-adapter-select", "value"),
    State("upload-missing-strategy", "value"),
    State("map-ts-col", "value"),
    State("map-agg-col", "value"),
    prevent_initial_call=True,
)
def handle_csv_upload(contents, filename, adapter, missing_strategy, ts_col, agg_col):
    if not contents or not filename:
        return dbc.Alert("No file uploaded.", color="warning"), [], None, html.Div(), html.Div()
    try:
        mapping = {}
        if ts_col:
            mapping["timestamp"] = ts_col.strip()
        if agg_col:
            mapping["aggregate_power_w"] = agg_col.strip()

        ds_id, report, meta, _ = data_service.ingest_base64_csv(
            contents,
            filename,
            adapter=adapter or "auto",
            column_mapping=mapping,
            missing_strategy=missing_strategy or "interpolate",
        )
        data_service.set_active_dataset(ds_id)
        options = [{"label": d, "value": d} for d in data_service.list_datasets()]
        info = data_service.get_dataset_info(ds_id)
        alert = dbc.Alert(
            f"Successfully ingested '{filename}' as '{ds_id}' ({report['valid_rows']} valid rows, adapter: {meta['adapter_used']}).",
            color="success",
        )
        return alert, options, ds_id, _render_validation_card(info), _render_preview_table()
    except Exception as exc:
        options = [{"label": d, "value": d} for d in data_service.list_datasets()]
        active = load_settings().get("active_dataset", "demo_odisha_home")
        return (
            dbc.Alert(f"CSV Ingestion Error: {exc}", color="danger"),
            options,
            active,
            _render_validation_card(data_service.get_dataset_info(active)),
            _render_preview_table(),
        )


@callback(
    Output("dataset-validation-summary", "children", allow_duplicate=True),
    Output("dataset-preview-table", "children", allow_duplicate=True),
    Output("upload-status-output", "children", allow_duplicate=True),
    Input("btn-run-preprocess", "n_clicks"),
    Input("active-dataset-dropdown", "value"),
    State("preprocess-window-size", "value"),
    State("preprocess-norm-method", "value"),
    prevent_initial_call=True,
)
def switch_or_preprocess_dataset(n_clicks, selected_ds, win_str, norm_method):
    if selected_ds:
        data_service.set_active_dataset(selected_ds)
    win = int(win_str or 59)
    norm = norm_method or "zscore"
    res = data_service.get_active_result()
    normed, _ = normalize_signal(res.predictions_df["aggregate_power_w"].to_numpy(), method=norm)  # type: ignore[arg-type]
    windows = create_sliding_windows(normed, window_size=win)
    info = data_service.get_dataset_info(selected_ds)
    msg = dbc.Alert(
        f"Preprocessed {len(normed)} samples -> sliding windows shape {windows.shape} ({norm.upper()}). Mode: {res.status_label}.",
        color="info",
    )
    return _render_validation_card(info), _render_preview_table(), msg

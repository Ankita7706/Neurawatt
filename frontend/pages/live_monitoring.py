"""Live Monitoring page with controllable Demonstration Mode simulator."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Input, Output, callback, ctx, dcc, html

from backend.config import APPLIANCE_CATALOG, APPLIANCE_KEYS, load_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.components.layout import base_plotly_layout, demo_mode_banner


def render_live_monitoring() -> html.Div:
    settings = load_settings()
    lang = settings["language"]
    interval_ms = int(settings.get("refresh_interval_ms", 2000))

    return html.Div(
        [
            demo_mode_banner(True, lang),
            html.Div(
                className="nw-card mb-4",
                children=[
                    html.Div(
                        className="d-flex justify-content-between align-items-center flex-wrap gap-3",
                        children=[
                            html.Div(
                                [
                                    html.H5(t("live_title", lang), className="mb-1 fw-semibold"),
                                    html.Small(
                                        "Simulated real-time NILM stream (Demonstration Mode — not live smart-meter telemetry).",
                                        className="text-muted",
                                    ),
                                ]
                            ),
                            html.Div(
                                className="d-flex gap-2 flex-wrap",
                                children=[
                                    dbc.Button(
                                        [html.I(className="bi bi-play-fill me-1"), t("start_monitoring", lang)],
                                        id="live-btn-start",
                                        color="success",
                                        size="sm",
                                    ),
                                    dbc.Button(
                                        [html.I(className="bi bi-pause-fill me-1"), t("pause_monitoring", lang)],
                                        id="live-btn-pause",
                                        color="warning",
                                        outline=True,
                                        size="sm",
                                    ),
                                    dbc.Button(
                                        [html.I(className="bi bi-skip-forward-fill me-1"), t("resume_monitoring", lang)],
                                        id="live-btn-resume",
                                        color="primary",
                                        outline=True,
                                        size="sm",
                                    ),
                                    dbc.Button(
                                        [html.I(className="bi bi-stop-fill me-1"), t("stop_monitoring", lang)],
                                        id="live-btn-stop",
                                        color="danger",
                                        outline=True,
                                        size="sm",
                                    ),
                                    dbc.Button(
                                        [html.I(className="bi bi-arrow-counterclockwise me-1"), t("reset_sim", lang)],
                                        id="live-btn-reset",
                                        color="secondary",
                                        outline=True,
                                        size="sm",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="live-status-bar", className="mt-3"),
                ],
            ),
            dcc.Interval(id="live-interval", interval=interval_ms, n_intervals=0),
            dbc.Row(
                className="g-3 mb-4",
                children=[
                    dbc.Col(
                        xs=12,
                        lg=8,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H6("Real-Time Aggregate & Appliance Load (W)", className="fw-semibold mb-2"),
                                dcc.Graph(id="live-stream-chart", config={"displayModeBar": False}),
                            ],
                        ),
                    ),
                    dbc.Col(
                        xs=12,
                        lg=4,
                        children=html.Div(
                            className="nw-card",
                            children=[
                                html.H6("Currently Active Appliances", className="fw-semibold mb-3"),
                                html.Div(id="live-active-list"),
                            ],
                        ),
                    ),
                ],
            ),
            html.Div(
                className="nw-card",
                children=[
                    html.H6("Appliance Activation / Deactivation Events", className="fw-semibold mb-3"),
                    html.Div(id="live-events-table"),
                ],
            ),
        ]
    )


@callback(
    Output("live-stream-chart", "figure"),
    Output("live-active-list", "children"),
    Output("live-events-table", "children"),
    Output("live-status-bar", "children"),
    Input("live-interval", "n_intervals"),
    Input("live-btn-start", "n_clicks"),
    Input("live-btn-pause", "n_clicks"),
    Input("live-btn-resume", "n_clicks"),
    Input("live-btn-stop", "n_clicks"),
    Input("live-btn-reset", "n_clicks"),
)
def update_live_monitoring(n_intervals, start_c, pause_c, resume_c, stop_c, reset_c):
    triggered = ctx.triggered_id
    if triggered == "live-btn-start":
        data_service.live_running = True
        data_service.live_paused = False
    elif triggered == "live-btn-pause":
        data_service.live_paused = True
    elif triggered == "live-btn-resume":
        data_service.live_running = True
        data_service.live_paused = False
    elif triggered == "live-btn-stop":
        data_service.live_running = False
        data_service.live_paused = False
        if not data_service.live_history.empty:
            last_row = data_service.live_history.iloc[-1]
            data_service.live_events.insert(
                0,
                {
                    "timestamp": last_row["timestamp"].strftime("%H:%M:%S"),
                    "appliance": "System",
                    "event": "Monitoring stopped",
                    "power_w": f"{last_row['aggregate_power_w']:.0f} W",
                },
            )
            data_service.live_events = data_service.live_events[:20]
    elif triggered == "live-btn-reset":
        data_service.reset_live_simulation()

    df = data_service.step_live_simulation()
    latest = df.iloc[-1]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["aggregate_power_w"],
            name="Aggregate Load",
            mode="lines+markers",
            line={"color": "#0F172A", "width": 2.5},
            marker={"size": 4},
        )
    )
    for key in ("air_conditioner", "refrigerator", "water_heater", "microwave", "washing_machine"):
        meta = APPLIANCE_CATALOG[key]
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df[key],
                name=meta["name"],
                mode="lines",
                line={"color": meta["color"], "width": 1.6},
            )
        )
    layout = base_plotly_layout(height=340)
    layout["yaxis"]["title"] = "Power (W)"
    fig.update_layout(**layout)

    # Active appliance list
    active_items = []
    for key in APPLIANCE_KEYS:
        meta = APPLIANCE_CATALOG[key]
        val = float(latest[key])
        is_on = val >= float(meta["active_threshold_w"])
        active_items.append(
            html.Div(
                className="d-flex justify-content-between align-items-center py-2 border-bottom",
                children=[
                    html.Div(
                        className="d-flex align-items-center gap-2",
                        children=[
                            html.I(className=f"bi {meta['icon']}", style={"color": meta["color"]}),
                            html.Span(meta["name"], style={"fontSize": "0.88rem"}),
                        ],
                    ),
                    html.Div(
                        className="d-flex align-items-center gap-2",
                        children=[
                            html.Span(f"{val:.0f} W", className="fw-semibold", style={"fontSize": "0.88rem"}),
                            html.Span(
                                "ON" if is_on else "OFF",
                                className=f"nw-pill {'nw-pill-live' if is_on else 'nw-pill-inactive'}",
                            ),
                        ],
                    ),
                ],
            )
        )

    # Events table
    events = data_service.live_events
    event_rows = [
        html.Tr([html.Td(e["timestamp"]), html.Td(e["appliance"]), html.Td(e["event"]), html.Td(e["power_w"])])
        for e in events[:10]
    ]
    events_table = dbc.Table(
        [
            html.Thead(html.Tr([html.Th("Timestamp"), html.Th("Appliance"), html.Th("Event"), html.Th("Power")])),
            html.Tbody(event_rows),
        ],
        bordered=False,
        hover=True,
        responsive=True,
        size="sm",
        className="mb-0",
    )

    state_label = "RUNNING" if (data_service.live_running and not data_service.live_paused) else ("PAUSED" if data_service.live_paused else "STOPPED")
    badge_color = "success" if state_label == "RUNNING" else ("warning" if state_label == "PAUSED" else "secondary")
    status_bar = html.Div(
        className="d-flex align-items-center gap-3 flex-wrap",
        children=[
            dbc.Badge(f"Simulator: {state_label}", color=badge_color),
            html.Span(f"Total Household Load: {latest['aggregate_power_w']:.1f} W", className="fw-semibold"),
            html.Span(f"Voltage: {latest.get('voltage_v', 231.0):.1f} V", className="text-muted"),
            html.Span(f"Last Tick: {latest['timestamp'].strftime('%H:%M:%S')}", className="text-muted"),
        ],
    )

    return fig, active_items, events_table, status_bar

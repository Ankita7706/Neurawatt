"""Main Plotly Dash application for NEURAWATT NILM Energy Intelligence."""

from __future__ import annotations

from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, dcc, html

from backend.analytics.insights_engine import generate_insights
from backend.api.routes import api_bp
from backend.config import load_settings, save_settings
from backend.i18n import t
from backend.services.data_service import data_service
from frontend.pages.ai_insights import render_ai_insights
from frontend.pages.appliance_analytics import render_appliance_analytics
from frontend.pages.auth import render_login, render_register
from frontend.pages.data_management import render_data_management
from frontend.pages.energy_history import render_energy_history
from frontend.pages.live_monitoring import render_live_monitoring
from frontend.pages.model_performance import render_model_performance
from frontend.pages.overview import render_overview
from frontend.pages.reports import render_reports
from frontend.pages.settings import render_settings

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

NAV_ITEMS = [
    ("/", "nav_overview", "bi-grid-1x2-fill"),
    ("/live", "nav_live", "bi-activity"),
    ("/appliances", "nav_appliances", "bi-plug-fill"),
    ("/history", "nav_history", "bi-clock-history"),
    ("/insights", "nav_insights", "bi-stars"),
    ("/data", "nav_data", "bi-database-up"),
    ("/model", "nav_model", "bi-cpu"),
    ("/reports", "nav_reports", "bi-file-earmark-bar-graph"),
    ("/settings", "nav_settings", "bi-gear"),
]


def create_app() -> dash.Dash:
    """Create and configure the NEURAWATT Dash + Flask application."""
    app = dash.Dash(
        __name__,
        assets_folder=str(ASSETS_DIR),
        external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
        suppress_callback_exceptions=True,
        title="NEURAWATT — Edge AI NILM Dashboard",
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    )
    app.server.register_blueprint(api_bp)

    app.layout = html.Div(
        className="nw-shell",
        children=[
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="sidebar-collapsed-store", data=False),
            dcc.Store(id="global-settings-refresh", data=0),
            dcc.Store(id="auth-session-store", storage_type="local", data={"authenticated": False, "user": None}),
            # Sidebar
            html.Aside(
                id="nw-sidebar",
                className="nw-sidebar",
                children=[
                    html.Div(
                        className="nw-brand",
                        children=[
                            html.Div(html.I(className="bi bi-lightning-charge-fill"), className="nw-brand-icon"),
                            html.Div(
                                className="nw-brand-text",
                                children=[
                                    html.Div("NEURAWATT", className="nw-brand-title"),
                                    html.Div("Edge AI NILM", className="nw-brand-sub"),
                                ],
                            ),
                        ],
                    ),
                    html.Nav(id="nw-nav-links", className="nw-nav"),
                    html.Div(
                        className="p-3 border-top nw-sidebar-footer-text",
                        children=[
                            html.Div("Odisha AI Hackathon 2026", className="small fw-semibold text-dark"),
                            html.Div("Team NEUROFORGE", className="text-muted", style={"fontSize": "0.75rem"}),
                        ],
                    ),
                ],
            ),
            # Main Area
            html.Div(
                id="nw-main",
                className="nw-main",
                children=[
                    html.Header(
                        id="nw-topbar",
                        className="nw-topbar",
                        children=[
                            html.Div(
                                className="d-flex align-items-center gap-3",
                                children=[
                                    dbc.Button(
                                        html.I(className="bi bi-list fs-5"),
                                        id="btn-toggle-sidebar",
                                        color="light",
                                        size="sm",
                                        className="border",
                                    ),
                                    html.Div(id="topbar-household-info"),
                                ],
                            ),
                            html.Div(
                                className="d-flex align-items-center gap-3 flex-wrap",
                                children=[
                                    html.Span(id="topbar-connection-status"),
                                    dbc.Button(
                                        [html.I(className="bi bi-bell"), dbc.Badge("!", color="danger", className="ms-1", pill=True)],
                                        id="btn-notifications",
                                        color="light",
                                        size="sm",
                                        className="border",
                                    ),
                                    dbc.Popover(
                                        id="notifications-popover",
                                        target="btn-notifications",
                                        trigger="legacy",
                                        placement="bottom",
                                        children=[
                                            dbc.PopoverHeader("Energy Alerts"),
                                            dbc.PopoverBody(id="notifications-body"),
                                        ],
                                    ),
                                    dbc.Select(
                                        id="topbar-lang-select",
                                        options=[
                                            {"label": "EN", "value": "en"},
                                            {"label": "ଓଡ଼ିଆ", "value": "or"},
                                        ],
                                        value=load_settings().get("language", "en"),
                                        size="sm",
                                        style={"width": "86px"},
                                    ),
                                    dbc.DropdownMenu(
                                        id="topbar-profile-menu",
                                        label="NEUROFORGE",
                                        color="light",
                                        size="sm",
                                        children=[
                                            dbc.DropdownMenuItem("Signed in", id="profile-user-header", header=True),
                                            dbc.DropdownMenuItem("Settings", href="/settings"),
                                            dbc.DropdownMenuItem("Model Status", href="/model"),
                                            dbc.DropdownMenuItem(divider=True),
                                            dbc.DropdownMenuItem("Registration Portal", href="/register"),
                                            dbc.DropdownMenuItem("Sign Out", id="btn-logout", className="text-danger"),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Main(id="page-content", className="nw-content"),
                ],
            ),
        ],
    )
    return app


@callback(
    Output("nw-sidebar", "className"),
    Output("sidebar-collapsed-store", "data"),
    Input("btn-toggle-sidebar", "n_clicks"),
    State("sidebar-collapsed-store", "data"),
    prevent_initial_call=True,
)
def toggle_sidebar(n_clicks, is_collapsed):
    next_state = not bool(is_collapsed)
    return ("nw-sidebar collapsed" if next_state else "nw-sidebar"), next_state


@callback(
    Output("global-settings-refresh", "data", allow_duplicate=True),
    Input("topbar-lang-select", "value"),
    State("global-settings-refresh", "data"),
    prevent_initial_call=True,
)
def change_language_from_topbar(lang_val, tick):
    if lang_val in ("en", "or"):
        save_settings({"language": lang_val})
    return (tick or 0) + 1


@callback(
    Output("auth-session-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input("btn-logout", "n_clicks"),
    prevent_initial_call=True,
)
def handle_logout(n_clicks):
    return {"authenticated": False, "user": None}, "/login"


@callback(
    Output("nw-sidebar", "style"),
    Output("nw-topbar", "style"),
    Output("topbar-profile-menu", "label"),
    Output("profile-user-header", "children"),
    Output("nw-nav-links", "children"),
    Output("topbar-household-info", "children"),
    Output("topbar-connection-status", "children"),
    Output("notifications-body", "children"),
    Output("page-content", "children"),
    Input("url", "pathname"),
    Input("global-settings-refresh", "data"),
    Input("auth-session-store", "data"),
)
def route_and_render(pathname: str, _refresh_tick: int, session_data: dict | None):
    settings = load_settings()
    lang = settings.get("language", "en")
    path = pathname or "/"
    session = session_data or {}
    is_auth = bool(session.get("authenticated"))
    user = session.get("user") or {}

    # Render Login or Registration Portal when on /login, /register, or unauthenticated
    if path == "/register":
        return {"display": "none"}, {"display": "none"}, "Account", "", [], html.Div(), html.Div(), [], render_register()
    if path == "/login" or not is_auth:
        return {"display": "none"}, {"display": "none"}, "Account", "", [], html.Div(), html.Div(), [], render_login()

    res = data_service.get_active_result()

    nav_links = [
        dcc.Link(
            className=f"nw-nav-link {'active' if path == href else ''}",
            href=href,
            children=[
                html.I(className=f"bi {icon}"),
                html.Span(t(label_key, lang), className="nw-nav-label"),
            ],
        )
        for href, label_key, icon in NAV_ITEMS
    ]

    household_info = html.Div(
        [
            html.Div(settings["household_name"], className="fw-semibold", style={"fontSize": "0.95rem", "lineHeight": "1.2"}),
            html.Small(f"Dataset: {settings['active_dataset']} • Tariff: ₹{settings['tariff_inr_per_kwh']:.2f}/kWh", className="text-muted"),
        ]
    )

    conn_pill = html.Span(
        className=f"nw-pill {'nw-pill-demo' if res.is_demo else 'nw-pill-live'}",
        children=[
            html.I(className="bi bi-circle-fill", style={"fontSize": "0.5rem"}),
            html.Span(t("demo_status", lang) if res.is_demo else t("connected", lang)),
        ],
    )

    insights = generate_insights(
        res.predictions_df,
        tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
        high_load_threshold_w=settings["high_load_threshold_w"],
        is_demo=res.is_demo,
        lang=lang,
    )["insights"][:3]
    notif_items = [
        html.Div([html.Strong(i["title"], className="d-block small"), html.Span(i["detail"], className="text-muted small")], className="mb-2 pb-2 border-bottom")
        for i in insights
    ] or [html.Span("No active alerts.", className="small text-muted")]

    routes = {
        "/": render_overview,
        "/live": render_live_monitoring,
        "/appliances": render_appliance_analytics,
        "/history": render_energy_history,
        "/insights": render_ai_insights,
        "/data": render_data_management,
        "/model": render_model_performance,
        "/reports": render_reports,
        "/settings": render_settings,
    }
    page_fn = routes.get(path, render_overview)
    user_label = user.get("full_name", "NEUROFORGE").split(" ")[0]
    user_header = f"{user.get('full_name', 'User')} ({user.get('email', '')})"
    return {}, {}, user_label, user_header, nav_links, household_info, conn_pill, notif_items, page_fn()

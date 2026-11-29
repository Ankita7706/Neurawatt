"""Login and Registration Portal pages for NEURAWATT."""

from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, ctx, dcc, html

from backend.config import save_settings
from backend.services.auth_service import authenticate_user, register_user

ODISHA_DISTRICTS = [
    "Khordha",
    "Cuttack",
    "Puri",
    "Ganjam",
    "Sundargarh",
    "Sambalpur",
    "Balasore",
    "Mayurbhanj",
    "Koraput",
    "Other",
]


def _auth_shell(title: str, subtitle: str, body_children: list) -> html.Div:
    return html.Div(
        className="d-flex align-items-center justify-content-center",
        style={"minHeight": "100vh", "backgroundColor": "#F8FAFC", "padding": "24px"},
        children=[
            html.Div(
                className="nw-card",
                style={"width": "100%", "maxWidth": "460px", "padding": "28px 30px"},
                children=[
                    html.Div(
                        className="d-flex align-items-center gap-2 mb-3",
                        children=[
                            html.Div(html.I(className="bi bi-lightning-charge-fill"), className="nw-brand-icon"),
                            html.Div(
                                [
                                    html.Div("NEURAWATT", className="nw-brand-title"),
                                    html.Div("Edge AI NILM Energy Portal", className="nw-brand-sub"),
                                ]
                            ),
                        ],
                    ),
                    html.H4(title, className="fw-bold mb-1", style={"color": "#0F172A"}),
                    html.P(subtitle, className="text-muted small mb-4"),
                    *body_children,
                ],
            )
        ],
    )


def render_login() -> html.Div:
    """Render the NEURAWATT Login page."""
    return _auth_shell(
        "Sign in to NEURAWATT",
        "Access your household NILM energy dashboard and appliance insights.",
        [
            html.Div(id="login-feedback"),
            dbc.Label("Email Address", className="small fw-semibold"),
            dbc.Input(
                id="login-email",
                type="email",
                placeholder="e.g., demo@neurawatt.in",
                className="mb-3",
            ),
            dbc.Label("Password", className="small fw-semibold"),
            dbc.Input(
                id="login-password",
                type="password",
                placeholder="Enter your password",
                className="mb-3",
            ),
            dbc.Button(
                "Sign In",
                id="btn-login-submit",
                color="success",
                className="w-100 mb-2 fw-semibold",
            ),
            dbc.Button(
                [html.I(className="bi bi-lightning me-1"), "Quick Demo Sign In"],
                id="btn-login-demo",
                color="light",
                className="w-100 mb-3 border",
            ),
            html.Div(
                className="p-2 rounded bg-light border small text-muted mb-3",
                children=[
                    html.Strong("Demo Account: "),
                    html.Span("demo@neurawatt.in / neurawatt123"),
                ],
            ),
            html.Div(
                className="text-center small",
                children=[
                    html.Span("New household? "),
                    dcc.Link("Create an Account", href="/register", className="text-success fw-semibold"),
                ],
            ),
        ],
    )


def render_register() -> html.Div:
    """Render the NEURAWATT Registration Portal."""
    return _auth_shell(
        "Household Registration Portal",
        "Register your smart meter profile to start monitoring appliance-level energy.",
        [
            html.Div(id="register-feedback"),
            dbc.Label("Full Name", className="small fw-semibold"),
            dbc.Input(id="reg-name", type="text", placeholder="e.g., Ankita Dutta", className="mb-2"),
            dbc.Label("Email Address", className="small fw-semibold"),
            dbc.Input(id="reg-email", type="email", placeholder="name@example.com", className="mb-2"),
            dbc.Row(
                className="g-2 mb-2",
                children=[
                    dbc.Col(
                        md=7,
                        children=[
                            dbc.Label("Household / Meter Name", className="small fw-semibold"),
                            dbc.Input(id="reg-household", type="text", placeholder="Bhubaneswar Home #02"),
                        ],
                    ),
                    dbc.Col(
                        md=5,
                        children=[
                            dbc.Label("District", className="small fw-semibold"),
                            dbc.Select(
                                id="reg-district",
                                options=[{"label": d, "value": d} for d in ODISHA_DISTRICTS],
                                value="Khordha",
                            ),
                        ],
                    ),
                ],
            ),
            dbc.Row(
                className="g-2 mb-3",
                children=[
                    dbc.Col(
                        md=6,
                        children=[
                            dbc.Label("Password", className="small fw-semibold"),
                            dbc.Input(id="reg-password", type="password", placeholder="Min 6 characters"),
                        ],
                    ),
                    dbc.Col(
                        md=6,
                        children=[
                            dbc.Label("Confirm Password", className="small fw-semibold"),
                            dbc.Input(id="reg-confirm", type="password", placeholder="Repeat password"),
                        ],
                    ),
                ],
            ),
            dbc.Button(
                "Create Account",
                id="btn-register-submit",
                color="success",
                className="w-100 mb-3 fw-semibold",
            ),
            html.Div(
                className="text-center small",
                children=[
                    html.Span("Already have an account? "),
                    dcc.Link("Sign In", href="/login", className="text-success fw-semibold"),
                ],
            ),
        ],
    )


@callback(
    Output("login-feedback", "children"),
    Output("auth-session-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input("btn-login-submit", "n_clicks"),
    Input("btn-login-demo", "n_clicks"),
    State("login-email", "value"),
    State("login-password", "value"),
    prevent_initial_call=True,
)
def handle_login(submit_clicks, demo_clicks, email, password):
    triggered = ctx.triggered_id
    if triggered == "btn-login-demo":
        ok, msg, user = authenticate_user("demo@neurawatt.in", "neurawatt123")
    else:
        ok, msg, user = authenticate_user(email or "", password or "")

    if not ok or not user:
        return dbc.Alert(msg, color="danger", className="py-2 small"), dash.no_update, dash.no_update

    save_settings({"household_name": user.get("household_name", "Bhubaneswar Smart Home #01")})
    return (
        dbc.Alert("Login successful! Redirecting...", color="success", className="py-2 small"),
        {"authenticated": True, "user": user},
        "/",
    )


@callback(
    Output("register-feedback", "children"),
    Output("auth-session-store", "data", allow_duplicate=True),
    Output("url", "pathname", allow_duplicate=True),
    Input("btn-register-submit", "n_clicks"),
    State("reg-name", "value"),
    State("reg-email", "value"),
    State("reg-household", "value"),
    State("reg-district", "value"),
    State("reg-password", "value"),
    State("reg-confirm", "value"),
    prevent_initial_call=True,
)
def handle_register(n_clicks, full_name, email, household, district, password, confirm):
    if (password or "") != (confirm or ""):
        return dbc.Alert("Passwords do not match.", color="danger", className="py-2 small"), dash.no_update, dash.no_update

    ok, msg, user = register_user(
        full_name=full_name or "",
        email=email or "",
        password=password or "",
        household_name=household or "My Smart Home",
        district=district or "Khordha",
    )
    if not ok or not user:
        return dbc.Alert(msg, color="danger", className="py-2 small"), dash.no_update, dash.no_update

    save_settings({"household_name": user.get("household_name", "My Smart Home")})
    return (
        dbc.Alert("Account created! Redirecting to dashboard...", color="success", className="py-2 small"),
        {"authenticated": True, "user": user},
        "/",
    )

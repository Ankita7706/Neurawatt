"""Reusable UI components and Plotly figure helpers for NEURAWATT."""

from __future__ import annotations

from typing import Any, Dict, Optional

import dash_bootstrap_components as dbc
from dash import html

from backend.i18n import t


def format_power(watts: float, unit: str = "W") -> str:
    """Format power in W or kW according to user settings."""
    if unit == "kW":
        return f"{watts / 1000.0:.2f} kW"
    return f"{watts:,.0f} W"


def demo_mode_banner(is_demo: bool, lang: str = "en") -> html.Div:
    """Render a prominent banner whenever Demonstration Mode is active."""
    if not is_demo:
        return html.Div()
    return html.Div(
        className="nw-demo-banner",
        children=[
            html.Div(
                [
                    html.I(className="bi bi-info-circle-fill me-2"),
                    html.Strong(f"{t('demo_badge', lang)}: "),
                    html.Span(t("demo_banner", lang)),
                ]
            ),
        ],
    )


def kpi_card(
    title: str,
    value: str,
    subtitle: str,
    icon_class: str,
    accent_color: str = "#16A34A",
    badge_text: Optional[str] = None,
) -> html.Div:
    """Render a clean KPI summary card."""
    return html.Div(
        className="nw-card",
        children=[
            html.Div(
                className="d-flex justify-content-between align-items-start",
                children=[
                    html.Div(title, className="nw-kpi-label"),
                    html.Div(
                        html.I(className=f"bi {icon_class}"),
                        style={
                            "width": "34px",
                            "height": "34px",
                            "borderRadius": "8px",
                            "backgroundColor": f"{accent_color}18",
                            "color": accent_color,
                            "display": "flex",
                            "alignItems": "center",
                            "justifyContent": "center",
                            "fontSize": "1rem",
                        },
                    ),
                ],
            ),
            html.Div(value, className="nw-kpi-value"),
            html.Div(
                className="d-flex align-items-center justify-content-between gap-2",
                children=[
                    html.Span(subtitle, className="nw-kpi-sub"),
                    dbc.Badge(badge_text, color="light", text_color="dark", className="border")
                    if badge_text
                    else html.Span(),
                ],
            ),
        ],
    )


def base_plotly_layout(title: str = "", height: int = 330) -> Dict[str, Any]:
    """Consistent Plotly chart layout matching NEURAWATT's smart-grid aesthetic."""
    return {
        "title": {
            "text": title,
            "font": {"size": 14, "color": "#0F172A"},
            "x": 0.01,
            "y": 0.97,
            "yanchor": "top",
        }
        if title
        else None,
        "height": height,
        "margin": {"l": 52, "r": 20, "t": 44 if title else 18, "b": 72},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": "#334155", "size": 12},
        "xaxis": {"gridcolor": "#F1F5F9", "zerolinecolor": "#E2E8F0", "automargin": True},
        "yaxis": {"gridcolor": "#F1F5F9", "zerolinecolor": "#E2E8F0", "automargin": True},
        "hovermode": "x unified",
        "legend": {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    }

"""Flask REST endpoints for NEURAWATT data, analytics, uploads, settings, and reports."""

from __future__ import annotations

import io
from flask import Blueprint, Response, jsonify, request
import pandas as pd

from backend.analytics.energy_analytics import (
    compute_appliance_breakdown,
    compute_historical_aggregations,
    compute_overview_kpis,
)
from backend.analytics.insights_engine import generate_insights
from backend.config import load_settings, save_settings
from backend.services.auth_service import authenticate_user, register_user
from backend.services.data_service import data_service
from backend.services.report_service import generate_report_csv, generate_report_pdf

api_bp = Blueprint("neurawatt_api", __name__, url_prefix="/api")


@api_bp.route("/health", methods=["GET"])
def health():
    res = data_service.get_active_result()
    return jsonify(
        {
            "status": "ok",
            "mode": res.mode,
            "is_demo": res.is_demo,
            "model_available": res.model_available,
            "datasets": data_service.list_datasets(),
        }
    )


@api_bp.route("/overview", methods=["GET"])
def get_overview():
    settings = load_settings()
    res = data_service.get_active_result()
    kpis = compute_overview_kpis(res.predictions_df, settings["tariff_inr_per_kwh"], settings["language"])
    breakdown = compute_appliance_breakdown(res.predictions_df, settings["tariff_inr_per_kwh"], settings["language"])
    return jsonify(
        {
            "is_demo": res.is_demo,
            "status_label": res.status_label,
            "kpis": kpis,
            "appliances": breakdown,
            "estimate_disclaimer": "Estimated cost based on configured tariff; not an official utility bill.",
        }
    )


@api_bp.route("/appliances", methods=["GET"])
def get_appliances():
    settings = load_settings()
    res = data_service.get_active_result()
    breakdown = compute_appliance_breakdown(res.predictions_df, settings["tariff_inr_per_kwh"], settings["language"])
    return jsonify({"is_demo": res.is_demo, "appliances": breakdown})


@api_bp.route("/history", methods=["GET"])
def get_history():
    granularity = request.args.get("granularity", "daily")
    if granularity not in ("daily", "weekly", "monthly"):
        return jsonify({"error": "Invalid granularity. Use daily, weekly, or monthly."}), 400
    res = data_service.get_active_result()
    aggs = compute_historical_aggregations(res.predictions_df)
    frame = aggs[granularity].copy()
    if not frame.empty:
        frame["timestamp"] = frame["timestamp"].astype(str)
    return jsonify({"is_demo": res.is_demo, "granularity": granularity, "records": frame.to_dict(orient="records")})


@api_bp.route("/insights", methods=["GET"])
def get_insights():
    settings = load_settings()
    res = data_service.get_active_result()
    data = generate_insights(
        res.predictions_df,
        tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
        high_load_threshold_w=settings["high_load_threshold_w"],
        is_demo=res.is_demo,
        lang=settings["language"],
    )
    return jsonify({"is_demo": res.is_demo, **data})


@api_bp.route("/model/status", methods=["GET"])
def get_model_status():
    settings = load_settings()
    res = data_service.get_active_result()
    status = data_service.engine.get_model_status(settings.get("model_backend", "demo"))
    return jsonify(
        {
            **status,
            "is_demo": res.is_demo,
            "latency_ms": res.latency_ms,
            "last_inference_ts": res.last_inference_ts,
            "metrics": res.metrics,
        }
    )


@api_bp.route("/settings", methods=["GET", "POST"])
def handle_settings():
    if request.method == "GET":
        return jsonify(load_settings())
    payload = request.get_json(silent=True) or {}
    updated = save_settings(payload)
    data_service._inference_cache.clear()
    return jsonify(updated)


@api_bp.route("/upload", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"error": "No file field provided"}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400
    try:
        raw_df = pd.read_csv(io.BytesIO(file.read()))
        adapter = request.form.get("adapter", "auto")
        dataset_id, report, meta = data_service.register_dataframe(file.filename.rsplit(".", 1)[0], raw_df, adapter=adapter)
        return jsonify({"dataset_id": dataset_id, "validation": report, "meta": meta})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@api_bp.route("/reports/download", methods=["GET"])
def download_report():
    report_type = request.args.get("type", "daily")
    fmt = request.args.get("format", "csv").lower()
    if report_type not in ("daily", "weekly", "monthly", "appliance", "cost"):
        return jsonify({"error": "Invalid report type"}), 400

    settings = load_settings()
    res = data_service.get_active_result()
    if fmt == "pdf":
        data = generate_report_pdf(
            res.predictions_df,
            report_type=report_type,  # type: ignore[arg-type]
            tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
            household_name=settings["household_name"],
            is_demo=res.is_demo,
        )
        return Response(
            data,
            mimetype="application/pdf",
            headers={"Content-Disposition": f"attachment; filename=neurawatt_{report_type}_report.pdf"},
        )

    data = generate_report_csv(
        res.predictions_df,
        report_type=report_type,  # type: ignore[arg-type]
        tariff_inr_per_kwh=settings["tariff_inr_per_kwh"],
        household_name=settings["household_name"],
        is_demo=res.is_demo,
    )
    return Response(
        data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=neurawatt_{report_type}_report.csv"},
    )


@api_bp.route("/auth/register", methods=["POST"])
def api_register():
    payload = request.get_json(silent=True) or {}
    ok, msg, user = register_user(
        full_name=payload.get("full_name", ""),
        email=payload.get("email", ""),
        password=payload.get("password", ""),
        household_name=payload.get("household_name", "My Smart Home"),
        district=payload.get("district", "Khordha"),
    )
    return jsonify({"success": ok, "message": msg, "user": user}), (201 if ok else 400)


@api_bp.route("/auth/login", methods=["POST"])
def api_login():
    payload = request.get_json(silent=True) or {}
    ok, msg, user = authenticate_user(
        email=payload.get("email", ""),
        password=payload.get("password", ""),
    )
    return jsonify({"success": ok, "message": msg, "user": user}), (200 if ok else 401)

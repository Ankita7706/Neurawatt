"""End-to-end unit and integration tests for NEURAWATT."""

from __future__ import annotations

import pandas as pd

from backend.analytics.energy_analytics import compute_appliance_breakdown, compute_overview_kpis
from backend.analytics.insights_engine import generate_insights
from backend.data_processing.adapters import adapt_dataset
from backend.data_processing.preprocessor import create_sliding_windows, normalize_signal, validate_and_clean
from backend.data_processing.sample_generator import generate_demo_household_data
from backend.inference.engine import NILMInferenceEngine
from backend.services.auth_service import authenticate_user, register_user
from backend.services.report_service import generate_report_csv, generate_report_pdf
from frontend.dashboard.app import create_app


def test_sample_generator_and_kpis():
    df = generate_demo_household_data(days=3, freq_minutes=5, seed=7)
    assert len(df) == 3 * 24 * 12
    assert "aggregate_power_w" in df.columns
    kpis = compute_overview_kpis(df, tariff_inr_per_kwh=6.0)
    assert kpis["today_energy_kwh"] > 0
    assert kpis["est_monthly_bill_inr"] > 0
    breakdown = compute_appliance_breakdown(df, tariff_inr_per_kwh=6.0)
    assert len(breakdown) == 8
    assert abs(sum(b["share_pct"] for b in breakdown) - 100.0) < 1.0


def test_adapters_and_preprocessing():
    raw_redd = pd.DataFrame(
        {
            "unix_timestamp": [1700000000 + i * 300 for i in range(120)],
            "mains": [450.0 + (i % 10) * 20 for i in range(120)],
            "fridge": [150.0 for _ in range(120)],
            "washer_dryer": [10.0 for _ in range(120)],
        }
    )
    adapted, meta = adapt_dataset(raw_redd, adapter="auto")
    assert meta["adapter_used"] == "redd"
    assert "gt_refrigerator" in adapted.columns
    cleaned, report = validate_and_clean(adapted)
    assert report.valid_rows == 120

    norm_z, _ = normalize_signal(cleaned["aggregate_power_w"].to_numpy(), method="zscore")
    win59 = create_sliding_windows(norm_z, window_size=59)
    win99 = create_sliding_windows(norm_z, window_size=99)
    assert win59.shape == (120, 59)
    assert win99.shape == (120, 99)


def test_inference_demo_honesty_and_gt_metrics():
    engine = NILMInferenceEngine()
    df = generate_demo_household_data(days=1, freq_minutes=5, seed=11)
    res_no_gt = engine.run(df, requested_backend="demo")
    assert res_no_gt.is_demo is True
    assert res_no_gt.metrics is None

    df["gt_refrigerator"] = df["refrigerator"] + 5.0
    res_with_gt = engine.run(df, requested_backend="demo")
    assert res_with_gt.metrics is not None
    assert res_with_gt.metrics["overall_mae_w"] == 5.0


def test_insights_and_reports():
    df = generate_demo_household_data(days=2, freq_minutes=5, seed=5)
    ins = generate_insights(df, tariff_inr_per_kwh=5.8, is_demo=True)
    assert len(ins["insights"]) >= 3
    csv_bytes = generate_report_csv(df, "daily", 5.8, "Test Home", is_demo=True)
    pdf_bytes = generate_report_pdf(df, "daily", 5.8, "Test Home", is_demo=True)
    assert b"Refrigerator" in csv_bytes
    assert pdf_bytes.startswith(b"%PDF")


def test_dash_and_api_routes():
    app = create_app()
    client = app.server.test_client()

    for endpoint in ("/api/health", "/api/overview", "/api/appliances", "/api/history", "/api/insights", "/api/model/status", "/api/settings"):
        resp = client.get(endpoint)
        assert resp.status_code == 200, f"{endpoint} returned {resp.status_code}"

    dl_csv = client.get("/api/reports/download?type=daily&format=csv")
    assert dl_csv.status_code == 200
    dl_pdf = client.get("/api/reports/download?type=daily&format=pdf")
    assert dl_pdf.status_code == 200


def test_auth_registration_and_login():
    ok_demo, _, demo_user = authenticate_user("demo@neurawatt.in", "neurawatt123")
    assert ok_demo is True
    assert demo_user is not None

    import uuid

    unique_email = f"user_{uuid.uuid4().hex[:8]}@example.com"
    ok_reg, _, reg_user = register_user("Test User", unique_email, "secret123", "Cuttack Home", "Cuttack")
    assert ok_reg is True
    assert reg_user is not None

    ok_login, _, _ = authenticate_user(unique_email, "secret123")
    assert ok_login is True
    ok_bad, _, _ = authenticate_user(unique_email, "wrongpass")
    assert ok_bad is False

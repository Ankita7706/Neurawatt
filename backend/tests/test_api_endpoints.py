"""End-to-end FastAPI endpoint and validation tests."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from app.main import create_app


def test_full_api_workflow_and_validation(isolated_env) -> None:
    app = create_app()
    with TestClient(app) as client:
        # 1. Health
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # 2. Inference before training returns explicit not_trained state
        inf_untrained = client.post(
            "/api/v1/inference/disaggregate",
            json={"aggregate_power_watts": [120.0, 125.0, 130.0]},
        )
        assert inf_untrained.status_code == 200
        assert inf_untrained.json()["status"] == "not_trained"

        # 3. Validation error on negative power
        bad_inf = client.post(
            "/api/v1/inference/disaggregate",
            json={"aggregate_power_watts": [100.0, -25.0, 120.0]},
        )
        assert bad_inf.status_code == 422

        # 4. Generate synthetic dataset
        gen_resp = client.post(
            "/api/v1/datasets/generate-synthetic",
            json={
                "name": "api_test_synth",
                "household_profile": "small",
                "scenario_type": "household_profile",
                "household_count": 3,
                "duration_seconds": 2400,
                "sampling_seconds": 6,
                "noise_level": "low",
                "seed": 42,
            },
        )
        assert gen_resp.status_code == 200, gen_resp.text
        ds_id = gen_resp.json()["dataset_id"]

        # 5. List & validate & process dataset
        assert client.get("/api/v1/datasets").status_code == 200
        assert client.get(f"/api/v1/datasets/{ds_id}").status_code == 200
        assert client.post("/api/v1/datasets/validate", json={"dataset_id": ds_id}).status_code == 200

        proc_resp = client.post(
            "/api/v1/datasets/process",
            json={
                "dataset_id": ds_id,
                "sampling_seconds": 6,
                "window_length": 59,
                "stride": 5,
                "normalization_method": "minmax",
            },
        )
        assert proc_resp.status_code == 200, proc_resp.text
        assert proc_resp.json()["split_sizes"]["train"] > 0

        # 6. Train model
        train_resp = client.post(
            "/api/v1/models/train",
            json={
                "dataset_id": ds_id,
                "architecture": "cnn1d",
                "epochs": 3,
                "batch_size": 8,
            },
        )
        assert train_resp.status_code == 200, train_resp.text
        model_id = train_resp.json()["model_id"]

        assert client.get("/api/v1/models").status_code == 200
        assert client.get(f"/api/v1/models/{model_id}").status_code == 200
        met_resp = client.get(f"/api/v1/models/{model_id}/metrics")
        assert met_resp.status_code == 200
        assert met_resp.json()["status"] == "evaluated"

        # 7. Disaggregate inference with trained model
        inf_resp = client.post(
            "/api/v1/inference/disaggregate",
            json={
                "aggregate_power_watts": [130.0] * 70,
                "sampling_rate_hz": 1.0 / 6.0,
                "model_id": model_id,
            },
        )
        assert inf_resp.status_code == 200, inf_resp.text
        body = inf_resp.json()
        assert body["status"] == "ok"
        assert len(body["predictions"]) > 0

        # 8. Simulation lifecycle
        sim_start = client.post(
            "/api/v1/simulation/start",
            json={"household_profile": "small", "duration_seconds": 300, "sampling_seconds": 6, "speed": 20.0},
        )
        assert sim_start.status_code == 200
        assert sim_start.json()["is_simulation"] is True
        time.sleep(0.2)
        assert client.get("/api/v1/simulation/latest").json()["status"] == "ok"
        assert len(client.get("/api/v1/simulation/history").json()["history"]) >= 1
        assert client.post("/api/v1/simulation/stop").json()["running"] is False

        # 9. Analytics endpoints
        assert client.get("/api/v1/analytics/summary").json()["inference_count"] >= 1
        en_resp = client.post(
            "/api/v1/analytics/energy",
            json={
                "aggregate_power_watts": [1000.0] * 600,
                "sampling_seconds": 6.0,
                "appliance_power_watts": {"refrigerator": [150.0] * 600},
            },
        )
        assert en_resp.status_code == 200
        assert abs(en_resp.json()["total_energy_kwh"] - 1.0) < 1e-3

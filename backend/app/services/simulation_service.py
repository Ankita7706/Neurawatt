"""Simulated real-time household stream service for NEURAWATT."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.data.synthetic.household_generator import generate_household_timeline
from app.database.models import Model, SimulationSession
import app.database.session as db_session
from app.services.inference_service import run_disaggregation_inference


class HouseholdSimulator:
    """Thread-safe simulated household stream with optional live AI disaggregation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._paused = False
        self._thread: Optional[threading.Thread] = None
        self._session_id: Optional[str] = None
        self._profile = "medium"
        self._speed = 1.0
        self._seed = 42
        self._sampling_seconds = 6
        self._appliances: List[str] = []
        self._records: List[Dict[str, Any]] = []
        self._cursor = 0
        self._history: List[Dict[str, Any]] = []
        self._model_id: Optional[str] = None

    def start(
        self,
        db: Session,
        household_profile: str = "medium",
        duration_seconds: int = 3600,
        sampling_seconds: int = 6,
        speed: float = 5.0,
        seed: int = 42,
        appliances: Optional[List[str]] = None,
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.stop(db)

        gen = generate_household_timeline(
            household_id=f"sim_{household_profile}",
            profile_name=household_profile,
            duration_seconds=duration_seconds,
            sampling_seconds=sampling_seconds,
            appliances=appliances,
            noise_level="low",
            seed=seed,
        )

        # Convert DataFrame + state DataFrame to compact list of step dicts
        df = gen.dataframe
        sdf = gen.state_dataframe
        records: List[Dict[str, Any]] = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            srow = sdf.iloc[idx]
            app_power = {a: float(row[a]) for a in gen.appliance_columns}
            app_states = {a: str(srow[f"{a}_state"]) for a in gen.appliance_columns}
            records.append(
                {
                    "step": idx,
                    "timestamp": str(row["timestamp"]),
                    "aggregate_watts": float(row["aggregate_active_power"]),
                    "ground_truth_appliances_watts": app_power,
                    "ground_truth_states": app_states,
                    "is_simulation": True,
                }
            )

        session_id = f"sim_{uuid.uuid4().hex[:8]}"
        db.add(
            SimulationSession(
                id=session_id,
                household_profile=household_profile,
                status="running",
                speed=speed,
                seed=seed,
                is_simulation=True,
                appliances_json=gen.appliance_columns,
                started_at=datetime.now(timezone.utc),
            )
        )
        db.commit()

        with self._lock:
            self._session_id = session_id
            self._profile = household_profile
            self._speed = max(0.1, speed)
            self._seed = seed
            self._sampling_seconds = sampling_seconds
            self._appliances = list(gen.appliance_columns)
            self._records = records
            self._cursor = 0
            self._history = []
            self._model_id = model_id
            self._running = True
            self._paused = False

            # Immediately emit first sample so /latest works immediately after /start
            if self._records:
                self._history.append(self._enrich_step(self._records[0], db))
                self._cursor = 1

            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="neurawatt-sim")
            self._thread.start()

        return self.status()

    def _enrich_step(self, step_data: Dict[str, Any], db: Session) -> Dict[str, Any]:
        enriched = dict(step_data)
        # Check if a trained model is available
        has_model = (
            db.query(Model).filter(Model.id == self._model_id).first() is not None
            if self._model_id
            else db.query(Model).first() is not None
        )
        if has_model and len(self._history) >= 1:
            agg_window = [h["aggregate_watts"] for h in self._history[-99:]] + [step_data["aggregate_watts"]]
            inf = run_disaggregation_inference(
                db=db,
                aggregate_power_watts=agg_window,
                sampling_rate_hz=1.0 / self._sampling_seconds,
                model_id=self._model_id,
            )
            if inf["status"] == "ok":
                enriched["ai_predictions_watts"] = {k: v[-1] for k, v in inf["predictions"].items()}
                enriched["inference_mode"] = "ai_model"
                enriched["model_id"] = inf["model_metadata"]["model_id"]
                return enriched

        enriched["ai_predictions_watts"] = None
        enriched["inference_mode"] = "demonstration_ground_truth_only_no_trained_model"
        return enriched

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    break
                paused = self._paused
                speed = self._speed
                cursor = self._cursor
                total = len(self._records)

            if paused:
                time.sleep(0.1)
                continue

            if cursor >= total:
                with self._lock:
                    self._running = False
                break

            db = db_session.SessionLocal()
            try:
                with self._lock:
                    if not self._running or self._cursor >= len(self._records):
                        break
                    rec = self._records[self._cursor]
                    enriched = self._enrich_step(rec, db)
                    self._history.append(enriched)
                    if len(self._history) > 2000:
                        self._history = self._history[-2000:]
                    self._cursor += 1
            finally:
                db.close()

            time.sleep(max(0.05, 1.0 / speed))

    def stop(self, db: Optional[Session] = None) -> Dict[str, Any]:
        with self._lock:
            self._running = False
            self._paused = False
            sid = self._session_id
        if db is not None and sid is not None:
            row = db.query(SimulationSession).filter(SimulationSession.id == sid).first()
            if row:
                row.status = "stopped"
                row.stopped_at = datetime.now(timezone.utc)
                db.commit()
        return self.status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                self._paused = True
        return self.status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                self._paused = False
        return self.status()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "session_id": self._session_id,
                "is_simulation": True,
                "running": self._running,
                "paused": self._paused,
                "household_profile": self._profile,
                "speed": self._speed,
                "seed": self._seed,
                "appliances": self._appliances,
                "steps_emitted": len(self._history),
                "total_steps": len(self._records),
            }

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._history[-1] if self._history else None

    def history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history[-limit:])


_simulator: Optional[HouseholdSimulator] = None


def get_simulator() -> HouseholdSimulator:
    global _simulator
    if _simulator is None:
        _simulator = HouseholdSimulator()
    return _simulator

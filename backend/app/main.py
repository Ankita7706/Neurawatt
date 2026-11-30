"""FastAPI application entrypoint for NEURAWATT."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_v1_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.database.models import Appliance
import app.database.session as db_session
from app.schemas.appliance import DEFAULT_APPLIANCE_TAXONOMY


def _seed_appliances() -> None:
    db = db_session.SessionLocal()
    try:
        for app_def in DEFAULT_APPLIANCE_TAXONOMY:
            existing = db.query(Appliance).filter(Appliance.appliance_id == app_def.appliance_id).first()
            if existing is None:
                db.add(
                    Appliance(
                        appliance_id=app_def.appliance_id,
                        canonical_name=app_def.canonical_name,
                        display_name=app_def.display_name,
                        category=app_def.category,
                        operational_type=app_def.operational_type.value,
                        rated_power_range_watts=list(app_def.rated_power_range_watts),
                        typical_operating_power_range=list(app_def.typical_operating_power_range),
                        standby_power_range=list(app_def.standby_power_range),
                        configuration_json=app_def.configuration,
                    )
                )
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    settings = get_settings()
    settings.ensure_directories()
    db_session.init_db()
    _seed_appliances()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="NEURAWATT NILM Backend",
        version=settings.version,
        description="Edge AI Non-Intrusive Load Monitoring (NILM) Dataset, Training, Inference & Simulation API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def limit_request_size(request: Request, call_next):
        content_length = request.headers.get("content-length")
        max_bytes = settings.max_upload_mb * 1024 * 1024
        if content_length and int(content_length) > max_bytes:
            return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
        return await call_next(request)

    app.include_router(api_v1_router)
    return app


app = create_app()

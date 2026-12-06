"""
VoiceGuard AI FastAPI Application Entrypoint.

Wires configuration, database initialization, verification pipeline,
REST API routers, structured error handling, and the frontend dashboard.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.conversations import router as conversations_router
from src.api.dashboard import router as dashboard_router
from src.api.violations import router as violations_router
from src.config import BASE_DIR, get_settings
from src.database.database import SessionLocal, init_db
from src.database.models import ConversationRecord
from src.services.pipeline import VoiceGuardPipeline


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def seed_sample_data_if_empty(pipeline: VoiceGuardPipeline) -> None:
    """
    Load simulated sample conversations on first launch when the database is empty.
    Uses idempotency keys so repeated invocations never duplicate records.
    """
    sample_file = BASE_DIR / "sample_data" / "conversations.json"
    if not sample_file.exists():
        return

    db = SessionLocal()
    try:
        existing_count = db.query(ConversationRecord).count()
        if existing_count > 0:
            return
        payload = json.loads(sample_file.read_text(encoding="utf-8"))
        items = payload.get("conversations", payload) if isinstance(payload, dict) else payload
        if isinstance(items, list) and items:
            pipeline.process_batch(db, items)
    except Exception as exc:
        logging.getLogger("voiceguard.startup").warning("Sample data seeding skipped: %s", exc)
    finally:
        db.close()


def create_app(*, auto_seed: bool = True) -> FastAPI:
    """Create and configure the VoiceGuard AI FastAPI application."""
    settings = get_settings()
    _configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        init_db()
        if getattr(app.state, "pipeline", None) is None:
            app.state.pipeline = VoiceGuardPipeline()
        if auto_seed:
            seed_sample_data_if_empty(app.state.pipeline)
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "VoiceGuard AI: Automated safety monitoring, PII redaction, deterministic policy "
            "verification, explainable risk scoring, and invariant auditing for AI voice agents."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Ensure pipeline is available even when TestClient invokes without lifespan or overrides
    app.state.pipeline = VoiceGuardPipeline()

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "INVALID_REQUEST_PAYLOAD",
                "message": "Request validation failed.",
                "details": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict):
            content = detail
        else:
            content = {"error_code": f"HTTP_{exc.status_code}", "message": str(detail)}
        return JSONResponse(status_code=exc.status_code, content=content)

    app.include_router(conversations_router)
    app.include_router(violations_router)
    app.include_router(dashboard_router)

    frontend_dir = Path(BASE_DIR) / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_dashboard() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()

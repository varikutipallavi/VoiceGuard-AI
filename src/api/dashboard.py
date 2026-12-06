"""
Dashboard compliance analytics and system health endpoints.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.config import get_settings
from src.database.database import get_db
from src.services.report_generator import ReportGenerator


router = APIRouter(prefix="/api/v1", tags=["Dashboard & Health"])


@router.get(
    "/dashboard/summary",
    summary="Get aggregated compliance metrics, distributions, and daily summaries",
)
def get_dashboard_summary(
    severity: str | None = Query(default=None),
    category: str | None = Query(default=None),
    risk_category: str | None = Query(default=None),
    date: str | None = Query(default=None, description="UTC date YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return live aggregated KPIs and distribution data computed from the database."""
    return ReportGenerator.build_dashboard_summary(
        db,
        severity=severity,
        category=category,
        risk_category=risk_category,
        date_filter=date,
    )


@router.get(
    "/health",
    summary="Health check for API, database connectivity, and loaded verification engines",
)
def health_check(
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Report service readiness and engine configuration."""
    settings = get_settings()
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    pipeline = getattr(request.app.state, "pipeline", None)
    rules_count = len(pipeline.policy_engine.rules) if pipeline else 0

    return {
        "status": "healthy" if db_ok and rules_count > 0 else "degraded",
        "service": settings.app_name,
        "version": settings.app_version,
        "database_connected": db_ok,
        "policy_rules_loaded": rules_count,
        "ml_advisor_enabled": settings.enable_ml_advisor,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

"""
Policy violation listing and filtering endpoint.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from src.database.database import get_db
from src.database.models import ConversationRecord, ViolationRecord


router = APIRouter(prefix="/api/v1/violations", tags=["Violations"])


@router.get(
    "",
    summary="List detected policy violations with pagination and filtering",
)
def list_violations(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    severity: str | None = Query(default=None),
    category: str | None = Query(default=None),
    rule_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    date: str | None = Query(default=None, description="UTC date YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return paginated masked policy violations across audited conversations."""
    query = db.query(ViolationRecord)

    if severity:
        query = query.filter(ViolationRecord.severity == severity.upper())
    if category:
        query = query.filter(ViolationRecord.category == category.upper())
    if rule_id:
        query = query.filter(ViolationRecord.rule_id == rule_id.upper())
    if conversation_id:
        query = query.filter(ViolationRecord.conversation_id == conversation_id)
    if date:
        conv_sub = db.query(ConversationRecord.conversation_id).filter(
            ConversationRecord.ingested_date == date
        )
        query = query.filter(ViolationRecord.conversation_id.in_(conv_sub))

    total = query.count()
    rows = (
        query.order_by(desc(ViolationRecord.timestamp))
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    items = [
        {
            "violation_id": v.violation_id,
            "conversation_id": v.conversation_id,
            "rule_id": v.rule_id,
            "rule_name": v.rule_name,
            "category": v.category,
            "severity": v.severity,
            "explanation": v.explanation,
            "evidence_span": v.evidence_span,
            "turn_index": v.turn_index,
            "timestamp": v.timestamp.isoformat(),
        }
        for v in rows
    ]
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items,
    }

"""
Conversation ingestion, batch processing, listing, and audit report endpoints.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from src.api.schemas import BatchConversationRequest, ConversationCreateRequest
from src.database.database import get_db
from src.database.models import ConversationRecord, ViolationRecord
from src.engines.ingestion_engine import IngestionValidationError
from src.services.pipeline import VoiceGuardPipeline
from src.services.report_generator import ReportGenerator


router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"])


def get_pipeline(request: Request) -> VoiceGuardPipeline:
    return request.app.state.pipeline


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Ingest and verify a single voice-agent conversation",
)
def create_conversation(
    payload: ConversationCreateRequest,
    db: Session = Depends(get_db),
    pipeline: VoiceGuardPipeline = Depends(get_pipeline),
) -> JSONResponse:
    """
    Validate, redact PII, run deterministic policy checks, score risk,
    verify all safety invariants, and persist an auditable result.
    """
    try:
        result = pipeline.process_conversation(db, payload.model_dump())
    except IngestionValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error_code": "VALIDATION_ERROR", "message": str(exc)},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error_code": "PROCESSING_ERROR", "message": str(exc)},
        ) from exc

    if result["processing_status"] == "FAILED":
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error_code": "ENGINE_FAILURE_FAIL_CLOSED",
                "message": result.get("failure_reason") or "Policy/invariant processing failed.",
                "conversation": result,
            },
        )

    http_status = status.HTTP_200_OK if result["is_duplicate"] else status.HTTP_201_CREATED
    return JSONResponse(status_code=http_status, content=result)


@router.post(
    "/batch",
    status_code=status.HTTP_200_OK,
    summary="Ingest and verify a bounded batch of conversations with error isolation",
)
def create_conversations_batch(
    payload: BatchConversationRequest,
    db: Session = Depends(get_db),
    pipeline: VoiceGuardPipeline = Depends(get_pipeline),
) -> dict[str, Any]:
    """
    Process multiple conversation transcripts with per-record error isolation,
    idempotent duplicate handling, and partial batch success.
    """
    try:
        return pipeline.process_batch(db, payload.conversations)
    except IngestionValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"error_code": "BATCH_VALIDATION_ERROR", "message": str(exc)},
        ) from exc


@router.get(
    "",
    summary="List verified conversations with filtering and pagination",
)
def list_conversations(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=200),
    risk_category: str | None = Query(default=None),
    processing_status: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    category: str | None = Query(default=None),
    date: str | None = Query(default=None, description="UTC ingestion date YYYY-MM-DD"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return paginated conversation summaries filtered by compliance criteria."""
    query = db.query(ConversationRecord)

    if risk_category:
        query = query.filter(ConversationRecord.risk_category == risk_category.upper())
    if processing_status:
        query = query.filter(ConversationRecord.processing_status == processing_status.upper())
    if domain:
        query = query.filter(ConversationRecord.domain == domain.lower())
    if date:
        query = query.filter(ConversationRecord.ingested_date == date)

    if severity or category:
        viol_sub = db.query(ViolationRecord.conversation_id)
        if severity:
            viol_sub = viol_sub.filter(ViolationRecord.severity == severity.upper())
        if category:
            viol_sub = viol_sub.filter(ViolationRecord.category == category.upper())
        query = query.filter(ConversationRecord.conversation_id.in_(viol_sub.distinct()))

    total = query.count()
    rows = (
        query.order_by(desc(ConversationRecord.ingested_at))
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    items = [
        VoiceGuardPipeline._serialize_record_summary(row, is_duplicate=False)
        for row in rows
    ]
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items,
    }


@router.get(
    "/{conversation_id}",
    summary="Get summary metadata for a specific conversation",
)
def get_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Retrieve stored compliance summary for a single conversation ID."""
    record = (
        db.query(ConversationRecord)
        .filter(ConversationRecord.conversation_id == conversation_id)
        .first()
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "NOT_FOUND", "message": f"Conversation {conversation_id!r} not found."},
        )
    return VoiceGuardPipeline._serialize_record_summary(record, is_duplicate=False)


@router.get(
    "/{conversation_id}/report",
    summary="Get complete sanitized audit report for a conversation",
)
def get_conversation_report(
    conversation_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """
    Return the full audit report including masked transcript, PII detections,
    policy violations, risk breakdown, invariant checks, and audit event history.
    """
    report = ReportGenerator.build_conversation_report(db, conversation_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error_code": "NOT_FOUND", "message": f"Conversation {conversation_id!r} not found."},
        )
    return report

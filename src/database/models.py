"""
SQLAlchemy ORM models for conversations, PII detections, policy violations,
and immutable audit trail events.

Security Note: Raw PII values are never stored in any table. Only masked values
and irreversible SHA-256 prefixes are persisted.
"""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ConversationRecord(Base):
    """Persisted voice-agent conversation analysis record."""

    __tablename__ = "conversations"

    conversation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    agent_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    channel: Mapped[str] = mapped_column(String(64), nullable=False)
    domain: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    processing_status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    sanitized_turns_json: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)

    pii_confirmed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pii_candidate_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    violation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    has_critical_violation: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    risk_breakdown_json: Mapped[str] = mapped_column(Text, nullable=False)
    invariant_report_json: Mapped[str] = mapped_column(Text, nullable=False)

    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    ingested_date: Mapped[str] = mapped_column(String(10), index=True, nullable=False)

    pii_detections: Mapped[list["PIIDetectionRecord"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    violations: Mapped[list["ViolationRecord"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    audit_events: Mapped[list["AuditEventRecord"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )


class PIIDetectionRecord(Base):
    """Persisted masked PII finding linked to a conversation."""

    __tablename__ = "pii_detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.conversation_id", ondelete="CASCADE"), index=True, nullable=False
    )
    entity_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    subtype: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence_status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    masked_value: Mapped[str] = mapped_column(String(128), nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    span_start: Mapped[int] = mapped_column(Integer, nullable=False)
    span_end: Mapped[int] = mapped_column(Integer, nullable=False)
    value_hash_prefix: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    conversation: Mapped[ConversationRecord] = relationship(back_populates="pii_detections")


class ViolationRecord(Base):
    """Persisted policy violation finding with traceable rule and masked evidence."""

    __tablename__ = "violations"

    violation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.conversation_id", ondelete="CASCADE"), index=True, nullable=False
    )
    rule_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    rule_name: Mapped[str] = mapped_column(String(128), nullable=False)
    category: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_span: Mapped[str] = mapped_column(Text, nullable=False)
    turn_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)

    conversation: Mapped[ConversationRecord] = relationship(back_populates="violations")


class AuditEventRecord(Base):
    """Immutable compliance audit log entry."""

    __tablename__ = "audit_events"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("conversations.conversation_id", ondelete="CASCADE"), index=True, nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, index=True, nullable=False)

    conversation: Mapped[ConversationRecord] = relationship(back_populates="audit_events")


Index("ix_conversations_date_risk", ConversationRecord.ingested_date, ConversationRecord.risk_category)
Index("ix_violations_cat_sev", ViolationRecord.category, ViolationRecord.severity)

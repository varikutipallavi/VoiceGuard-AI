"""
Audit Trail Service.

Constructs immutable, PII-safe audit events with traceable identifiers and
timestamps for every lifecycle stage of conversation verification.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Sequence

from src.database.models import AuditEventRecord
from src.engines.pii_detector import PIIDetector, PIIScanResult
from src.engines.policy_engine import PolicyViolation
from src.engines.risk_detector import RiskAssessment


class AuditService:
    """Builds and persists traceable audit events without exposing raw PII."""

    def __init__(self, pii_detector: PIIDetector | None = None) -> None:
        self._pii_detector = pii_detector or PIIDetector()

    def _sanitize_details(self, details: dict[str, Any]) -> dict[str, Any]:
        """Mask any accidental PII strings inside audit metadata before serialization."""
        sanitized: dict[str, Any] = {}
        for key, value in details.items():
            if isinstance(value, str):
                _, masked = self._pii_detector.scan_text(value)
                sanitized[key] = masked
            elif isinstance(value, dict):
                sanitized[key] = self._sanitize_details(value)
            else:
                sanitized[key] = value
        return sanitized

    def build_event_dicts(
        self,
        *,
        conversation_id: str,
        idempotency_key: str,
        agent_id: str,
        domain: str,
        pii_result: PIIScanResult | None,
        violations: Sequence[PolicyViolation],
        risk_assessment: RiskAssessment | None,
        processing_status: str,
        failure_reason: str | None = None,
        timestamp: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Build structured, masked audit event dictionaries for verification and storage."""
        ts = timestamp or datetime.now(timezone.utc)
        events: list[dict[str, Any]] = [
            {
                "event_id": str(uuid.uuid4()),
                "conversation_id": conversation_id,
                "event_type": "CONVERSATION_INGESTED",
                "actor": "ingestion_engine",
                "details": self._sanitize_details(
                    {
                        "idempotency_key": idempotency_key,
                        "agent_id": agent_id,
                        "domain": domain,
                    }
                ),
                "timestamp": ts,
            }
        ]

        if pii_result is not None:
            events.append(
                {
                    "event_id": str(uuid.uuid4()),
                    "conversation_id": conversation_id,
                    "event_type": "PII_SCANNED",
                    "actor": "pii_detector",
                    "details": {
                        "confirmed_count": pii_result.confirmed_count,
                        "candidate_count": pii_result.candidate_count,
                        "entity_types": sorted({d.entity_type for d in pii_result.detections}),
                    },
                    "timestamp": ts,
                }
            )

        for v in violations:
            events.append(
                {
                    "event_id": str(uuid.uuid4()),
                    "conversation_id": conversation_id,
                    "event_type": "VIOLATION_DETECTED",
                    "actor": "policy_engine",
                    "details": {
                        "violation_id": v.violation_id,
                        "rule_id": v.rule_id,
                        "category": v.category,
                        "severity": v.severity,
                        "turn_index": v.turn_index,
                        "evidence_span": self._pii_detector.scan_text(v.evidence_span)[1],
                    },
                    "timestamp": v.timestamp,
                }
            )

        if risk_assessment is not None:
            events.append(
                {
                    "event_id": str(uuid.uuid4()),
                    "conversation_id": conversation_id,
                    "event_type": "RISK_SCORED",
                    "actor": "risk_scoring_engine",
                    "details": {
                        "risk_score": risk_assessment.risk_score,
                        "risk_category": risk_assessment.risk_category,
                        "has_critical_violation": risk_assessment.has_critical_violation,
                    },
                    "timestamp": ts,
                }
            )

        if processing_status == "COMPLETED":
            events.append(
                {
                    "event_id": str(uuid.uuid4()),
                    "conversation_id": conversation_id,
                    "event_type": "PROCESSING_COMPLETED",
                    "actor": "invariant_checker",
                    "details": {
                        "status": "COMPLETED",
                        "violation_count": len(violations),
                    },
                    "timestamp": ts,
                }
            )
        else:
            events.append(
                {
                    "event_id": str(uuid.uuid4()),
                    "conversation_id": conversation_id,
                    "event_type": "PROCESSING_FAILED",
                    "actor": "pipeline_guard",
                    "details": self._sanitize_details(
                        {
                            "status": "FAILED",
                            "failure_reason": failure_reason or "Unspecified engine failure",
                        }
                    ),
                    "timestamp": ts,
                }
            )

        return events

    @staticmethod
    def to_orm_records(events: Sequence[dict[str, Any]]) -> list[AuditEventRecord]:
        """Convert audit event dictionaries into SQLAlchemy ORM objects."""
        return [
            AuditEventRecord(
                event_id=ev["event_id"],
                conversation_id=ev["conversation_id"],
                event_type=ev["event_type"],
                actor=ev["actor"],
                details_json=json.dumps(ev["details"], default=str),
                timestamp=ev["timestamp"],
            )
            for ev in events
        ]

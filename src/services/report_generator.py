"""
Audit & Compliance Reporting Generator.

Aggregates conversation, violation, PII exposure, failure metrics, and
daily compliance summaries using SQLite queries and Pandas DataFrames.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from src.database.models import (
    AuditEventRecord,
    ConversationRecord,
    PIIDetectionRecord,
    ViolationRecord,
)


class ReportGenerator:
    """Generates dashboard analytics and individual conversation audit reports."""

    @staticmethod
    def build_conversation_report(db: Session, conversation_id: str) -> dict[str, Any] | None:
        """Assemble full sanitized audit report for a single conversation."""
        conv = (
            db.query(ConversationRecord)
            .filter(ConversationRecord.conversation_id == conversation_id)
            .first()
        )
        if conv is None:
            return None

        pii_rows = (
            db.query(PIIDetectionRecord)
            .filter(PIIDetectionRecord.conversation_id == conversation_id)
            .order_by(PIIDetectionRecord.turn_index.asc(), PIIDetectionRecord.span_start.asc())
            .all()
        )
        violation_rows = (
            db.query(ViolationRecord)
            .filter(ViolationRecord.conversation_id == conversation_id)
            .order_by(ViolationRecord.timestamp.asc())
            .all()
        )
        audit_rows = (
            db.query(AuditEventRecord)
            .filter(AuditEventRecord.conversation_id == conversation_id)
            .order_by(AuditEventRecord.timestamp.asc())
            .all()
        )

        return {
            "conversation_id": conv.conversation_id,
            "idempotency_key": conv.idempotency_key,
            "agent_id": conv.agent_id,
            "channel": conv.channel,
            "domain": conv.domain,
            "is_simulated": conv.is_simulated,
            "processing_status": conv.processing_status,
            "failure_reason": conv.failure_reason,
            "ingested_at": conv.ingested_at.isoformat(),
            "processed_at": conv.processed_at.isoformat(),
            "sanitized_turns": json.loads(conv.sanitized_turns_json),
            "pii_detections": [
                {
                    "entity_type": p.entity_type,
                    "subtype": p.subtype,
                    "confidence_status": p.confidence_status,
                    "masked_value": p.masked_value,
                    "turn_index": p.turn_index,
                    "span_start": p.span_start,
                    "span_end": p.span_end,
                    "value_hash_prefix": p.value_hash_prefix,
                }
                for p in pii_rows
            ],
            "violations": [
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
                for v in violation_rows
            ],
            "risk_assessment": {
                "risk_score": conv.risk_score,
                "risk_category": conv.risk_category,
                "has_critical_violation": conv.has_critical_violation,
                "breakdown": json.loads(conv.risk_breakdown_json),
            },
            "invariant_verification": json.loads(conv.invariant_report_json),
            "audit_history": [
                {
                    "event_id": a.event_id,
                    "event_type": a.event_type,
                    "actor": a.actor,
                    "details": json.loads(a.details_json),
                    "timestamp": a.timestamp.isoformat(),
                }
                for a in audit_rows
            ],
        }

    @staticmethod
    def build_dashboard_summary(
        db: Session,
        *,
        severity: str | None = None,
        category: str | None = None,
        risk_category: str | None = None,
        date_filter: str | None = None,
    ) -> dict[str, Any]:
        """Compute aggregate compliance KPIs, distributions, and daily trends."""
        conv_query = db.query(
            ConversationRecord.conversation_id,
            ConversationRecord.processing_status,
            ConversationRecord.violation_count,
            ConversationRecord.has_critical_violation,
            ConversationRecord.risk_score,
            ConversationRecord.risk_category,
            ConversationRecord.pii_confirmed_count,
            ConversationRecord.pii_candidate_count,
            ConversationRecord.ingested_date,
            ConversationRecord.is_simulated,
        )
        if risk_category:
            conv_query = conv_query.filter(ConversationRecord.risk_category == risk_category.upper())
        if date_filter:
            conv_query = conv_query.filter(ConversationRecord.ingested_date == date_filter)

        conv_rows = conv_query.all()
        conv_df = pd.DataFrame(
            conv_rows,
            columns=[
                "conversation_id",
                "processing_status",
                "violation_count",
                "has_critical_violation",
                "risk_score",
                "risk_category",
                "pii_confirmed_count",
                "pii_candidate_count",
                "ingested_date",
                "is_simulated",
            ],
        )

        # If category or severity filters are active, restrict conversation analytics to matching conversations
        viol_query = db.query(
            ViolationRecord.violation_id,
            ViolationRecord.conversation_id,
            ViolationRecord.category,
            ViolationRecord.severity,
            ViolationRecord.timestamp,
        )
        if severity:
            viol_query = viol_query.filter(ViolationRecord.severity == severity.upper())
        if category:
            viol_query = viol_query.filter(ViolationRecord.category == category.upper())

        viol_rows = viol_query.all()
        viol_df = pd.DataFrame(
            viol_rows,
            columns=["violation_id", "conversation_id", "category", "severity", "timestamp"],
        )

        if not conv_df.empty and (severity or category):
            matching_ids = set(viol_df["conversation_id"].tolist()) if not viol_df.empty else set()
            conv_df = conv_df[conv_df["conversation_id"].isin(matching_ids)]
        elif not viol_df.empty and not conv_df.empty:
            valid_conv_ids = set(conv_df["conversation_id"].tolist())
            viol_df = viol_df[viol_df["conversation_id"].isin(valid_conv_ids)]

        pii_query = db.query(
            PIIDetectionRecord.conversation_id,
            PIIDetectionRecord.entity_type,
            PIIDetectionRecord.confidence_status,
        ).all()
        pii_df = pd.DataFrame(
            pii_query,
            columns=["conversation_id", "entity_type", "confidence_status"],
        )
        if not pii_df.empty and not conv_df.empty:
            pii_df = pii_df[pii_df["conversation_id"].isin(set(conv_df["conversation_id"].tolist()))]
        elif conv_df.empty:
            pii_df = pd.DataFrame(columns=["conversation_id", "entity_type", "confidence_status"])

        total_calls = int(len(conv_df))
        completed_df = conv_df[conv_df["processing_status"] == "COMPLETED"] if not conv_df.empty else conv_df
        failed_calls = int((conv_df["processing_status"] == "FAILED").sum()) if not conv_df.empty else 0
        completed_calls = int(len(completed_df))
        compliant_calls = int((completed_df["violation_count"] == 0).sum()) if not completed_df.empty else 0
        compliance_pct = round((compliant_calls / completed_calls) * 100.0, 2) if completed_calls > 0 else 100.0

        total_violations = int(len(viol_df))
        critical_incidents = int(conv_df["has_critical_violation"].sum()) if not conv_df.empty else 0
        avg_risk = round(float(conv_df["risk_score"].mean()), 2) if not conv_df.empty else 0.0
        simulated_calls = int(conv_df["is_simulated"].sum()) if not conv_df.empty else 0

        # Distributions with guaranteed baseline keys for clean chart rendering
        risk_dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        if not conv_df.empty:
            for k, v in conv_df["risk_category"].value_counts().to_dict().items():
                risk_dist[str(k)] = int(v)

        severity_dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        if not viol_df.empty:
            for k, v in viol_df["severity"].value_counts().to_dict().items():
                severity_dist[str(k)] = int(v)

        category_dist: dict[str, int] = {}
        if not viol_df.empty:
            category_dist = {str(k): int(v) for k, v in viol_df["category"].value_counts().to_dict().items()}

        pii_by_type: dict[str, int] = {}
        pii_confirmed = 0
        pii_candidate = 0
        if not pii_df.empty:
            pii_by_type = {str(k): int(v) for k, v in pii_df["entity_type"].value_counts().to_dict().items()}
            pii_confirmed = int((pii_df["confidence_status"] == "CONFIRMED").sum())
            pii_candidate = int((pii_df["confidence_status"] == "CANDIDATE_PATTERN").sum())

        daily_summaries: list[dict[str, Any]] = []
        if not conv_df.empty:
            grouped = conv_df.sort_values("ingested_date").groupby("ingested_date", as_index=False)
            for date_str, grp in grouped:
                grp_completed = grp[grp["processing_status"] == "COMPLETED"]
                grp_compliant = int((grp_completed["violation_count"] == 0).sum()) if not grp_completed.empty else 0
                grp_comp_count = int(len(grp_completed))
                daily_summaries.append(
                    {
                        "date": str(date_str),
                        "total_calls": int(len(grp)),
                        "completed_calls": grp_comp_count,
                        "failed_calls": int((grp["processing_status"] == "FAILED").sum()),
                        "total_violations": int(grp["violation_count"].sum()),
                        "critical_incidents": int(grp["has_critical_violation"].sum()),
                        "pii_incidents": int((grp["pii_confirmed_count"] + grp["pii_candidate_count"]).sum()),
                        "avg_risk_score": round(float(grp["risk_score"].mean()), 2),
                        "compliance_percentage": round((grp_compliant / grp_comp_count) * 100.0, 2)
                        if grp_comp_count > 0
                        else 0.0,
                    }
                )

        return {
            "total_calls_processed": total_calls,
            "completed_calls": completed_calls,
            "processing_failures": failed_calls,
            "simulated_calls": simulated_calls,
            "total_violations": total_violations,
            "critical_incidents": critical_incidents,
            "compliance_percentage": compliance_pct,
            "average_risk_score": avg_risk,
            "pii_exposure_incidents": {
                "total": pii_confirmed + pii_candidate,
                "confirmed": pii_confirmed,
                "candidate_pattern": pii_candidate,
                "by_entity_type": pii_by_type,
            },
            "violations_by_severity": severity_dist,
            "violations_by_category": category_dist,
            "risk_distribution": risk_dist,
            "daily_compliance_summaries": daily_summaries,
        }

"""
End-to-End VoiceGuard Verification Pipeline.

Orchestrates:
1. ConversationIngestionEngine (validation & turn normalization)
2. Idempotency check (atomic deduplication)
3. PIIDetector (redaction before persistence/logging)
4. PolicyEngine (deterministic rule evaluation, fail-closed on errors)
5. RiskScoringEngine (explainable heuristic score + advisory ML signal)
6. AuditService (traceable masked event construction)
7. InvariantChecker (explicit verification of INV-01 through INV-10)
8. Atomic SQLite persistence + partial-success batch orchestration
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.config import get_settings
from src.database.models import (
    AuditEventRecord,
    ConversationRecord,
    PIIDetectionRecord,
    ViolationRecord,
)
from src.engines.ingestion_engine import (
    ConversationIngestionEngine,
    IngestedConversation,
    IngestionValidationError,
)
from src.engines.invariant_checker import (
    InvariantChecker,
    InvariantViolationError,
)
from src.engines.pii_detector import PIIDetector, PIIScanResult
from src.engines.policy_engine import PolicyEngine, PolicyEngineError
from src.engines.risk_detector import RiskAssessment, RiskScoringEngine
from src.services.audit_service import AuditService


logger = logging.getLogger("voiceguard.pipeline")


class VoiceGuardPipeline:
    """Coordinates single-conversation and batch verification with safety invariants."""

    def __init__(
        self,
        *,
        ingestion_engine: ConversationIngestionEngine | None = None,
        pii_detector: PIIDetector | None = None,
        policy_engine: PolicyEngine | None = None,
        risk_engine: RiskScoringEngine | None = None,
        invariant_checker: InvariantChecker | None = None,
        audit_service: AuditService | None = None,
    ) -> None:
        settings = get_settings()
        self.max_batch_size = settings.max_batch_size
        self.ingestion_engine = ingestion_engine or ConversationIngestionEngine(
            max_transcript_length=settings.max_transcript_length,
            max_turns_per_conversation=settings.max_turns_per_conversation,
        )
        self.pii_detector = pii_detector or PIIDetector()
        self.policy_engine = policy_engine or PolicyEngine(rules_path=settings.policy_rules_path)
        self.risk_engine = risk_engine or RiskScoringEngine(enable_ml_advisor=settings.enable_ml_advisor)
        self.invariant_checker = invariant_checker or InvariantChecker(pii_detector=self.pii_detector)
        self.audit_service = audit_service or AuditService(pii_detector=self.pii_detector)

    @staticmethod
    def _serialize_record_summary(record: ConversationRecord, *, is_duplicate: bool) -> dict[str, Any]:
        """Convert persisted ConversationRecord into a consistent API summary response."""
        return {
            "conversation_id": record.conversation_id,
            "idempotency_key": record.idempotency_key,
            "agent_id": record.agent_id,
            "channel": record.channel,
            "domain": record.domain,
            "is_simulated": record.is_simulated,
            "processing_status": record.processing_status,
            "failure_reason": record.failure_reason,
            "is_duplicate": is_duplicate,
            "pii_confirmed_count": record.pii_confirmed_count,
            "pii_candidate_count": record.pii_candidate_count,
            "violation_count": record.violation_count,
            "has_critical_violation": record.has_critical_violation,
            "risk_score": record.risk_score,
            "risk_category": record.risk_category,
            "ingested_at": record.ingested_at.isoformat(),
            "processed_at": record.processed_at.isoformat(),
            "invariant_verification": json.loads(record.invariant_report_json),
        }

    def _find_existing_by_idempotency(self, db: Session, idempotency_key: str) -> ConversationRecord | None:
        return (
            db.query(ConversationRecord)
            .filter(ConversationRecord.idempotency_key == idempotency_key)
            .first()
        )

    def _persist_row_dicts_single(
        self,
        db: Session,
        conv_row: dict[str, Any],
        pii_rows: list[dict[str, Any]],
        viol_rows: list[dict[str, Any]],
        audit_rows: list[dict[str, Any]],
    ) -> None:
        """Persist one analyzed conversation and its child rows in a single transaction."""
        db.add(ConversationRecord(**conv_row))
        for p_row in pii_rows:
            db.add(PIIDetectionRecord(**p_row))
        for v_row in viol_rows:
            db.add(ViolationRecord(**v_row))
        for a_row in audit_rows:
            db.add(AuditEventRecord(**a_row))
        db.commit()

    def process_conversation(self, db: Session, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Validate, analyze, verify invariants, and persist a single conversation.
        Raises IngestionValidationError for invalid inputs before touching DB state.
        """
        ingested = self.ingestion_engine.ingest(payload)

        # Idempotency check (INV-02 & INV-09)
        existing = self._find_existing_by_idempotency(db, ingested.idempotency_key)
        if existing is not None:
            return self._serialize_record_summary(existing, is_duplicate=True)

        conv_row, pii_rows, viol_rows, audit_rows, summary = self._analyze_ingested_dicts(ingested)
        try:
            self._persist_row_dicts_single(db, conv_row, pii_rows, viol_rows, audit_rows)
            logger.debug(
                "Processed conversation_id=%s status=%s risk_score=%.2f violations=%d",
                summary["conversation_id"],
                summary["processing_status"],
                summary["risk_score"],
                summary["violation_count"],
            )
            return summary
        except IntegrityError:
            # Concurrent duplicate race on idempotency_key unique constraint
            db.rollback()
            existing_race = self._find_existing_by_idempotency(db, ingested.idempotency_key)
            if existing_race is not None:
                return self._serialize_record_summary(existing_race, is_duplicate=True)
            raise
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception("Database error while processing idempotency_key=%s", ingested.idempotency_key)
            raise RuntimeError(f"Database persistence error: {exc}") from exc

    def _analyze_ingested_dicts(
        self, ingested: IngestedConversation
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """
        Run pure verification stages (PII -> Policy -> Risk -> Audit -> Invariants)
        and return plain row dicts for zero-ORM-overhead batch inserts plus API summary.
        """
        pii_result: PIIScanResult | None = None
        try:
            pii_result = self.pii_detector.scan_turns(ingested.turns)
            now = datetime.now(timezone.utc)
            violations = self.policy_engine.evaluate(
                conversation_id=ingested.conversation_id,
                turns=ingested.turns,
                masked_turn_texts=pii_result.masked_turns,
                domain=ingested.domain,
                evaluated_at=now,
            )
            risk_assessment = self.risk_engine.score(
                turns=ingested.turns,
                violations=violations,
                pii_result=pii_result,
            )
            audit_dicts = self.audit_service.build_event_dicts(
                conversation_id=ingested.conversation_id,
                idempotency_key=ingested.idempotency_key,
                agent_id=ingested.agent_id,
                domain=ingested.domain,
                pii_result=pii_result,
                violations=violations,
                risk_assessment=risk_assessment,
                processing_status="COMPLETED",
                timestamp=now,
            )
            invariant_report = self.invariant_checker.verify_processing_result(
                conversation_id=ingested.conversation_id,
                processing_status="COMPLETED",
                policy_engine_succeeded=True,
                masked_turns=pii_result.masked_turns,
                violations=violations,
                risk_assessment=risk_assessment,
                audit_events=audit_dicts,
                idempotency_key=ingested.idempotency_key,
            )

            sanitized_turns = [
                {
                    "turn_index": t.turn_index,
                    "speaker": t.speaker,
                    "text": pii_result.masked_turns[idx],
                    "timestamp_offset_sec": t.timestamp_offset_sec,
                    "asr_confidence": t.asr_confidence,
                }
                for idx, t in enumerate(ingested.turns)
            ]
            inv_dict = invariant_report.to_dict()

            conv_row = {
                "conversation_id": ingested.conversation_id,
                "idempotency_key": ingested.idempotency_key,
                "agent_id": ingested.agent_id,
                "channel": ingested.channel,
                "domain": ingested.domain,
                "is_simulated": ingested.is_simulated,
                "processing_status": "COMPLETED",
                "failure_reason": None,
                "payload_sha256": ingested.payload_sha256,
                "sanitized_turns_json": json.dumps(sanitized_turns),
                "metadata_json": json.dumps(ingested.metadata),
                "pii_confirmed_count": pii_result.confirmed_count,
                "pii_candidate_count": pii_result.candidate_count,
                "violation_count": len(violations),
                "has_critical_violation": risk_assessment.has_critical_violation,
                "risk_score": risk_assessment.risk_score,
                "risk_category": risk_assessment.risk_category,
                "risk_breakdown_json": json.dumps(risk_assessment.breakdown),
                "invariant_report_json": json.dumps(inv_dict),
                "ingested_at": ingested.ingested_at,
                "processed_at": now,
                "ingested_date": ingested.ingested_at.strftime("%Y-%m-%d"),
            }
            pii_rows = [
                {
                    "conversation_id": ingested.conversation_id,
                    "entity_type": det.entity_type,
                    "subtype": det.subtype,
                    "confidence_status": det.confidence_status,
                    "masked_value": det.masked_value,
                    "turn_index": det.turn_index,
                    "span_start": det.span_start,
                    "span_end": det.span_end,
                    "value_hash_prefix": det.value_hash_prefix,
                    "created_at": now,
                }
                for det in pii_result.detections
            ]
            viol_rows = [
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
                    "timestamp": v.timestamp,
                }
                for v in violations
            ]
            audit_rows = [
                {
                    "event_id": ev["event_id"],
                    "conversation_id": ev["conversation_id"],
                    "event_type": ev["event_type"],
                    "actor": ev["actor"],
                    "details_json": json.dumps(ev["details"], default=str),
                    "timestamp": ev["timestamp"],
                }
                for ev in audit_dicts
            ]
            summary = {
                "conversation_id": ingested.conversation_id,
                "idempotency_key": ingested.idempotency_key,
                "agent_id": ingested.agent_id,
                "channel": ingested.channel,
                "domain": ingested.domain,
                "is_simulated": ingested.is_simulated,
                "processing_status": "COMPLETED",
                "failure_reason": None,
                "is_duplicate": False,
                "pii_confirmed_count": pii_result.confirmed_count,
                "pii_candidate_count": pii_result.candidate_count,
                "violation_count": len(violations),
                "has_critical_violation": risk_assessment.has_critical_violation,
                "risk_score": risk_assessment.risk_score,
                "risk_category": risk_assessment.risk_category,
                "ingested_at": ingested.ingested_at.isoformat(),
                "processed_at": now.isoformat(),
                "invariant_verification": inv_dict,
            }
            return conv_row, pii_rows, viol_rows, audit_rows, summary
        except (PolicyEngineError, InvariantViolationError) as exc:
            logger.error("Fail-closed engine error for idempotency_key=%s: %s", ingested.idempotency_key, exc)
            now = datetime.now(timezone.utc)
            masked_turns_texts = (
                pii_result.masked_turns
                if pii_result is not None
                else [self.pii_detector.scan_text(t.text, t.turn_index)[1] for t in ingested.turns]
            )
            sanitized_turns = [
                {
                    "turn_index": t.turn_index,
                    "speaker": t.speaker,
                    "text": masked_turns_texts[idx],
                    "timestamp_offset_sec": t.timestamp_offset_sec,
                    "asr_confidence": t.asr_confidence,
                }
                for idx, t in enumerate(ingested.turns)
            ]
            fail_assessment = RiskAssessment(
                risk_score=100.0,
                risk_category="CRITICAL",
                has_critical_violation=False,
                breakdown={
                    "methodology": "fail_closed_on_processing_error",
                    "is_calibrated_probability": False,
                    "note": "Processing failed; fail-closed risk score assigned per INV-08 and INV-10.",
                    "failure_reason": str(exc),
                },
            )
            audit_dicts = self.audit_service.build_event_dicts(
                conversation_id=ingested.conversation_id,
                idempotency_key=ingested.idempotency_key,
                agent_id=ingested.agent_id,
                domain=ingested.domain,
                pii_result=pii_result,
                violations=[],
                risk_assessment=fail_assessment,
                processing_status="FAILED",
                failure_reason=str(exc),
                timestamp=now,
            )
            inv_report = self.invariant_checker.verify_processing_result(
                conversation_id=ingested.conversation_id,
                processing_status="FAILED",
                policy_engine_succeeded=False,
                masked_turns=masked_turns_texts,
                violations=[],
                risk_assessment=fail_assessment,
                audit_events=audit_dicts,
                idempotency_key=ingested.idempotency_key,
            )
            inv_dict = inv_report.to_dict()
            conv_row = {
                "conversation_id": ingested.conversation_id,
                "idempotency_key": ingested.idempotency_key,
                "agent_id": ingested.agent_id,
                "channel": ingested.channel,
                "domain": ingested.domain,
                "is_simulated": ingested.is_simulated,
                "processing_status": "FAILED",
                "failure_reason": str(exc),
                "payload_sha256": ingested.payload_sha256,
                "sanitized_turns_json": json.dumps(sanitized_turns),
                "metadata_json": json.dumps(ingested.metadata),
                "pii_confirmed_count": pii_result.confirmed_count if pii_result else 0,
                "pii_candidate_count": pii_result.candidate_count if pii_result else 0,
                "violation_count": 0,
                "has_critical_violation": False,
                "risk_score": fail_assessment.risk_score,
                "risk_category": fail_assessment.risk_category,
                "risk_breakdown_json": json.dumps(fail_assessment.breakdown),
                "invariant_report_json": json.dumps(inv_dict),
                "ingested_at": ingested.ingested_at,
                "processed_at": now,
                "ingested_date": ingested.ingested_at.strftime("%Y-%m-%d"),
            }
            audit_rows = [
                {
                    "event_id": ev["event_id"],
                    "conversation_id": ev["conversation_id"],
                    "event_type": ev["event_type"],
                    "actor": ev["actor"],
                    "details_json": json.dumps(ev["details"], default=str),
                    "timestamp": ev["timestamp"],
                }
                for ev in audit_dicts
            ]
            summary = {
                "conversation_id": ingested.conversation_id,
                "idempotency_key": ingested.idempotency_key,
                "agent_id": ingested.agent_id,
                "channel": ingested.channel,
                "domain": ingested.domain,
                "is_simulated": ingested.is_simulated,
                "processing_status": "FAILED",
                "failure_reason": str(exc),
                "is_duplicate": False,
                "pii_confirmed_count": pii_result.confirmed_count if pii_result else 0,
                "pii_candidate_count": pii_result.candidate_count if pii_result else 0,
                "violation_count": 0,
                "has_critical_violation": False,
                "risk_score": fail_assessment.risk_score,
                "risk_category": fail_assessment.risk_category,
                "ingested_at": ingested.ingested_at.isoformat(),
                "processed_at": now.isoformat(),
                "invariant_verification": inv_dict,
            }
            return conv_row, [], [], audit_rows, summary

    def process_batch(self, db: Session, items: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Process a bounded batch of conversations with:
        - Single set-based idempotency lookup
        - Per-record error isolation during ingestion and verification
        - Core SQLAlchemy bulk INSERT in one transaction (with isolated fallback on race)
        """
        if not isinstance(items, list) or len(items) == 0:
            raise IngestionValidationError("Batch 'conversations' must be a non-empty list.")
        if len(items) > self.max_batch_size:
            raise IngestionValidationError(
                f"Batch size {len(items)} exceeds maximum allowed limit of {self.max_batch_size}."
            )

        started = time.perf_counter()

        candidate_keys = {
            str(item.get("idempotency_key")).strip()
            for item in items
            if isinstance(item, dict) and isinstance(item.get("idempotency_key"), str) and item.get("idempotency_key").strip()
        }
        existing_map: dict[str, dict[str, Any]] = {}
        if candidate_keys:
            existing_rows = (
                db.query(ConversationRecord)
                .filter(ConversationRecord.idempotency_key.in_(candidate_keys))
                .all()
            )
            existing_map = {
                row.idempotency_key: self._serialize_record_summary(row, is_duplicate=True)
                for row in existing_rows
            }

        results: list[dict[str, Any]] = []
        conv_rows: list[dict[str, Any]] = []
        pii_rows_all: list[dict[str, Any]] = []
        viol_rows_all: list[dict[str, Any]] = []
        audit_rows_all: list[dict[str, Any]] = []
        succeeded = 0
        duplicates = 0
        failed = 0

        for idx, raw_item in enumerate(items):
            try:
                ingested = self.ingestion_engine.ingest(raw_item)
                if ingested.idempotency_key in existing_map:
                    duplicates += 1
                    dup = existing_map[ingested.idempotency_key]
                    results.append(
                        {
                            "index": idx,
                            "status": "DUPLICATE",
                            "conversation_id": dup["conversation_id"],
                            "idempotency_key": dup["idempotency_key"],
                            "risk_score": dup["risk_score"],
                            "risk_category": dup["risk_category"],
                            "violation_count": dup["violation_count"],
                            "error": None,
                        }
                    )
                    continue

                conv_row, pii_rows, viol_rows, audit_rows, summary = self._analyze_ingested_dicts(ingested)
                conv_rows.append(conv_row)
                pii_rows_all.extend(pii_rows)
                viol_rows_all.extend(viol_rows)
                audit_rows_all.extend(audit_rows)
                existing_map[ingested.idempotency_key] = {**summary, "is_duplicate": True}

                if summary["processing_status"] == "FAILED":
                    failed += 1
                    item_status = "FAILED"
                else:
                    succeeded += 1
                    item_status = "CREATED"

                results.append(
                    {
                        "index": idx,
                        "status": item_status,
                        "conversation_id": summary["conversation_id"],
                        "idempotency_key": summary["idempotency_key"],
                        "risk_score": summary["risk_score"],
                        "risk_category": summary["risk_category"],
                        "violation_count": summary["violation_count"],
                        "error": summary.get("failure_reason"),
                    }
                )
            except (IngestionValidationError, Exception) as exc:
                failed += 1
                results.append(
                    {
                        "index": idx,
                        "status": "FAILED",
                        "conversation_id": None,
                        "idempotency_key": raw_item.get("idempotency_key") if isinstance(raw_item, dict) else None,
                        "risk_score": None,
                        "risk_category": None,
                        "violation_count": None,
                        "error": str(exc),
                    }
                )

        if conv_rows:
            try:
                db.execute(insert(ConversationRecord), conv_rows)
                if pii_rows_all:
                    db.execute(insert(PIIDetectionRecord), pii_rows_all)
                if viol_rows_all:
                    db.execute(insert(ViolationRecord), viol_rows_all)
                if audit_rows_all:
                    db.execute(insert(AuditEventRecord), audit_rows_all)
                db.commit()
            except IntegrityError:
                db.rollback()
                succeeded = 0
                duplicates = 0
                failed = 0
                results = []
                for idx, raw_item in enumerate(items):
                    try:
                        outcome = self.process_conversation(db, raw_item)
                        if outcome["processing_status"] == "FAILED":
                            failed += 1
                            st = "FAILED"
                        elif outcome["is_duplicate"]:
                            duplicates += 1
                            st = "DUPLICATE"
                        else:
                            succeeded += 1
                            st = "CREATED"
                        results.append(
                            {
                                "index": idx,
                                "status": st,
                                "conversation_id": outcome["conversation_id"],
                                "idempotency_key": outcome["idempotency_key"],
                                "risk_score": outcome["risk_score"],
                                "risk_category": outcome["risk_category"],
                                "violation_count": outcome["violation_count"],
                                "error": outcome.get("failure_reason"),
                            }
                        )
                    except Exception as exc:
                        db.rollback()
                        failed += 1
                        results.append(
                            {
                                "index": idx,
                                "status": "FAILED",
                                "conversation_id": None,
                                "idempotency_key": raw_item.get("idempotency_key") if isinstance(raw_item, dict) else None,
                                "risk_score": None,
                                "risk_category": None,
                                "violation_count": None,
                                "error": str(exc),
                            }
                        )
            finally:
                db.expunge_all()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "batch_id": str(uuid.uuid4()),
            "total_submitted": len(items),
            "succeeded": succeeded,
            "duplicates": duplicates,
            "failed": failed,
            "processing_time_ms": elapsed_ms,
            "items": results,
        }

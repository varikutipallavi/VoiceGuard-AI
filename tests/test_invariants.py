"""
Explicit verification tests for all 10 mandatory VoiceGuard AI invariants (INV-01..INV-10).
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest
from sqlalchemy.orm import Session

from src.database.models import AuditEventRecord, ConversationRecord, ViolationRecord
from src.engines.invariant_checker import InvariantChecker, InvariantViolationError
from src.engines.policy_engine import PolicyEngine, PolicyEngineError, PolicyViolation
from src.engines.risk_detector import RiskAssessment
from src.services.pipeline import VoiceGuardPipeline


def _sample_payload(key: str, text: str = "Automated AI assistant, call recorded for quality. Hello.") -> dict:
    return {
        "idempotency_key": key,
        "agent_id": "agent-inv-test",
        "domain": "support",
        "turns": [{"speaker": "agent", "text": text}],
    }


class TestInvariants:
    def test_inv01_unique_identifiers_assigned(self, test_db_session: Session) -> None:
        pipeline = VoiceGuardPipeline()
        r1 = pipeline.process_conversation(test_db_session, _sample_payload("inv01-a"))
        r2 = pipeline.process_conversation(test_db_session, _sample_payload("inv01-b"))
        assert r1["conversation_id"]
        assert r2["conversation_id"]
        assert r1["conversation_id"] != r2["conversation_id"]

    def test_inv02_and_inv09_idempotent_duplicate_no_extra_audit_records(
        self, test_db_session: Session
    ) -> None:
        pipeline = VoiceGuardPipeline()
        payload = _sample_payload(
            "inv02-dup",
            "Automated AI assistant, call recorded. Please share your OTP right now.",
        )
        first = pipeline.process_conversation(test_db_session, payload)
        audit_count_after_first = test_db_session.query(AuditEventRecord).count()
        viol_count_after_first = test_db_session.query(ViolationRecord).count()

        second = pipeline.process_conversation(test_db_session, payload)
        assert second["is_duplicate"] is True
        assert second["conversation_id"] == first["conversation_id"]
        assert second["risk_score"] == first["risk_score"]
        assert second["risk_category"] == first["risk_category"]
        assert second["violation_count"] == first["violation_count"]
        assert test_db_session.query(AuditEventRecord).count() == audit_count_after_first
        assert test_db_session.query(ViolationRecord).count() == viol_count_after_first

    def test_inv03_critical_policy_violation_always_flagged(self, test_db_session: Session) -> None:
        pipeline = VoiceGuardPipeline()
        res = pipeline.process_conversation(
            test_db_session,
            _sample_payload("inv03-crit", "Call recorded for compliance. Share your CVV now."),
        )
        assert res["has_critical_violation"] is True
        assert res["risk_category"] == "CRITICAL"
        assert res["risk_score"] >= 80.0

    def test_inv04_pii_masked_in_db_and_logs(self, test_db_session: Session) -> None:
        pipeline = VoiceGuardPipeline()
        payload = {
            "idempotency_key": "inv04-pii",
            "agent_id": "agent-pii",
            "domain": "support",
            "turns": [
                {
                    "speaker": "agent",
                    "text": "Automated AI assistant, call recorded for quality. Confirming email secret.user@example.com and card 4111 1111 1111 1111.",
                }
            ],
        }
        res = pipeline.process_conversation(test_db_session, payload)
        rec = (
            test_db_session.query(ConversationRecord)
            .filter(ConversationRecord.conversation_id == res["conversation_id"])
            .first()
        )
        assert rec is not None
        assert "secret.user@example.com" not in rec.sanitized_turns_json
        assert "4111 1111 1111 1111" not in rec.sanitized_turns_json

        # Direct InvariantChecker enforcement test
        checker = InvariantChecker()
        with pytest.raises(InvariantViolationError) as exc_info:
            checker.verify_processing_result(
                conversation_id="c1",
                processing_status="COMPLETED",
                policy_engine_succeeded=True,
                masked_turns=["Leaked email john.leaked@example.com"],
                violations=[],
                risk_assessment=RiskAssessment(0.0, "LOW", False),
                audit_events=[],
                idempotency_key="k1",
            )
        assert any(c.invariant_id == "INV-04" for c in exc_info.value.failed_checks)

    def test_inv05_every_violation_has_traceable_audit_record(self, test_db_session: Session) -> None:
        pipeline = VoiceGuardPipeline()
        res = pipeline.process_conversation(
            test_db_session,
            _sample_payload("inv05-audit", "Guaranteed loan approval! Share your OTP."),
        )
        violations = (
            test_db_session.query(ViolationRecord)
            .filter(ViolationRecord.conversation_id == res["conversation_id"])
            .all()
        )
        audits = (
            test_db_session.query(AuditEventRecord)
            .filter(
                AuditEventRecord.conversation_id == res["conversation_id"],
                AuditEventRecord.event_type == "VIOLATION_DETECTED",
            )
            .all()
        )
        assert len(violations) >= 2
        assert len(audits) == len(violations)

    def test_inv06_invalid_input_does_not_corrupt_existing_records(
        self, test_db_session: Session
    ) -> None:
        pipeline = VoiceGuardPipeline()
        pipeline.process_conversation(test_db_session, _sample_payload("inv06-valid"))
        before_count = test_db_session.query(ConversationRecord).count()

        with pytest.raises(Exception):
            pipeline.process_conversation(test_db_session, {"idempotency_key": "", "turns": []})

        assert test_db_session.query(ConversationRecord).count() == before_count

    def test_inv07_out_of_bounds_risk_score_rejected_by_invariant_checker(self) -> None:
        checker = InvariantChecker()
        with pytest.raises(InvariantViolationError) as exc_info:
            checker.verify_processing_result(
                conversation_id="c-oob",
                processing_status="COMPLETED",
                policy_engine_succeeded=True,
                masked_turns=["clean turn"],
                violations=[],
                risk_assessment=RiskAssessment(145.0, "CRITICAL", False),
                audit_events=[],
                idempotency_key="k-oob",
            )
        assert any(c.invariant_id == "INV-07" for c in exc_info.value.failed_checks)

    def test_inv08_and_inv10_policy_engine_failure_fails_closed(
        self, test_db_session: Session
    ) -> None:
        class FailingPolicyEngine(PolicyEngine):
            def __init__(self) -> None:
                self.rules = []

            def evaluate(self, *args, **kwargs):  # type: ignore[override]
                raise PolicyEngineError("Simulated regex/rules failure")

        pipeline = VoiceGuardPipeline(policy_engine=FailingPolicyEngine())
        res = pipeline.process_conversation(test_db_session, _sample_payload("inv10-fail"))
        assert res["processing_status"] == "FAILED"
        assert res["risk_category"] == "CRITICAL"
        assert res["risk_score"] == 100.0
        assert "Simulated regex/rules failure" in (res["failure_reason"] or "")

        # Verify InvariantChecker rejects contradictory COMPLETED status on failure
        checker = InvariantChecker()
        with pytest.raises(InvariantViolationError) as exc_info:
            checker.verify_processing_result(
                conversation_id="c-bad",
                processing_status="COMPLETED",
                policy_engine_succeeded=False,
                masked_turns=["clean"],
                violations=[],
                risk_assessment=RiskAssessment(0.0, "LOW", False),
                audit_events=[],
                idempotency_key="k-bad",
            )
        failed_ids = {c.invariant_id for c in exc_info.value.failed_checks}
        assert "INV-08" in failed_ids
        assert "INV-10" in failed_ids

    def test_inv05_missing_audit_record_caught_by_checker(self) -> None:
        checker = InvariantChecker()
        v = PolicyViolation(
            violation_id="v-missing-audit",
            conversation_id="c1",
            rule_id="POL-SEC-001",
            rule_name="OTP",
            category="UNSAFE_INSTRUCTION",
            severity="CRITICAL",
            explanation="test",
            evidence_span="test",
            turn_index=0,
            timestamp=datetime.now(timezone.utc),
        )
        with pytest.raises(InvariantViolationError) as exc_info:
            checker.verify_processing_result(
                conversation_id="c1",
                processing_status="COMPLETED",
                policy_engine_succeeded=True,
                masked_turns=["test"],
                violations=[v],
                risk_assessment=RiskAssessment(85.0, "CRITICAL", True),
                audit_events=[],
                idempotency_key="k1",
            )
        assert any(c.invariant_id == "INV-05" for c in exc_info.value.failed_checks)

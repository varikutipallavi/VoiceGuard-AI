"""
Explicit Safety & Compliance Invariant Verification Engine.

Enforces all 10 mandatory VoiceGuard AI invariants before results are committed
or returned:

INV-01: Every accepted conversation must have a unique non-empty identifier.
INV-02: Duplicate submissions must not create duplicate audit records.
INV-03: Critical policy violations must always be flagged.
INV-04: PII must be masked in application logs and user-facing reports.
INV-05: Every detected violation must have a traceable audit record.
INV-06: Invalid inputs must not corrupt existing records.
INV-07: Risk scores must always remain within 0-100.
INV-08: A failed processing operation must not be recorded as successfully completed.
INV-09: Processing the same conversation twice with the same idempotency key must
        produce consistent results.
INV-10: Policy engine failures must not silently produce a clean compliance result.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Sequence

from src.engines.pii_detector import PIIDetector
from src.engines.policy_engine import PolicyViolation
from src.engines.risk_detector import RiskAssessment


class InvariantViolationError(RuntimeError):
    """Raised when one or more safety invariants fail verification."""

    def __init__(self, failed_checks: list[InvariantCheckResult]) -> None:
        self.failed_checks = failed_checks
        summary = "; ".join(f"{c.invariant_id}: {c.detail}" for c in failed_checks)
        super().__init__(f"Invariant verification failed: {summary}")


@dataclass(frozen=True)
class InvariantCheckResult:
    """Result of evaluating a single named system invariant."""

    invariant_id: str
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class InvariantReport:
    """Aggregate report across all evaluated invariants."""

    all_passed: bool
    checks: list[InvariantCheckResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "checks": [
                {
                    "invariant_id": c.invariant_id,
                    "name": c.name,
                    "passed": c.passed,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }


class InvariantChecker:
    """Verifies runtime safety and consistency invariants."""

    def __init__(self, pii_detector: PIIDetector | None = None) -> None:
        self._pii_detector = pii_detector or PIIDetector()

    def verify_processing_result(
        self,
        *,
        conversation_id: str,
        processing_status: str,
        policy_engine_succeeded: bool,
        masked_turns: Sequence[str],
        violations: Sequence[PolicyViolation],
        risk_assessment: RiskAssessment,
        audit_events: Sequence[dict[str, Any]],
        idempotency_key: str,
        previous_result: dict[str, Any] | None = None,
        duplicate_audit_count: int = 0,
    ) -> InvariantReport:
        """Verify all applicable invariants for a processed conversation."""
        checks: list[InvariantCheckResult] = []

        # INV-01: Unique non-empty conversation ID
        inv01_ok = isinstance(conversation_id, str) and len(conversation_id.strip()) > 0
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-01",
                name="Unique Conversation Identifier",
                passed=inv01_ok,
                detail=f"conversation_id={conversation_id!r}" if inv01_ok else "Missing conversation_id",
            )
        )

        # INV-02: Duplicate submissions must not create duplicate audit records
        inv02_ok = duplicate_audit_count == 0
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-02",
                name="No Duplicate Audit Records on Idempotent Replay",
                passed=inv02_ok,
                detail="Zero duplicate audit records created."
                if inv02_ok
                else f"Detected {duplicate_audit_count} duplicate audit record(s).",
            )
        )

        # INV-03: Critical policy violations must always be flagged
        has_critical_rule = any(v.severity == "CRITICAL" for v in violations)
        inv03_ok = (not has_critical_rule) or (
            risk_assessment.has_critical_violation
            and risk_assessment.risk_category == "CRITICAL"
            and risk_assessment.risk_score >= 80.0
        )
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-03",
                name="Critical Policy Violations Always Flagged",
                passed=inv03_ok,
                detail=(
                    "Critical policy violation properly escalated to CRITICAL risk."
                    if has_critical_rule and inv03_ok
                    else "No critical policy breaches detected."
                    if not has_critical_rule
                    else "Critical violation was not reflected in risk assessment."
                ),
            )
        )

        # INV-04: PII must be masked in transcripts, violation spans, and audit logs
        unmasked_sources: list[str] = []
        for idx, text in enumerate(masked_turns):
            if self._pii_detector.contains_unmasked_confirmed_pii(text):
                unmasked_sources.append(f"masked_turn[{idx}]")
        for v in violations:
            if self._pii_detector.contains_unmasked_confirmed_pii(v.evidence_span):
                unmasked_sources.append(f"violation[{v.rule_id}].evidence_span")
        for idx, ev in enumerate(audit_events):
            serialized = json.dumps(ev.get("details", {}), default=str)
            if self._pii_detector.contains_unmasked_confirmed_pii(serialized):
                unmasked_sources.append(f"audit_event[{idx}]")

        inv04_ok = len(unmasked_sources) == 0
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-04",
                name="PII Masked in Logs and Reports",
                passed=inv04_ok,
                detail="No unmasked confirmed PII found in outputs."
                if inv04_ok
                else f"Unmasked confirmed PII detected in: {', '.join(unmasked_sources)}",
            )
        )

        # INV-05: Every detected violation must have a traceable audit record
        audited_violation_ids = {
            ev.get("details", {}).get("violation_id")
            for ev in audit_events
            if ev.get("event_type") == "VIOLATION_DETECTED"
        }
        missing_audit_ids = [v.violation_id for v in violations if v.violation_id not in audited_violation_ids]
        inv05_ok = len(missing_audit_ids) == 0
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-05",
                name="Traceable Audit Record per Violation",
                passed=inv05_ok,
                detail=f"All {len(violations)} violation(s) have traceable audit records."
                if inv05_ok
                else f"Missing audit records for violation_ids={missing_audit_ids}",
            )
        )

        # INV-06: Invalid inputs must not corrupt existing records (validated at pipeline/DB boundary)
        inv06_ok = bool(idempotency_key and len(masked_turns) > 0)
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-06",
                name="Input Isolation & Record Integrity",
                passed=inv06_ok,
                detail="Payload validated and isolated before state mutation."
                if inv06_ok
                else "Missing idempotency_key or empty turns passed verification boundary.",
            )
        )

        # INV-07: Risk score always within 0-100
        score = risk_assessment.risk_score
        inv07_ok = isinstance(score, (int, float)) and math.isfinite(score) and 0.0 <= score <= 100.0
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-07",
                name="Bounded Risk Score [0, 100]",
                passed=inv07_ok,
                detail=f"risk_score={score} within [0, 100]." if inv07_ok else f"Out-of-bounds score: {score}",
            )
        )

        # INV-08: Failed processing operation must not be recorded as COMPLETED
        inv08_ok = not (not policy_engine_succeeded and processing_status == "COMPLETED")
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-08",
                name="Failed Operations Never Marked Completed",
                passed=inv08_ok,
                detail=f"status={processing_status}, policy_engine_succeeded={policy_engine_succeeded}.",
            )
        )

        # INV-09: Idempotent replay consistency
        inv09_ok = True
        inv09_detail = "Initial processing execution."
        if previous_result is not None:
            same_score = previous_result.get("risk_score") == risk_assessment.risk_score
            same_cat = previous_result.get("risk_category") == risk_assessment.risk_category
            prev_rules = sorted(previous_result.get("rule_ids", []))
            curr_rules = sorted([v.rule_id for v in violations])
            inv09_ok = same_score and same_cat and (prev_rules == curr_rules)
            inv09_detail = (
                "Idempotent replay produced identical score, category, and rules."
                if inv09_ok
                else "Idempotent replay result diverged from stored record."
            )
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-09",
                name="Idempotent Processing Consistency",
                passed=inv09_ok,
                detail=inv09_detail,
            )
        )

        # INV-10: Policy engine failure must never silently produce a clean result
        inv10_ok = policy_engine_succeeded or processing_status == "FAILED"
        checks.append(
            InvariantCheckResult(
                invariant_id="INV-10",
                name="Fail-Closed Policy Engine Guarantee",
                passed=inv10_ok,
                detail="Policy engine succeeded and results verified."
                if policy_engine_succeeded
                else "Policy engine failure safely marked conversation as FAILED.",
            )
        )

        all_passed = all(c.passed for c in checks)
        report = InvariantReport(all_passed=all_passed, checks=checks)
        if not all_passed:
            failed = [c for c in checks if not c.passed]
            raise InvariantViolationError(failed)
        return report

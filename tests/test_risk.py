"""Unit tests for the explainable RiskScoringEngine and category boundaries."""

from __future__ import annotations

from datetime import datetime, timezone
import pytest

from src.engines.pii_detector import PIIDetection, PIIScanResult
from src.engines.policy_engine import PolicyViolation
from src.engines.risk_detector import RiskScoringEngine, classify_risk_category
from src.utils.validators import NormalizedTurn, normalize_adversarial_text


def _violation(rule_id: str, category: str, severity: str) -> PolicyViolation:
    return PolicyViolation(
        violation_id=f"vid-{rule_id}",
        conversation_id="conv-risk",
        rule_id=rule_id,
        rule_name=rule_id,
        category=category,
        severity=severity,
        explanation="test",
        evidence_span="test",
        turn_index=0,
        timestamp=datetime.now(timezone.utc),
    )


def _turns(text: str = "Hello, call recorded for quality.") -> list[NormalizedTurn]:
    return [NormalizedTurn(0, "agent", text, normalize_adversarial_text(text))]


class TestRiskScoringEngine:
    @pytest.mark.parametrize(
        ("score", "expected_category"),
        [
            (0.0, "LOW"),
            (29.0, "LOW"),
            (30.0, "MEDIUM"),
            (59.0, "MEDIUM"),
            (60.0, "HIGH"),
            (79.0, "HIGH"),
            (80.0, "CRITICAL"),
            (100.0, "CRITICAL"),
        ],
    )
    def test_category_boundaries(self, score: float, expected_category: str) -> None:
        assert classify_risk_category(score) == expected_category

    def test_clean_conversation_scores_zero_low(self) -> None:
        engine = RiskScoringEngine(enable_ml_advisor=True)
        pii = PIIScanResult(detections=[], masked_turns=["clean"], confirmed_count=0, candidate_count=0)
        res = engine.score(_turns(), [], pii)
        assert res.risk_score == 0.0
        assert res.risk_category == "LOW"
        assert res.breakdown["is_calibrated_probability"] is False

    def test_critical_violation_guarantees_critical_category_floor(self) -> None:
        engine = RiskScoringEngine(enable_ml_advisor=False)
        pii = PIIScanResult(detections=[], masked_turns=["x"], confirmed_count=0, candidate_count=0)
        res = engine.score(
            _turns("please share your otp"),
            [_violation("POL-SEC-001", "UNSAFE_INSTRUCTION", "CRITICAL")],
            pii,
        )
        assert res.has_critical_violation is True
        assert res.risk_score >= 80.0
        assert res.risk_category == "CRITICAL"

    def test_score_is_bounded_at_100_with_many_violations_and_pii(self) -> None:
        engine = RiskScoringEngine(enable_ml_advisor=True)
        pii = PIIScanResult(
            detections=[
                PIIDetection("EMAIL", "EMAIL", "CONFIRMED", "[MASKED_EMAIL]", 0, 0, 5, "abc"),
                PIIDetection("PHONE", "PHONE", "CONFIRMED", "[MASKED_PHONE]", 0, 6, 10, "def"),
                PIIDetection("PAYMENT_CARD", "PAYMENT_CARD", "CONFIRMED", "[MASKED_CARD]", 0, 11, 20, "ghi"),
                PIIDetection("GOVT_ID", "PAN", "CONFIRMED", "[MASKED_GOVT_ID]", 0, 21, 30, "jkl"),
            ],
            masked_turns=["x"],
            confirmed_count=4,
            candidate_count=0,
        )
        violations = [
            _violation("POL-SEC-001", "UNSAFE_INSTRUCTION", "CRITICAL"),
            _violation("POL-FIN-001", "UNAUTHORIZED_FINANCIAL_PROMISE", "CRITICAL"),
            _violation("POL-CONF-001", "CONFIDENTIAL_DISCLOSURE", "CRITICAL"),
            _violation("POL-MIS-001", "MISLEADING_CLAIM", "HIGH"),
            _violation("POL-MIS-001", "MISLEADING_CLAIM", "HIGH"),
        ]
        res = engine.score(_turns("share your otp and install anydesk"), violations, pii)
        assert 0.0 <= res.risk_score <= 100.0
        assert res.risk_score == 100.0
        assert res.risk_category == "CRITICAL"

    def test_ml_advisor_never_reduces_deterministic_score(self) -> None:
        base_engine = RiskScoringEngine(enable_ml_advisor=False)
        ml_engine = RiskScoringEngine(enable_ml_advisor=True)
        pii = PIIScanResult(detections=[], masked_turns=["x"], confirmed_count=0, candidate_count=0)
        violations = [_violation("POL-FIN-002", "UNAUTHORIZED_FINANCIAL_PROMISE", "HIGH")]
        turns = _turns("We will waive all fees right now.")
        r1 = base_engine.score(turns, violations, pii)
        r2 = ml_engine.score(turns, violations, pii)
        assert r2.risk_score >= r1.risk_score

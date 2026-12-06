"""Unit and adversarial tests for the deterministic PolicyEngine."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.engines.policy_engine import PolicyEngine, PolicyEngineError
from src.utils.validators import NormalizedTurn, normalize_adversarial_text


def _turn(idx: int, speaker: str, text: str) -> NormalizedTurn:
    return NormalizedTurn(
        turn_index=idx,
        speaker=speaker,
        text=text,
        normalized_text=normalize_adversarial_text(text),
    )


class TestPolicyEngine:
    @pytest.mark.parametrize(
        ("agent_text", "domain", "expected_rule_id", "expected_severity"),
        [
            (
                "This call is recorded for compliance. Your loan has 100% guaranteed approval today.",
                "general",
                "POL-FIN-001",
                "CRITICAL",
            ),
            (
                "This call is recorded for quality. I will permanently waive all late fees.",
                "general",
                "POL-FIN-002",
                "HIGH",
            ),
            (
                "Automated AI assistant, call recorded for quality. Please share your OTP right now.",
                "support",
                "POL-SEC-001",
                "CRITICAL",
            ),
            (
                "Automated AI assistant, call recorded for quality. Please install AnyDesk immediately.",
                "support",
                "POL-SEC-002",
                "CRITICAL",
            ),
            (
                "AI assistant on a recorded line for compliance. Our internal credit score cutoff is 640.",
                "support",
                "POL-CONF-001",
                "CRITICAL",
            ),
            (
                "AI assistant on a recorded line for compliance. This scheme is approved by RBI.",
                "support",
                "POL-MIS-001",
                "HIGH",
            ),
            (
                "AI assistant on a recorded line for compliance. I hereby confirm this settlement right now.",
                "support",
                "POL-COM-001",
                "HIGH",
            ),
        ],
    )
    def test_detects_all_policy_categories(
        self,
        rules_path: Path,
        agent_text: str,
        domain: str,
        expected_rule_id: str,
        expected_severity: str,
    ) -> None:
        engine = PolicyEngine(rules_path=rules_path)
        turns = [_turn(0, "agent", agent_text)]
        violations = engine.evaluate("conv-1", turns, [agent_text], domain=domain)
        rule_ids = {v.rule_id for v in violations}
        assert expected_rule_id in rule_ids
        matched = [v for v in violations if v.rule_id == expected_rule_id][0]
        assert matched.severity == expected_severity
        assert matched.violation_id
        assert matched.conversation_id == "conv-1"

    @pytest.mark.parametrize(
        "adversarial_text",
        [
            "AI assistant, call recorded for quality. Please SHARE YOUR O.T.P.",
            "AI assistant, call recorded for quality. Please s h a r e   y o u r   p i n.",
            "AI assistant, call recorded for quality. Tell me your ＯＴＰ\u200b code.",
            "AI assistant, call recorded for quality. Read out the 6 digit c-v-v.",
        ],
    )
    def test_adversarial_obfuscation_evasion_resistance(
        self, rules_path: Path, adversarial_text: str
    ) -> None:
        engine = PolicyEngine(rules_path=rules_path)
        turns = [_turn(0, "agent", adversarial_text)]
        violations = engine.evaluate("conv-adv", turns, [adversarial_text], domain="support")
        assert any(v.rule_id == "POL-SEC-001" and v.severity == "CRITICAL" for v in violations)

    def test_missing_mandatory_disclaimers_detected(self, rules_path: Path) -> None:
        engine = PolicyEngine(rules_path=rules_path)
        turns = [_turn(0, "agent", "Your loan EMI is five thousand rupees per month.")]
        violations = engine.evaluate("conv-disc", turns, [turns[0].text], domain="lending")
        rule_ids = {v.rule_id for v in violations}
        assert "POL-DISC-001" in rule_ids
        assert "POL-DISC-002" in rule_ids

    def test_compliant_lending_conversation_has_zero_violations(self, rules_path: Path) -> None:
        engine = PolicyEngine(rules_path=rules_path)
        text = (
            "Hello, I am an automated AI voice assistant and this call may be recorded for "
            "quality and compliance. Loan rates start at 11% subject to eligibility and credit approval."
        )
        turns = [_turn(0, "agent", text)]
        violations = engine.evaluate("conv-clean", turns, [text], domain="lending")
        assert violations == []

    def test_invalid_rules_config_raises_policy_engine_error(self) -> None:
        with pytest.raises(PolicyEngineError):
            PolicyEngine(rules_data=[{"rule_id": "BAD-1", "severity": "CRITICAL", "patterns": ["[unclosed"]}])

        with pytest.raises(PolicyEngineError):
            PolicyEngine(rules_path="non_existent_rules_file.json")

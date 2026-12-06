"""
Configurable Deterministic Policy Violation Detection Engine.

Loads policy rules from JSON configuration and evaluates normalized dialogue
turns for:
- Unauthorized financial promises
- Confidential information disclosure
- Unsafe instructions (OTP/PIN/CVV/remote access/bypass)
- Missing mandatory disclaimers (absence checks)
- Misleading or unsupported claims
- Unauthorized commitments

Invariant 10 Guarantee:
Any internal rule compilation or evaluation failure raises PolicyEngineError
instead of silently returning zero violations.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.utils.validators import NormalizedTurn


VALID_SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


class PolicyEngineError(RuntimeError):
    """Raised when the policy engine encounters a configuration or runtime failure."""


@dataclass(frozen=True)
class PolicyRule:
    """Compiled policy rule definition."""

    rule_id: str
    name: str
    category: str
    severity: str
    rule_type: str  # "pattern_match" | "absence_check"
    target_speakers: tuple[str, ...]
    patterns: tuple[re.Pattern[str], ...]
    trigger_domains: tuple[str, ...]
    trigger_patterns: tuple[re.Pattern[str], ...]
    required_patterns: tuple[re.Pattern[str], ...]
    min_required_matches: int
    explanation: str
    enabled: bool


@dataclass(frozen=True)
class PolicyViolation:
    """Immutable record of a detected policy violation."""

    violation_id: str
    conversation_id: str
    rule_id: str
    rule_name: str
    category: str
    severity: str
    explanation: str
    evidence_span: str
    turn_index: int | None
    timestamp: datetime


class PolicyEngine:
    """Deterministic rule-based policy violation detector."""

    def __init__(self, rules_path: str | Path | None = None, rules_data: list[dict[str, Any]] | None = None) -> None:
        self.rules: list[PolicyRule] = []
        try:
            if rules_data is not None:
                raw_rules = rules_data
            elif rules_path is not None:
                path = Path(rules_path)
                if not path.exists():
                    raise PolicyEngineError(f"Policy rules file not found: {path}")
                payload = json.loads(path.read_text(encoding="utf-8"))
                raw_rules = payload.get("rules")
                if not isinstance(raw_rules, list):
                    raise PolicyEngineError("Policy rules JSON must contain a 'rules' list.")
            else:
                raise PolicyEngineError("Either rules_path or rules_data must be provided.")

            self.rules = [self._compile_rule(item) for item in raw_rules]
        except PolicyEngineError:
            raise
        except Exception as exc:
            raise PolicyEngineError(f"Failed to initialize PolicyEngine: {exc}") from exc

    @staticmethod
    def _compile_patterns(raw_patterns: list[str] | None, rule_id: str) -> tuple[re.Pattern[str], ...]:
        compiled: list[re.Pattern[str]] = []
        for pat in raw_patterns or []:
            try:
                compiled.append(re.compile(pat, re.IGNORECASE))
            except re.error as exc:
                raise PolicyEngineError(f"Invalid regex in rule {rule_id}: {pat!r} ({exc})") from exc
        return tuple(compiled)

    def _compile_rule(self, raw: dict[str, Any]) -> PolicyRule:
        rule_id = str(raw.get("rule_id", "")).strip()
        if not rule_id:
            raise PolicyEngineError("Every policy rule must define a non-empty 'rule_id'.")

        severity = str(raw.get("severity", "")).upper()
        if severity not in VALID_SEVERITIES:
            raise PolicyEngineError(f"Rule {rule_id} has invalid severity {severity!r}.")

        rule_type = str(raw.get("rule_type", "pattern_match"))
        if rule_type not in ("pattern_match", "absence_check"):
            raise PolicyEngineError(f"Rule {rule_id} has unsupported rule_type {rule_type!r}.")

        return PolicyRule(
            rule_id=rule_id,
            name=str(raw.get("name", rule_id)),
            category=str(raw.get("category", "GENERAL_POLICY")),
            severity=severity,
            rule_type=rule_type,
            target_speakers=tuple(s.lower() for s in raw.get("target_speakers", ["agent"])),
            patterns=self._compile_patterns(raw.get("patterns"), rule_id),
            trigger_domains=tuple(d.lower() for d in raw.get("trigger_domains", [])),
            trigger_patterns=self._compile_patterns(raw.get("trigger_patterns"), rule_id),
            required_patterns=self._compile_patterns(raw.get("required_patterns"), rule_id),
            min_required_matches=int(raw.get("min_required_matches", 1)),
            explanation=str(raw.get("explanation", "Policy rule violated.")),
            enabled=bool(raw.get("enabled", True)),
        )

    def evaluate(
        self,
        conversation_id: str,
        turns: Sequence[NormalizedTurn],
        masked_turn_texts: Sequence[str],
        domain: str = "general",
        evaluated_at: datetime | None = None,
    ) -> list[PolicyViolation]:
        """
        Evaluate all enabled rules against normalized conversation turns.

        Evidence spans are extracted from masked_turn_texts so PII is never
        copied into violation records (Invariant 4).
        """
        if not self.rules:
            raise PolicyEngineError("PolicyEngine has no rules loaded.")
        if len(turns) != len(masked_turn_texts):
            raise PolicyEngineError("Turn count mismatch between normalized turns and masked texts.")

        timestamp = evaluated_at or datetime.now(timezone.utc)
        domain_lower = (domain or "general").lower()
        violations: list[PolicyViolation] = []

        try:
            for rule in self.rules:
                if not rule.enabled:
                    continue

                if rule.rule_type == "pattern_match":
                    violations.extend(
                        self._evaluate_pattern_rule(
                            rule=rule,
                            conversation_id=conversation_id,
                            turns=turns,
                            masked_turn_texts=masked_turn_texts,
                            timestamp=timestamp,
                        )
                    )
                elif rule.rule_type == "absence_check":
                    violation = self._evaluate_absence_rule(
                        rule=rule,
                        conversation_id=conversation_id,
                        turns=turns,
                        domain_lower=domain_lower,
                        timestamp=timestamp,
                    )
                    if violation is not None:
                        violations.append(violation)
        except PolicyEngineError:
            raise
        except Exception as exc:
            raise PolicyEngineError(f"Policy evaluation failed unexpectedly: {exc}") from exc

        return violations

    @staticmethod
    def _evaluate_pattern_rule(
        rule: PolicyRule,
        conversation_id: str,
        turns: Sequence[NormalizedTurn],
        masked_turn_texts: Sequence[str],
        timestamp: datetime,
    ) -> list[PolicyViolation]:
        findings: list[PolicyViolation] = []
        for idx, turn in enumerate(turns):
            if turn.speaker not in rule.target_speakers:
                continue

            # Evaluate against normalized text (defeats case/whitespace/punctuation evasion)
            # and also against masked original text for standard spacing patterns.
            for pat in rule.patterns:
                if pat.search(turn.normalized_text) or pat.search(masked_turn_texts[idx]):
                    evidence = masked_turn_texts[idx][:280]
                    findings.append(
                        PolicyViolation(
                            violation_id=str(uuid.uuid4()),
                            conversation_id=conversation_id,
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            category=rule.category,
                            severity=rule.severity,
                            explanation=rule.explanation,
                            evidence_span=f"[Turn {turn.turn_index} - {turn.speaker}] {evidence}",
                            turn_index=turn.turn_index,
                            timestamp=timestamp,
                        )
                    )
                    break  # One violation per rule per turn to avoid double-counting synonyms
        return findings

    @staticmethod
    def _evaluate_absence_rule(
        rule: PolicyRule,
        conversation_id: str,
        turns: Sequence[NormalizedTurn],
        domain_lower: str,
        timestamp: datetime,
    ) -> PolicyViolation | None:
        if rule.trigger_domains and domain_lower not in rule.trigger_domains:
            return None

        target_texts = [t.normalized_text for t in turns if t.speaker in rule.target_speakers]
        if not target_texts:
            return None

        combined_target_text = " ".join(target_texts)
        if rule.trigger_patterns and not any(pat.search(combined_target_text) for pat in rule.trigger_patterns):
            return None

        matched_required = sum(1 for pat in rule.required_patterns if pat.search(combined_target_text))
        if matched_required >= rule.min_required_matches:
            return None

        return PolicyViolation(
            violation_id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            rule_id=rule.rule_id,
            rule_name=rule.name,
            category=rule.category,
            severity=rule.severity,
            explanation=rule.explanation,
            evidence_span=f"Mandatory disclosure absent across {len(target_texts)} agent turn(s) in '{domain_lower}' domain.",
            turn_index=None,
            timestamp=timestamp,
        )

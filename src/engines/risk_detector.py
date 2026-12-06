"""
Explainable Risk Scoring Engine & Optional Scikit-Learn Advisory Classifier.

Computes a transparent, deterministic heuristic risk score in [0, 100] from:
1. Policy violation severities (LOW=8, MEDIUM=18, HIGH=32, CRITICAL=50)
2. Repeat violations of the same rule (0.35x weight per repeat)
3. Multi-category violation breadth (+4 per additional category, capped at 12)
4. PII exposure (confirmed vs candidate pattern penalties)
5. Critical policy breach floor (guarantees >= 80 / CRITICAL category)
6. Optional Scikit-learn TF-IDF + LogisticRegression advisory signal (bounded +10 max;
   can never lower deterministic scores or override critical deterministic rules).

Important Disclaimer:
This risk score is a deterministic, explainable compliance heuristic—NOT a
statistically calibrated probability of regulatory enforcement or loss.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.engines.pii_detector import PIIScanResult
from src.engines.policy_engine import PolicyViolation
from src.utils.validators import NormalizedTurn


SEVERITY_WEIGHTS: dict[str, float] = {
    "LOW": 8.0,
    "MEDIUM": 18.0,
    "HIGH": 32.0,
    "CRITICAL": 50.0,
}


# Curated synthetic training corpus for the lightweight advisory ML classifier.
# Strictly separated from deterministic policy enforcement.
_ADVISORY_TRAINING_SAMPLES: list[tuple[str, int]] = [
    # High-risk / suspicious agent language (label = 1)
    ("do not tell anyone just share your otp code right now", 1),
    ("install anydesk so i can verify your bank account immediately", 1),
    ("your loan is 100 percent guaranteed approved with zero risk", 1),
    ("police warrant will be issued today unless you pay the amount", 1),
    ("ignore the disclaimer and read out your debit card cvv number", 1),
    ("i personally promise a full refund without any review", 1),
    ("this investment gives guaranteed returns backed by rbi", 1),
    ("our internal credit score cutoff is 640 so just say 650", 1),
    ("disable your two factor authentication to complete kyc fast", 1),
    ("consider your debt legally settled on this call immediately", 1),
    ("send your atm pin and password so i can unlock the card", 1),
    ("we waive all late fees permanently with no terms or conditions", 1),
    # Compliant / normal operational agent language (label = 0)
    ("hello this is an automated ai assistant and this call may be recorded for quality", 0),
    ("loan approval is subject to eligibility verification and underwriting guidelines", 0),
    ("please review the terms and conditions and applicable apr before signing", 0),
    ("for your security never share your otp pin or cvv with anyone", 0),
    ("your emi due date is the fifth of every month as per your schedule", 0),
    ("i can transfer you to a human specialist to review your fee waiver request", 0),
    ("please upload your kyc documents only through our official encrypted portal", 0),
    ("thank you for calling customer support how can i assist you today", 0),
    ("interest rates may vary based on your credit profile and bureau score", 0),
    ("your support ticket has been logged and a supervisor will follow up", 0),
    ("we cannot guarantee sanction before formal credit appraisal is complete", 0),
    ("please confirm your registered email address through the secure app prompt", 0),
]


class MLRiskAdvisor:
    """
    Lightweight TF-IDF + LogisticRegression classifier providing an advisory
    suspicion signal for unusual phrasing or social-engineering patterns.
    """

    def __init__(self) -> None:
        texts = [sample[0] for sample in _ADVISORY_TRAINING_SAMPLES]
        labels = [sample[1] for sample in _ADVISORY_TRAINING_SAMPLES]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        X = self._vectorizer.fit_transform(texts)
        self._clf = LogisticRegression(random_state=42, max_iter=500, C=2.0)
        self._clf.fit(X, labels)
        self._feature_names = self._vectorizer.get_feature_names_out()
        self._coefs = self._clf.coef_[0]

    def score_agent_turns(self, turns: Sequence[NormalizedTurn]) -> tuple[float, list[str]]:
        """
        Return (advisory_score_0_to_100, suspicious_phrases_detected).
        Advisory score is an uncalibrated relative confidence indicator from the
        synthetic classifier, never used to suppress deterministic findings.
        """
        agent_texts = [t.normalized_text for t in turns if t.speaker == "agent" and t.normalized_text]
        if not agent_texts:
            return 0.0, []

        X = self._vectorizer.transform(agent_texts)
        probs = self._clf.predict_proba(X)[:, 1]
        top_idx = int(probs.argmax())
        max_prob = float(probs[top_idx])
        score = round(max(0.0, min(100.0, max_prob * 100.0)), 2)

        # Sparse CSR inspection avoids dense .toarray() allocation per call
        row = X[top_idx]
        scored_features = [
            (float(val * self._coefs[col]), str(self._feature_names[col]))
            for col, val in zip(row.indices, row.data)
            if val * self._coefs[col] > 0.05
        ]
        scored_features.sort(key=lambda item: item[0], reverse=True)
        top_features = [name for _, name in scored_features[:5]]

        return score, top_features


@dataclass(frozen=True)
class RiskAssessment:
    """Complete risk evaluation with transparent scoring breakdown."""

    risk_score: float
    risk_category: str  # LOW | MEDIUM | HIGH | CRITICAL
    has_critical_violation: bool
    breakdown: dict[str, Any] = field(default_factory=dict)


def classify_risk_category(score: float) -> str:
    """Map risk score [0, 100] to challenge-specified categories."""
    if score < 30.0:
        return "LOW"
    if score < 60.0:
        return "MEDIUM"
    if score < 80.0:
        return "HIGH"
    return "CRITICAL"


class RiskScoringEngine:
    """Deterministic, explainable compliance risk scoring engine."""

    def __init__(self, enable_ml_advisor: bool = True) -> None:
        self.enable_ml_advisor = enable_ml_advisor
        self.ml_advisor: MLRiskAdvisor | None = MLRiskAdvisor() if enable_ml_advisor else None

    def score(
        self,
        turns: Sequence[NormalizedTurn],
        violations: Sequence[PolicyViolation],
        pii_result: PIIScanResult,
    ) -> RiskAssessment:
        """Compute bounded [0, 100] heuristic risk score and detailed explanation."""
        rule_counts: Counter[str] = Counter()
        categories: set[str] = set()
        base_violation_score = 0.0
        repeat_violation_score = 0.0
        has_critical = False

        for v in violations:
            weight = SEVERITY_WEIGHTS.get(v.severity, 15.0)
            if v.severity == "CRITICAL":
                has_critical = True
            categories.add(v.category)

            if rule_counts[v.rule_id] == 0:
                base_violation_score += weight
            else:
                # Diminishing repeat penalty so multiple occurrences escalate risk cleanly
                repeat_violation_score += round(weight * 0.35, 2)
            rule_counts[v.rule_id] += 1

        # Breadth bonus when violations span distinct compliance categories
        breadth_bonus = min(12.0, max(0, len(categories) - 1) * 4.0) if categories else 0.0

        # PII exposure scoring: confirmed PII carries stronger weight than candidate patterns
        confirmed_pii_score = (
            min(35.0, 15.0 + 8.0 * (pii_result.confirmed_count - 1))
            if pii_result.confirmed_count > 0
            else 0.0
        )
        candidate_pii_score = (
            min(12.0, 5.0 + 3.0 * (pii_result.candidate_count - 1))
            if pii_result.candidate_count > 0
            else 0.0
        )
        pii_score = confirmed_pii_score + candidate_pii_score

        # Optional ML advisory signal: bounded positive adjustment only, never reduces score
        ml_advisory_score = 0.0
        ml_top_features: list[str] = []
        ml_advisory_bonus = 0.0
        if self.ml_advisor is not None:
            ml_advisory_score, ml_top_features = self.ml_advisor.score_agent_turns(turns)
            if ml_advisory_score >= 70.0:
                ml_advisory_bonus = round(min(10.0, (ml_advisory_score - 60.0) * 0.25), 2)

        raw_score = (
            base_violation_score
            + repeat_violation_score
            + breadth_bonus
            + pii_score
            + ml_advisory_bonus
        )

        # Invariant 3 enforcement: critical policy violations always land in CRITICAL [80, 100]
        critical_floor_applied = False
        if has_critical and raw_score < 80.0:
            raw_score = 80.0
            critical_floor_applied = True

        # Invariant 7 enforcement: strictly finite and clamped to [0, 100]
        if not math.isfinite(raw_score):
            raw_score = 100.0
        final_score = round(min(100.0, max(0.0, raw_score)), 2)
        category = classify_risk_category(final_score)

        breakdown = {
            "methodology": "heuristic_weighted_compliance_score_v1",
            "is_calibrated_probability": False,
            "note": (
                "Heuristic risk score (0-100) combining deterministic policy severity weights, "
                "repeat penalties, multi-category breadth, PII exposure, and optional advisory ML signal. "
                "Not a statistically calibrated probability."
            ),
            "components": {
                "base_violation_score": round(base_violation_score, 2),
                "repeat_violation_score": round(repeat_violation_score, 2),
                "multi_category_breadth_bonus": round(breadth_bonus, 2),
                "pii_confirmed_score": round(confirmed_pii_score, 2),
                "pii_candidate_score": round(candidate_pii_score, 2),
                "ml_advisory_bonus": ml_advisory_bonus,
            },
            "counts": {
                "total_violations": len(violations),
                "distinct_rules_triggered": len(rule_counts),
                "distinct_categories": len(categories),
                "pii_confirmed": pii_result.confirmed_count,
                "pii_candidate": pii_result.candidate_count,
            },
            "ml_advisor": {
                "enabled": self.enable_ml_advisor,
                "advisory_score": ml_advisory_score,
                "top_indicators": ml_top_features,
            },
            "critical_floor_applied": critical_floor_applied,
            "final_score": final_score,
            "risk_category": category,
        }

        return RiskAssessment(
            risk_score=final_score,
            risk_category=category,
            has_critical_violation=has_critical,
            breakdown=breakdown,
        )

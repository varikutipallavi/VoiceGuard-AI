"""Unit, false-positive, false-negative, and adversarial tests for PIIDetector."""

from __future__ import annotations

import pytest

from src.engines.pii_detector import PIIDetector, luhn_validate, verhoeff_validate


def _make_verhoeff_aadhaar(prefix_11: str = "23456789012") -> str:
    """Compute valid 12-digit Verhoeff Aadhaar test number (synthetic only)."""
    for d in range(10):
        cand = prefix_11 + str(d)
        if verhoeff_validate(cand):
            return f"{cand[:4]} {cand[4:8]} {cand[8:]}"
    raise RuntimeError("Could not generate synthetic Verhoeff number")


class TestPIIDetector:
    def setup_method(self) -> None:
        self.detector = PIIDetector()

    @pytest.mark.parametrize(
        ("text", "expected_type", "expected_status"),
        [
            ("Reach me at rohit.verma@example.com for KYC.", "EMAIL", "CONFIRMED"),
            ("Call me on +91-98765-43210 tomorrow.", "PHONE", "CONFIRMED"),
            ("My phone is (555) 234-5678.", "PHONE", "CONFIRMED"),
            ("PAN card number is ABCPK1234F.", "GOVT_ID", "CONFIRMED"),
            ("SSN is 123-45-6789.", "GOVT_ID", "CONFIRMED"),
            ("Card number is 4111 1111 1111 1111.", "PAYMENT_CARD", "CONFIRMED"),
            (f"My Aadhaar is {_make_verhoeff_aadhaar()}.", "GOVT_ID", "CONFIRMED"),
        ],
    )
    def test_confirmed_pii_detection_and_masking(
        self, text: str, expected_type: str, expected_status: str
    ) -> None:
        detections, masked = self.detector.scan_text(text)
        assert len(detections) == 1
        assert detections[0].entity_type == expected_type
        assert detections[0].confidence_status == expected_status
        assert not self.detector.contains_unmasked_confirmed_pii(masked)
        assert "[MASKED_" in masked

    @pytest.mark.parametrize(
        ("text", "expected_type"),
        [
            ("Bare ten digit value 9876543210 in message.", "PHONE"),
            ("My email is john.doe [at] example [dot] com.", "EMAIL"),
            ("Debit card number 4111 1111 1111 1112 failed checksum.", "PAYMENT_CARD"),
            ("Aadhaar number 2345 6789 0120 with invalid checksum.", "GOVT_ID"),
        ],
    )
    def test_candidate_pattern_distinction(self, text: str, expected_type: str) -> None:
        detections, masked = self.detector.scan_text(text)
        assert len(detections) == 1
        assert detections[0].entity_type == expected_type
        assert detections[0].confidence_status == "CANDIDATE_PATTERN"
        assert "[MASKED_" in masked

    @pytest.mark.parametrize(
        "benign_text",
        [
            "Your order ORD-9876543210 was created on 2026-12-05.",
            "Transaction TXN-9876543210123456 succeeded for Rs. 9876543210.",
            "Loan amount 100000 at 11.5 percent subject to eligibility.",
            "Reference ID REF-234567890123 is pending verification.",
            "Version 2.0.1 released without issues.",
        ],
    )
    def test_false_positive_resistance(self, benign_text: str) -> None:
        detections, masked = self.detector.scan_text(benign_text)
        assert detections == []
        assert masked == benign_text

    def test_multiple_pii_entities_masked_cleanly(self) -> None:
        text = (
            "Email ananya@example.com, phone +91 9876543210, "
            "and Visa 4111-1111-1111-1111."
        )
        detections, masked = self.detector.scan_text(text)
        types = {d.entity_type for d in detections}
        assert types == {"EMAIL", "PHONE", "PAYMENT_CARD"}
        assert "ananya@example.com" not in masked
        assert "9876543210" not in masked
        assert "4111-1111-1111-1111" not in masked
        assert not self.detector.contains_unmasked_confirmed_pii(masked)

    def test_checksum_helpers(self) -> None:
        assert luhn_validate("4111111111111111")
        assert not luhn_validate("4111111111111112")
        assert verhoeff_validate(_make_verhoeff_aadhaar().replace(" ", ""))

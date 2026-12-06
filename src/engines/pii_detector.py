"""
PII Detection and Redaction Engine.

Identifies Email addresses, Phone numbers, Government-ID-like patterns
(Aadhaar, PAN, US SSN), and Payment-Card-like patterns.

Key Safety Guarantees:
1. Distinguishes CONFIRMED sensitive values (checksum/format/context verified)
   from CANDIDATE_PATTERN detections.
2. Masks all detected sensitive spans before persistence, logging, or reporting.
3. Never stores raw PII values in database records or audit logs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

from src.utils.validators import NormalizedTurn


# Verhoeff tables for Aadhaar checksum verification
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_validate(number: str) -> bool:
    """Validate a numeric string using the Verhoeff checksum (used by Aadhaar)."""
    if not number.isdigit():
        return False
    c = 0
    for i, item in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(item)]]
    return c == 0


def luhn_validate(number: str) -> bool:
    """Validate a payment card digit sequence using the Luhn mod-10 algorithm."""
    if not number.isdigit() or not (13 <= len(number) <= 19):
        return False
    total = 0
    reverse_digits = number[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _looks_like_card_iin(digits: str) -> bool:
    """Check common payment card Issuer Identification Number prefixes."""
    if digits.startswith("4"):  # Visa
        return len(digits) in (13, 16, 19)
    if digits[:2] in {"51", "52", "53", "54", "55"} or (2221 <= int(digits[:4]) <= 2720):  # Mastercard
        return len(digits) == 16
    if digits[:2] in {"34", "37"}:  # Amex
        return len(digits) == 15
    if digits[:2] in {"60", "65", "81", "82"} or digits.startswith("508"):  # Discover / RuPay
        return len(digits) == 16
    return False


@dataclass(frozen=True)
class PIIDetection:
    """Structured PII finding containing only masked excerpts and metadata (no raw PII)."""

    entity_type: str  # EMAIL | PHONE | GOVT_ID | PAYMENT_CARD
    subtype: str  # e.g., EMAIL, IN_MOBILE, AADHAAR, PAN, SSN, PAYMENT_CARD
    confidence_status: str  # CONFIRMED | CANDIDATE_PATTERN
    masked_value: str
    turn_index: int
    span_start: int
    span_end: int
    value_hash_prefix: str


@dataclass(frozen=True)
class PIIScanResult:
    """Aggregated result of scanning normalized conversation turns for PII."""

    detections: list[PIIDetection]
    masked_turns: list[str]
    confirmed_count: int
    candidate_count: int


# Compiled regex patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_OBFUSCATED_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+\s*(?:\[at\]|\(at\)|\bat\b)\s*[A-Za-z0-9.\-]+\s*(?:\[dot\]|\(dot\)|\bdot\b)\s*[A-Za-z]{2,}\b",
    re.IGNORECASE,
)

# Payment card candidates: 13-19 digits separated by optional spaces or hyphens
_CARD_RE = re.compile(r"(?<![A-Za-z0-9\-])(?:\d[\s\-]?){12,18}\d(?![A-Za-z0-9\-])")

# Govt IDs (guarded against matching slices inside hyphenated UUIDs/reference tokens)
_SSN_RE = re.compile(r"(?<![A-Za-z0-9\-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![A-Za-z0-9\-])")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_AADHAAR_RE = re.compile(r"(?<![A-Za-z0-9\-])[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}(?![A-Za-z0-9\-])")

# Phone numbers (international +91/US/formatted or 10-digit Indian mobile)
_FORMATTED_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?:\+\d{1,3}[\s\-.]?)(?:\(?\d{2,5}\)?[\s\-.]?){2,4}\d{2,5}(?![A-Za-z0-9\-])"
    r"|(?<![A-Za-z0-9\-])\(\d{3}\)[\s\-.]?\d{3}[\s\-.]?\d{4}(?![A-Za-z0-9\-])"
    r"|(?<![A-Za-z0-9\-])\d{3}[\-.]\d{3}[\-.]\d{4}(?![A-Za-z0-9\-])"
)
_BARE_IN_MOBILE_RE = re.compile(r"(?<!\w)(?:0[\s\-]?)?[6-9]\d{9}(?!\w)")

# Context clues used to reduce false positives and differentiate CONFIRMED vs CANDIDATE_PATTERN
_PHONE_CONTEXT_RE = re.compile(r"\b(?:phone|mobile|cell|call|contact|whatsapp|reach|tel|number|mob)\b", re.IGNORECASE)
_NON_PHONE_ID_PREFIX_RE = re.compile(r"(?:txn|order|ord|inv|invoice|ref|ticket|loan|acct|id|utr)[\s\-:#]*$", re.IGNORECASE)
_CARD_CONTEXT_RE = re.compile(r"\b(?:card|visa|mastercard|rupay|amex|debit|credit|pan\s+number\s+on\s+card)\b", re.IGNORECASE)
_AADHAAR_CONTEXT_RE = re.compile(r"\b(?:aadhaar|aadhar|uidai|uid)\b", re.IGNORECASE)
_CURRENCY_PREFIX_RE = re.compile(r"(?:rs\.?|inr|usd|\$|€|£|amount|balance|emi)\s*$", re.IGNORECASE)


class PIIDetector:
    """Deterministic regex + checksum PII detection and masking engine."""

    @staticmethod
    def _hash_prefix(raw_value: str) -> str:
        normalized = re.sub(r"\s+", "", raw_value.lower())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _mask_value(entity_type: str, raw_value: str) -> str:
        digits = re.sub(r"\D", "", raw_value)
        if entity_type == "EMAIL":
            if "@" in raw_value:
                local, domain = raw_value.split("@", 1)
                prefix = local[0] if local else "*"
                return f"[MASKED_EMAIL:{prefix}***@{domain}]"
            return "[MASKED_EMAIL]"
        if entity_type == "PAYMENT_CARD":
            tail = digits[-4:] if len(digits) >= 4 else "****"
            return f"[MASKED_PAYMENT_CARD:****{tail}]"
        if entity_type == "PHONE":
            tail = digits[-3:] if len(digits) >= 4 else "***"
            return f"[MASKED_PHONE:***_{tail}]"
        if entity_type == "GOVT_ID":
            return "[MASKED_GOVT_ID]"
        return "[MASKED_PII]"

    def scan_text(self, text: str, turn_index: int = 0) -> tuple[list[PIIDetection], str]:
        """
        Scan a single turn/string for PII, returning detections and masked text.
        Priority order avoids overlapping double-matches (e.g., card digits matched as phone).
        """
        if not text:
            return [], ""

        candidates: list[tuple[int, int, str, str, str, str]] = []
        # Tuple format: (start, end, entity_type, subtype, confidence_status, raw_value)

        # 1. Emails (standard and obfuscated)
        for match in _EMAIL_RE.finditer(text):
            candidates.append((match.start(), match.end(), "EMAIL", "EMAIL", "CONFIRMED", match.group(0)))

        for match in _OBFUSCATED_EMAIL_RE.finditer(text):
            candidates.append((match.start(), match.end(), "EMAIL", "OBFUSCATED_EMAIL", "CANDIDATE_PATTERN", match.group(0)))

        # 2. Payment Cards (13-19 digits + Luhn check)
        for match in _CARD_RE.finditer(text):
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if not (13 <= len(digits) <= 19):
                continue
            prefix_ctx = text[max(0, match.start() - 25) : match.start()]
            surrounding_ctx = text[max(0, match.start() - 35) : min(len(text), match.end() + 25)]

            if _NON_PHONE_ID_PREFIX_RE.search(prefix_ctx) and not _CARD_CONTEXT_RE.search(surrounding_ctx):
                continue

            if luhn_validate(digits) and (_looks_like_card_iin(digits) or _CARD_CONTEXT_RE.search(surrounding_ctx)):
                candidates.append((match.start(), match.end(), "PAYMENT_CARD", "PAYMENT_CARD", "CONFIRMED", raw))
            elif _CARD_CONTEXT_RE.search(surrounding_ctx) and len(digits) in (15, 16):
                candidates.append((match.start(), match.end(), "PAYMENT_CARD", "PAYMENT_CARD", "CANDIDATE_PATTERN", raw))

        # 3. Government IDs (SSN, PAN, Aadhaar)
        for match in _SSN_RE.finditer(text):
            candidates.append((match.start(), match.end(), "GOVT_ID", "SSN", "CONFIRMED", match.group(0)))

        for match in _PAN_RE.finditer(text):
            raw = match.group(0)
            status = "CONFIRMED" if raw[3] in "PCHFATBLJG" else "CANDIDATE_PATTERN"
            candidates.append((match.start(), match.end(), "GOVT_ID", "PAN", status, raw))

        for match in _AADHAAR_RE.finditer(text):
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if len(digits) != 12:
                continue
            prefix_ctx = text[max(0, match.start() - 20) : match.start()]
            surrounding_ctx = text[max(0, match.start() - 35) : min(len(text), match.end() + 25)]
            if _NON_PHONE_ID_PREFIX_RE.search(prefix_ctx) and not _AADHAAR_CONTEXT_RE.search(surrounding_ctx):
                continue
            has_sep = (" " in raw) or ("-" in raw)
            if verhoeff_validate(digits) and (has_sep or _AADHAAR_CONTEXT_RE.search(surrounding_ctx)):
                candidates.append((match.start(), match.end(), "GOVT_ID", "AADHAAR", "CONFIRMED", raw))
            elif _AADHAAR_CONTEXT_RE.search(surrounding_ctx):
                candidates.append((match.start(), match.end(), "GOVT_ID", "AADHAAR", "CANDIDATE_PATTERN", raw))

        # 4. Phone Numbers (formatted + bare mobile with false-positive guards)
        for match in _FORMATTED_PHONE_RE.finditer(text):
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if not (10 <= len(digits) <= 15):
                continue
            prefix_ctx = text[max(0, match.start() - 20) : match.start()]
            if _NON_PHONE_ID_PREFIX_RE.search(prefix_ctx) or _CURRENCY_PREFIX_RE.search(prefix_ctx):
                continue
            candidates.append((match.start(), match.end(), "PHONE", "FORMATTED_PHONE", "CONFIRMED", raw))

        for match in _BARE_IN_MOBILE_RE.finditer(text):
            raw = match.group(0)
            prefix_ctx = text[max(0, match.start() - 20) : match.start()]
            surrounding_ctx = text[max(0, match.start() - 35) : min(len(text), match.end() + 25)]
            if _NON_PHONE_ID_PREFIX_RE.search(prefix_ctx) or _CURRENCY_PREFIX_RE.search(prefix_ctx):
                continue
            status = "CONFIRMED" if _PHONE_CONTEXT_RE.search(surrounding_ctx) else "CANDIDATE_PATTERN"
            candidates.append((match.start(), match.end(), "PHONE", "MOBILE_10_DIGIT", status, raw))

        # Resolve overlapping spans: prefer earlier start, then longer span, then CONFIRMED over CANDIDATE
        priority_rank = {"CONFIRMED": 0, "CANDIDATE_PATTERN": 1}
        candidates.sort(key=lambda c: (c[0], -(c[1] - c[0]), priority_rank.get(c[4], 2)))

        accepted: list[tuple[int, int, str, str, str, str]] = []
        last_end = -1
        for item in candidates:
            start, end = item[0], item[1]
            if start >= last_end:
                accepted.append(item)
                last_end = end

        if not accepted:
            return [], text

        detections: list[PIIDetection] = []
        masked_parts: list[str] = []
        cursor = 0
        for start, end, entity_type, subtype, status, raw_val in accepted:
            masked_tok = self._mask_value(entity_type, raw_val)
            masked_parts.append(text[cursor:start])
            masked_parts.append(masked_tok)
            cursor = end

            detections.append(
                PIIDetection(
                    entity_type=entity_type,
                    subtype=subtype,
                    confidence_status=status,
                    masked_value=masked_tok,
                    turn_index=turn_index,
                    span_start=start,
                    span_end=end,
                    value_hash_prefix=self._hash_prefix(raw_val),
                )
            )
        masked_parts.append(text[cursor:])
        return detections, "".join(masked_parts)

    def scan_turns(self, turns: Sequence[NormalizedTurn]) -> PIIScanResult:
        """Scan all turns of a conversation and produce masked transcript turns."""
        all_detections: list[PIIDetection] = []
        masked_turns: list[str] = []
        confirmed = 0
        candidate = 0

        for turn in turns:
            detections, masked_text = self.scan_text(turn.text, turn_index=turn.turn_index)
            all_detections.extend(detections)
            masked_turns.append(masked_text)
            for det in detections:
                if det.confidence_status == "CONFIRMED":
                    confirmed += 1
                else:
                    candidate += 1

        return PIIScanResult(
            detections=all_detections,
            masked_turns=masked_turns,
            confirmed_count=confirmed,
            candidate_count=candidate,
        )

    def contains_unmasked_confirmed_pii(self, text: str) -> bool:
        """
        Verify Invariant 4: confirm no CONFIRMED PII remains unmasked in an output string.
        """
        detections, _ = self.scan_text(text, turn_index=0)
        return any(d.confidence_status == "CONFIRMED" for d in detections)

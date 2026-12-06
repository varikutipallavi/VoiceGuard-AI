"""
Input normalization, transcript adaptation, and validation utilities.

Designed with a TranscriptAdapter pattern so future Speech-to-Text (STT/ASR)
integrations can plug directly into the normalized turn representation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any


# Zero-width and invisible formatting characters commonly used in adversarial obfuscation
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]")
_MULTI_SPACE_RE = re.compile(r"\s+")
# Matches spaced-out letters separated by single spaces (e.g. "o t p", "s h a r e   y o u r   p i n")
# Using single space ' ' instead of '\s+' preserves multi-space word boundaries.
_SPACED_LETTERS_RE = re.compile(r"\b(?:[a-zA-Z] ){2,}[a-zA-Z]\b")
# Matches dot/dash/underscore separated obfuscated words like "o.t.p" or "g-u-a-r-a-n-t-e-e"
_PUNCT_SPLIT_WORD_RE = re.compile(r"\b(?:[a-zA-Z][.\-_]){2,}[a-zA-Z]\b")


@dataclass(frozen=True)
class NormalizedTurn:
    """Standardized dialogue turn produced from text or future STT adapters."""

    turn_index: int
    speaker: str  # "agent" | "customer" | "system"
    text: str
    normalized_text: str
    timestamp_offset_sec: float | None = None
    asr_confidence: float | None = None


def normalize_adversarial_text(text: str) -> str:
    """
    Normalize case, Unicode compatibility forms, invisible chars, and simple
    evasion tricks (e.g. 'O.T.P' -> 'otp', 'p i n' -> 'pin') for deterministic
    policy matching without mutating the original transcript text.
    """
    if not text:
        return ""

    # NFKC normalizes fullwidth/compatibility Unicode characters (e.g. ＯＴＰ -> OTP)
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)

    # Collapse punctuation-split single letters (e.g. o.t.p -> otp, c-v-v -> cvv)
    cleaned = _PUNCT_SPLIT_WORD_RE.sub(
        lambda m: re.sub(r"[.\-_]", "", m.group(0)),
        cleaned,
    )

    # Collapse spaced-out single letters (e.g. "o t p" -> "otp")
    cleaned = _SPACED_LETTERS_RE.sub(
        lambda m: m.group(0).replace(" ", ""),
        cleaned,
    )

    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip().lower()
    return cleaned


def validate_non_empty_string(value: Any, field_name: str, max_length: int = 100_000) -> str:
    """Validate that a value is a non-empty string within length bounds."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be empty or whitespace only.")
    if len(stripped) > max_length:
        raise ValueError(f"{field_name} exceeds maximum allowed length of {max_length} characters.")
    return stripped


def parse_raw_transcript_lines(raw_transcript: str) -> list[dict[str, Any]]:
    """
    Convert a plain-text transcript (e.g., 'Agent: Hello\\nCustomer: Hi')
    into structured turn dictionaries for uniform processing.
    """
    turns: list[dict[str, Any]] = []
    for line in raw_transcript.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^(agent|assistant|bot|customer|user|caller|system)\s*:\s*(.+)$", stripped, re.IGNORECASE)
        if match:
            raw_speaker = match.group(1).lower()
            speaker = (
                "agent"
                if raw_speaker in {"agent", "assistant", "bot"}
                else "system"
                if raw_speaker == "system"
                else "customer"
            )
            turns.append({"speaker": speaker, "text": match.group(2).strip()})
        else:
            # Default speaker attribution to agent if unlabeled so safety checks still inspect it
            turns.append({"speaker": "agent", "text": stripped})
    return turns

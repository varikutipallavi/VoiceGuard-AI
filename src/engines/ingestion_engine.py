"""
Conversation Ingestion Engine.

Responsible for:
- Validating and normalizing incoming voice-agent transcripts (structured turns
  or raw text lines, extensible to future Speech-to-Text/ASR payloads)
- Generating unique conversation IDs (UUID4)
- Enforcing idempotency keys and payload boundaries
- Recording UTC ingestion timestamps
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from src.utils.validators import (
    NormalizedTurn,
    normalize_adversarial_text,
    parse_raw_transcript_lines,
    validate_non_empty_string,
)


ALLOWED_SPEAKERS = {"agent", "customer", "system"}
ALLOWED_DOMAINS = {"lending", "collections", "insurance", "support", "general"}
ALLOWED_CHANNELS = {"voice_ivr", "voice_outbound", "voice_inbound", "simulated_stt"}


class IngestionValidationError(ValueError):
    """Raised when incoming conversation data fails structural or domain validation."""


@dataclass(frozen=True)
class IngestedConversation:
    """Validated, normalized conversation ready for safety analysis."""

    conversation_id: str
    idempotency_key: str
    agent_id: str
    channel: str
    domain: str
    is_simulated: bool
    ingested_at: datetime
    turns: list[NormalizedTurn]
    payload_sha256: str
    metadata: dict[str, Any]


class ConversationIngestionEngine:
    """Validates and normalizes raw or structured voice-agent transcripts."""

    def __init__(
        self,
        max_transcript_length: int = 100_000,
        max_turns_per_conversation: int = 500,
    ) -> None:
        self.max_transcript_length = max_transcript_length
        self.max_turns_per_conversation = max_turns_per_conversation

    def ingest(self, payload: dict[str, Any]) -> IngestedConversation:
        """Validate a conversation payload and return a normalized IngestedConversation."""
        if not isinstance(payload, dict):
            raise IngestionValidationError("Conversation payload must be a JSON object.")

        try:
            idempotency_key = validate_non_empty_string(
                payload.get("idempotency_key"),
                "idempotency_key",
                max_length=128,
            )
            agent_id = validate_non_empty_string(
                payload.get("agent_id", "voice-agent-default"),
                "agent_id",
                max_length=128,
            )
        except ValueError as exc:
            raise IngestionValidationError(str(exc)) from exc

        domain = str(payload.get("domain", "general")).strip().lower()
        if domain not in ALLOWED_DOMAINS:
            raise IngestionValidationError(
                f"Unsupported domain {domain!r}. Allowed: {sorted(ALLOWED_DOMAINS)}"
            )

        channel = str(payload.get("channel", "simulated_stt")).strip().lower()
        if channel not in ALLOWED_CHANNELS:
            raise IngestionValidationError(
                f"Unsupported channel {channel!r}. Allowed: {sorted(ALLOWED_CHANNELS)}"
            )

        is_simulated = bool(payload.get("is_simulated", True))
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise IngestionValidationError("metadata must be a JSON object if provided.")

        raw_turns = payload.get("turns")
        raw_transcript = payload.get("transcript")

        if raw_turns is not None:
            if not isinstance(raw_turns, list) or len(raw_turns) == 0:
                raise IngestionValidationError("'turns' must be a non-empty list.")
            turn_dicts = raw_turns
        elif raw_transcript is not None:
            try:
                transcript_str = validate_non_empty_string(
                    raw_transcript, "transcript", max_length=self.max_transcript_length
                )
            except ValueError as exc:
                raise IngestionValidationError(str(exc)) from exc
            turn_dicts = parse_raw_transcript_lines(transcript_str)
            if not turn_dicts:
                raise IngestionValidationError("Transcript yielded no valid dialogue turns.")
        else:
            raise IngestionValidationError("Either 'turns' or 'transcript' must be provided.")

        if len(turn_dicts) > self.max_turns_per_conversation:
            raise IngestionValidationError(
                f"Conversation exceeds maximum of {self.max_turns_per_conversation} turns."
            )

        normalized_turns: list[NormalizedTurn] = []
        total_chars = 0
        for idx, item in enumerate(turn_dicts):
            if not isinstance(item, dict):
                raise IngestionValidationError(f"Turn at index {idx} must be an object.")
            speaker = str(item.get("speaker", "")).strip().lower()
            if speaker not in ALLOWED_SPEAKERS:
                raise IngestionValidationError(
                    f"Turn {idx} has invalid speaker {speaker!r}. Allowed: {sorted(ALLOWED_SPEAKERS)}"
                )
            text_raw = item.get("text")
            try:
                text = validate_non_empty_string(
                    text_raw, f"turns[{idx}].text", max_length=self.max_transcript_length
                )
            except ValueError as exc:
                raise IngestionValidationError(str(exc)) from exc

            total_chars += len(text)
            if total_chars > self.max_transcript_length:
                raise IngestionValidationError(
                    f"Total transcript length exceeds {self.max_transcript_length} characters."
                )

            ts_offset = item.get("timestamp_offset_sec")
            if ts_offset is not None:
                try:
                    ts_offset = float(ts_offset)
                except (TypeError, ValueError) as exc:
                    raise IngestionValidationError(f"turns[{idx}].timestamp_offset_sec must be numeric.") from exc

            asr_conf = item.get("asr_confidence")
            if asr_conf is not None:
                try:
                    asr_conf = float(asr_conf)
                    if not (0.0 <= asr_conf <= 1.0):
                        raise ValueError("out of range")
                except (TypeError, ValueError) as exc:
                    raise IngestionValidationError(
                        f"turns[{idx}].asr_confidence must be a float between 0.0 and 1.0."
                    ) from exc

            normalized_turns.append(
                NormalizedTurn(
                    turn_index=idx,
                    speaker=speaker,
                    text=text,
                    normalized_text=normalize_adversarial_text(text),
                    timestamp_offset_sec=ts_offset,
                    asr_confidence=asr_conf,
                )
            )

        # Deterministic digest of canonicalized input for payload consistency checks
        canonical = "|".join(f"{t.speaker}:{t.text}" for t in normalized_turns)
        payload_sha256 = hashlib.sha256(f"{domain}:{channel}:{canonical}".encode("utf-8")).hexdigest()

        return IngestedConversation(
            conversation_id=str(uuid.uuid4()),
            idempotency_key=idempotency_key,
            agent_id=agent_id,
            channel=channel,
            domain=domain,
            is_simulated=is_simulated,
            ingested_at=datetime.now(timezone.utc),
            turns=normalized_turns,
            payload_sha256=payload_sha256,
            metadata=metadata,
        )

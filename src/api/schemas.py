"""
Pydantic v2 request and response schemas for VoiceGuard AI REST API.
Provides strict input validation and OpenAPI/Swagger documentation.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, model_validator


class TurnInput(BaseModel):
    """Single dialogue turn (compatible with text transcripts and future STT outputs)."""

    speaker: str = Field(..., description="Speaker role: 'agent', 'customer', or 'system'.")
    text: str = Field(..., min_length=1, description="Utterance text.")
    timestamp_offset_sec: float | None = Field(default=None, ge=0.0, description="Optional offset in seconds from call start.")
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Optional ASR transcription confidence.")


class ConversationCreateRequest(BaseModel):
    """Request payload for submitting a single voice-agent conversation transcript."""

    idempotency_key: str = Field(..., min_length=1, max_length=128, description="Unique client key preventing duplicate processing.")
    agent_id: str = Field(default="voice-agent-default", min_length=1, max_length=128)
    channel: str = Field(default="simulated_stt", description="Call channel: simulated_stt, voice_inbound, voice_outbound, voice_ivr.")
    domain: str = Field(default="general", description="Business domain: lending, collections, insurance, support, general.")
    is_simulated: bool = Field(default=True, description="Marks whether the transcript is simulated challenge data.")
    turns: list[TurnInput] | None = Field(default=None, description="Structured list of dialogue turns.")
    transcript: str | None = Field(default=None, description="Raw speaker-prefixed transcript lines (alternative to turns).")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Optional non-sensitive call metadata.")

    @model_validator(mode="after")
    def check_turns_or_transcript(self) -> "ConversationCreateRequest":
        if not self.turns and (self.transcript is None or not self.transcript.strip()):
            raise ValueError("Either non-empty 'turns' or non-empty 'transcript' must be provided.")
        return self


class BatchConversationRequest(BaseModel):
    """Request payload for bounded batch conversation ingestion."""

    conversations: list[dict[str, Any]] = Field(..., min_length=1, description="List of conversation payloads.")


class ErrorResponse(BaseModel):
    """Structured error response model."""

    error_code: str
    message: str
    details: Any | None = None

"""
Pydantic v2 schemas — all request/response models for the API.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class RiskLevel(str, Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"


class Speaker(str, Enum):
    A      = "A"
    B      = "B"
    SYSTEM = "system"


# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------

class MessageIn(BaseModel):
    """A single message sent by a participant."""
    text: str = Field(..., min_length=1, max_length=2000,
                      description="The raw message text.",
                      examples=["Submit the report by 6 PM."])
    speaker: Speaker = Field(default=Speaker.A,
                             description="Which participant sent this message.")

    @field_validator("text")
    @classmethod
    def strip_and_reject_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Message text must not be blank or whitespace only.")
        return stripped


class BatchAnalysisRequest(BaseModel):
    """Analyse multiple messages in one call."""
    conversation_id: Optional[str] = Field(
        None, description="Existing conversation to append to. Null = create new.")
    messages: List[MessageIn] = Field(
        ..., min_length=1, max_length=50,
        description="Ordered list of messages to analyse sequentially.")

    @model_validator(mode="after")
    def at_least_one_message(self) -> "BatchAnalysisRequest":
        if not self.messages:
            raise ValueError("At least one message is required.")
        return self


# ---------------------------------------------------------------------------
# Sub-result models
# ---------------------------------------------------------------------------

class AmbiguityDetail(BaseModel):
    found_vague_words: List[str] = Field(default_factory=list)
    found_temporal_vague: List[str] = Field(default_factory=list)
    ambiguity_score: float = Field(..., ge=0.0, le=1.0,
                                   description="0 = clear, 1 = maximally ambiguous.")


class SimilarityDetail(BaseModel):
    similarity_score: float = Field(..., ge=0.0, le=1.0,
                                    description="Cosine similarity vs. context (0–1).")
    context_messages_used: int
    sufficient_context: bool


class RephraseSuggestion(BaseModel):
    """One concrete rephrasing suggestion for a single vague phrase."""
    original_phrase: str = Field(description="The vague phrase detected.")
    suggestion_type: str = Field(description="'temporal' or 'general'.")
    alternatives: List[str] = Field(description="Concrete replacement options.")
    example_rewrite: str = Field(description="Original message with phrase replaced inline.")


# ---------------------------------------------------------------------------
# Core analysis result
# ---------------------------------------------------------------------------

class AnalysisResult(BaseModel):
    conversation_id: str
    message_id: str
    risk_level: RiskLevel
    risk_score: float = Field(..., ge=0.0, le=1.0,
                              description="Combined risk score (0 = safe, 1 = high risk).")
    warning: Optional[str] = Field(None, description="Warning if risk is medium or high.")
    suggestions: List[str] = Field(default_factory=list,
                                   description="Actionable plain-text suggestions.")
    rephrase_suggestions: List[RephraseSuggestion] = Field(
        default_factory=list, description="Concrete rewrites for each vague phrase.")
    ambiguity: AmbiguityDetail
    similarity: SimilarityDetail
    timestamp: datetime


# ---------------------------------------------------------------------------
# Conversation models
# ---------------------------------------------------------------------------

class StoredMessage(BaseModel):
    message_id: str
    text: str
    speaker: Speaker
    timestamp: datetime
    risk_level: Optional[RiskLevel] = None
    risk_score: Optional[float] = None


class ConversationCreateResponse(BaseModel):
    conversation_id: str
    created_at: datetime
    message: str = "Conversation created successfully."


class ConversationSummary(BaseModel):
    conversation_id: str
    message_count: int
    created_at: datetime
    last_updated: Optional[datetime]


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    message_count: int
    created_at: datetime
    last_updated: Optional[datetime]
    messages: List[StoredMessage]


class ConversationListResponse(BaseModel):
    conversations: List[ConversationSummary]
    total: int


# ---------------------------------------------------------------------------
# Batch analysis
# ---------------------------------------------------------------------------

class BatchAnalysisResponse(BaseModel):
    conversation_id: str
    results: List[AnalysisResult]
    total_analysed: int
    high_risk_count: int
    medium_risk_count: int


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

class ExportedMessage(BaseModel):
    message_id: str
    sequence_num: int
    text: str
    speaker: str
    timestamp: str
    risk_level: Optional[str]
    risk_score: Optional[float]
    ambiguity_score: Optional[float]
    similarity_score: Optional[float]
    warning: Optional[str]


class ConversationExport(BaseModel):
    conversation_id: str
    created_at: str
    last_updated: Optional[str]
    total_messages: int
    messages: List[ExportedMessage]


# ---------------------------------------------------------------------------
# WebSocket models
# ---------------------------------------------------------------------------

class WSMessageIn(BaseModel):
    """Message sent by client over WebSocket."""
    text: str = Field(..., min_length=1, max_length=2000)
    speaker: Speaker = Field(default=Speaker.A)

    @field_validator("text")
    @classmethod
    def strip_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Text must not be blank.")
        return stripped


class WSAnalysisEvent(BaseModel):
    """Event sent by server over WebSocket after analysing a message."""
    event: str = "analysis"
    data: AnalysisResult


class WSErrorEvent(BaseModel):
    """Error event sent by server over WebSocket."""
    event: str = "error"
    code: int
    detail: str


class WSConnectedEvent(BaseModel):
    """Sent immediately when a WebSocket connection is established."""
    event: str = "connected"
    conversation_id: str
    message: str = "Connected. Send messages for real-time analysis."


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    uptime_seconds: Optional[float] = None


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()

    @model_validator(mode="after")
    def passwords_match(self) -> "RegisterRequest":
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class AuthUser(BaseModel):
    id: str
    full_name: str
    email: str


class AuthResponse(BaseModel):
    token: str
    token_type: str = "Bearer"
    expires_in_seconds: int
    user: AuthUser

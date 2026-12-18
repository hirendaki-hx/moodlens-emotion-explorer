from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

MAX_TEXT_LENGTH = 500

EmotionLabel = Literal["anger", "fear", "joy", "love", "sadness", "surprise"]
ConfidenceLabel = Literal["low", "medium", "high"]
StatusColor = Literal["green", "yellow", "red"]
GeminiConnectionStatus = Literal[
    "verified", "not_configured", "not_verified", "error"
]


def validate_text_value(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Field 'text' must be a string.")
    text = value.strip()
    if not text:
        raise ValueError("Text must not be empty or whitespace only.")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError("Text must be 500 characters or fewer.")
    if not any(("a" <= char <= "z") or ("A" <= char <= "Z") for char in text):
        raise ValueError("Text must contain at least one ASCII letter.")
    return text


class _TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: object) -> str:
        return validate_text_value(value)


class PredictRequest(_TextRequest):
    pass


class GeminiTextRequest(_TextRequest):
    pass


class PredictionResponse(BaseModel):
    predicted_emotion: str
    scores: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    supported_emotions: list[str]


class GeminiCorrectionResponse(BaseModel):
    original_sentence: str
    corrected_sentence: str
    correction_needed: bool


class GeminiAnalysisResponse(BaseModel):
    analyzed_sentence: str
    predicted_emotion: EmotionLabel
    explanation: str
    confidence: ConfidenceLabel
    disclaimer: str = "AI-assisted interpretation, not a verified fact."


class BackendStatus(BaseModel):
    status: StatusColor
    reachable: bool
    model_loaded: bool
    last_checked_at: datetime
    message: str


class GeminiStatus(BaseModel):
    status: StatusColor
    configured: bool
    connection_verified: bool
    connection_status: GeminiConnectionStatus
    model: str
    last_successful_check: datetime | None
    last_checked_at: datetime | None
    message: str


class StatusResponse(BaseModel):
    backend: BackendStatus
    gemini: GeminiStatus
    checked_at: datetime

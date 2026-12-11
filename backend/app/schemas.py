"""Pydantic API schemas for SolarShield Backend."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


InspectorStatus = Literal["pending", "approved", "needs_onsite", "rejected"]
GenAIProvider = Literal["xai", "groq", "gemini", "openai", "custom"]


class GenerateNoteRequest(BaseModel):
    provider: GenAIProvider = "xai"
    api_key: str = Field(..., min_length=6, max_length=512)
    model: str | None = Field(default=None, max_length=120)
    custom_base_url: str | None = Field(default=None, max_length=300)


class InspectorReviewRequest(BaseModel):
    inspector_status: InspectorStatus
    inspector_name: str = Field(..., min_length=2, max_length=120)
    inspector_notes: str = Field(default="", max_length=1000)


class InspectionSummaryResponse(BaseModel):
    id: int
    created_at: datetime
    inspection_mode: str
    filename: str
    predicted_class: str
    calibrated_confidence: float
    severity: str
    review_flag: bool
    inspector_status: str
    inspector_name: str | None = None
    inference_ms: float


class InspectionDetailResponse(BaseModel):
    id: int
    created_at: datetime
    inspection_mode: str
    filename: str
    deployment_mode: str
    models_used: list[str]
    predicted_class_id: int
    predicted_class: str
    calibrated_confidence: float
    severity: str
    calibrated_probabilities: dict[str, float]
    entropy_ratio: float
    ensemble_disagreement: float
    review_flag: bool
    review_reasons: list[str]
    input_warnings: list[str]
    image_metadata: dict[str, Any]
    xai_method: str | None = None
    xai_model: str | None = None
    focus_regions: list[dict[str, Any]] = []
    original_image_base64: str | None = None
    attention_map_base64: str | None = None
    comparison_panel_base64: str | None = None
    ai_inspection_note: dict[str, Any] = {}
    inference_ms: float
    inspector_status: str
    inspector_name: str | None = None
    inspector_notes: str | None = None
    reviewed_at: datetime | None = None


class SampleItemResponse(BaseModel):
    sample_id: str
    label: str
    description: str
    expected_behavior: str
    filename: str

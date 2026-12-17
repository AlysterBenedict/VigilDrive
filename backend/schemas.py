"""Pydantic v2 request and response schemas for VigilDrive API."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    device: str
    cuda_available: bool
    active_ensemble: str
    member_count: int
    fast_model: str
    gradcam_model: str
    classes: int = 10


class ClassProbability(BaseModel):
    class_id: str
    class_index: int
    label: str
    probability: float
    risk_tier: str


class PredictionResponse(BaseModel):
    class_id: str
    class_index: int
    label: str
    confidence: float
    risk_tier: Literal["Safe", "Moderate", "High", "Critical"]
    severity_score: int
    recommendation: str
    probabilities: list[ClassProbability]
    latency_ms: float
    device: str
    model_mode: Literal["ensemble", "fast"]
    tta_enabled: bool
    gradcam_base64: Optional[str] = None
    image_width: int
    image_height: int


class BatchFramePrediction(BaseModel):
    filename: str
    class_id: str
    label: str
    confidence: float
    risk_tier: Literal["Safe", "Moderate", "High", "Critical"]
    severity_score: int
    latency_ms: float
    gradcam_base64: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    total_frames: int
    safe_count: int
    distracted_count: int
    safety_score: float = Field(..., description="Percentage of safe frames (0-100) weighted by confidence")
    top_distraction: Optional[str] = None
    risk_breakdown: dict[str, int]
    total_latency_ms: float
    frames: list[BatchFramePrediction]


class SampleItem(BaseModel):
    filename: str
    source: str
    driver_id: Optional[str] = None
    true_class_id: Optional[str] = None
    true_label: str
    url: str


class ModelInfoResponse(BaseModel):
    champion: dict[str, Any]
    legacy_baseline: Optional[dict[str, Any]] = None
    ensemble_config: dict[str, Any]
    experiments: list[dict[str, Any]]
    class_metadata: dict[str, dict[str, Any]]
    split_summary: dict[str, Any]

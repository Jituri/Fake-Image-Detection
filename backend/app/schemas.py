"""Pydantic response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

PredictionLabel = Literal[
    "Likely Authentic",
    "Potentially Manipulated",
    "Uncertain",
    "No face detected",
]


class ImagePredictionResponse(BaseModel):
    id: int | None = None
    filename: str
    media_type: Literal["image"] = "image"
    model_key: str
    model_display_name: str
    face_detected: bool
    face_score: float | None = None
    label: PredictionLabel
    score: float | None = Field(default=None, description="Estimated probability of manipulation [0..1]")
    threshold: float
    uncertainty_margin: float
    face_data_url: str | None = None
    heatmap_data_url: str | None = None
    heatmap_method: str | None = None
    fft_data_url: str | None = None
    disclaimer: str
    created_at: str


class VideoFrameResult(BaseModel):
    frame_index: int
    timestamp_sec: float
    face_detected: bool
    score: float | None = None
    label: PredictionLabel


class VideoPredictionResponse(BaseModel):
    id: int | None = None
    filename: str
    media_type: Literal["video"] = "video"
    model_key: str
    model_display_name: str
    total_video_frames: int
    sampled_frames: int
    faces_detected_frames: int
    label: PredictionLabel
    score: float | None = None
    threshold: float
    uncertainty_margin: float
    frames: list[VideoFrameResult]
    representative_face_data_url: str | None = None
    representative_heatmap_data_url: str | None = None
    heatmap_method: str | None = None
    representative_fft_data_url: str | None = None
    disclaimer: str
    created_at: str


class HistoryItem(BaseModel):
    id: int
    filename: str
    media_type: str
    model_key: str
    label: str
    score: float | None = None
    threshold: float
    face_detected: bool
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class HealthResponse(BaseModel):
    status: str
    default_model: str
    available_models: list[str]


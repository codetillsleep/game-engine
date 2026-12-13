"""Pydantic schemas for asset analysis endpoints (P2-05)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

RepairOpName = Literal[
    "merge_duplicates",
    "drop_degenerate",
    "stitch_t_junctions",
    "split_non_manifold",
    "drop_loose_parts",
    "fill_small_holes",
    "fix_winding",
]

AssetClassName = Literal[
    "humanoid",
    "stylized_humanoid",
    "quadruped",
    "creature",
    "prop",
    "vehicle",
    "environment",
    "unknown",
]


class AnalyzeAssetRequest(BaseModel):
    """Request payload for POST /v1/assets/{asset_id}:analyze."""

    version_id: str | None = Field(default=None, max_length=36)
    force: bool = False


class AssetAnalysisOut(BaseModel):
    """Serialized AssetAnalysis record with decoded AnalysisReport JSON."""

    id: str
    org_id: str
    asset_id: str
    asset_version_id: str
    input_sha256: str
    pipeline_version: str
    schema_version: str
    storage_key: str
    compute_time_ms: int | None
    report: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class AnalyzeAssetResponse(BaseModel):
    """Response for POST /v1/assets/{asset_id}:analyze."""

    cached: bool
    job_id: str | None
    status: str
    analysis: AssetAnalysisOut | None = None


class RepairAssetRequest(BaseModel):
    """Request payload for POST /v1/assets/{asset_id}:repair."""

    version_id: str | None = Field(default=None, max_length=36)
    operations: list[RepairOpName] | None = None
    max_hole_edges: int = Field(default=16, ge=3, le=128)
    min_component_face_ratio: float = Field(default=0.05, ge=0.0, le=0.5)


class RepairAssetResponse(BaseModel):
    """Response for POST /v1/assets/{asset_id}:repair."""

    job_id: str
    status: str
    source_version_id: str
    target_version_id: str
    target_version_number: int
    operations: list[str]


class LandmarkPointOut(BaseModel):
    """Canonical landmark coordinate prediction in meters."""

    id: str
    xyz: list[float]
    confidence: float
    method: str


class PoseSummaryOut(BaseModel):
    """Predicted humanoid pose, up-axis, and facing orientation."""

    pose: str
    pose_confidence: float
    up_axis: str
    up_axis_confidence: float
    facing: str
    facing_confidence: float


class AssetLandmarksOut(BaseModel):
    """Serialized AssetLandmarks response for GET /v1/assets/{id}/landmarks."""

    id: str
    org_id: str
    asset_id: str
    asset_version_id: str
    landmarks: list[LandmarkPointOut]
    pose: PoseSummaryOut
    model_name: str
    model_version: str
    input_sha256: str
    schema_version: str
    created_at: datetime
    updated_at: datetime


class ClassificationOverrideRequest(BaseModel):
    """Request payload for PUT /v1/assets/{id}/classification."""

    classification: AssetClassName
    version_id: str | None = Field(default=None, max_length=36)
    note: str | None = Field(default=None, max_length=512)


class AssetClassificationOut(BaseModel):
    """Serialized AssetClassification response with user override status."""

    id: str
    org_id: str
    asset_id: str
    asset_version_id: str
    effective_class: str
    predicted_class: str
    probabilities: dict[str, float]
    confidence: float
    temperature: float
    is_ood: bool
    ood: dict[str, Any]
    user_override_class: str | None
    is_user_override: bool
    override_by_user_id: str | None
    override_note: str | None
    model_name: str
    model_version: str
    input_sha256: str
    schema_version: str
    created_at: datetime
    updated_at: datetime

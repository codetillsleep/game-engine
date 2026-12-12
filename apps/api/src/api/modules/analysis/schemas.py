"""Pydantic schemas for asset analysis endpoints (P2-05)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

RepairOpName = Literal[
    "merge_duplicates",
    "drop_degenerate",
    "split_non_manifold",
    "drop_loose_parts",
    "fill_small_holes",
    "fix_winding",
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

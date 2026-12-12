"""Pydantic schemas for asset analysis endpoints (P2-05)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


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

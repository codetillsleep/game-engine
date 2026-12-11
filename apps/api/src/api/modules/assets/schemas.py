"""Pydantic v2 schemas for multipart uploads, assets, versions, and signed downloads."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class InitUploadRequest(BaseModel):
    """Initiate a presigned multipart upload directly to object storage."""

    filename: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(gt=0)
    content_type: str = Field(default="application/octet-stream", min_length=1, max_length=120)
    asset_id: str | None = None
    name: str | None = Field(default=None, min_length=1, max_length=160)


class PresignedPartOut(BaseModel):
    """Presigned PUT URL for a single multipart upload chunk."""

    part_number: int
    url: str


class InitUploadResponse(BaseModel):
    """Multipart upload initialization response."""

    asset_id: str
    version_id: str
    version_number: int
    upload_id: str
    storage_key: str
    part_size_bytes: int
    total_parts: int
    parts: list[PresignedPartOut]


class ResumeUploadRequest(BaseModel):
    """Request uploaded part inventory and fresh presigned URLs for missing parts."""

    version_id: str


class UploadedPartOut(BaseModel):
    """Part already received by object storage."""

    part_number: int
    etag: str
    size: int


class ResumeUploadResponse(BaseModel):
    """Resumable multipart state after an interrupted upload."""

    asset_id: str
    version_id: str
    upload_id: str
    uploaded_parts: list[UploadedPartOut]
    missing_parts: list[PresignedPartOut]


class CompletedPartIn(BaseModel):
    """Client-reported part number and ETag from S3 PUT response."""

    part_number: int = Field(ge=1)
    etag: str = Field(min_length=1, max_length=128)


class CompleteUploadRequest(BaseModel):
    """Complete a multipart upload and enqueue ClamAV + format ingest checks."""

    version_id: str
    parts: list[CompletedPartIn] = Field(min_length=1)


class CompleteUploadResponse(BaseModel):
    """Upload completion response with queued ingest task ID."""

    asset_id: str
    version_id: str
    status: str
    task_id: str


class AssetVersionOut(BaseModel):
    """Asset version metadata."""

    id: str
    org_id: str
    asset_id: str
    version_number: int
    status: str
    declared_format: str
    detected_format: str | None = None
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str | None = None
    storage_key: str
    scan_status: str
    scan_signature: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class AssetOut(BaseModel):
    """Org-scoped asset summary."""

    id: str
    org_id: str
    project_id: str
    name: str
    current_version_id: str | None = None
    created_by: str
    created_at: datetime
    updated_at: datetime
    latest_version: AssetVersionOut | None = None


class SignedDownloadResponse(BaseModel):
    """Short-lived signed download URL (<= 15 min)."""

    url: str
    expires_in: int
    filename: str
    content_type: str
    size_bytes: int
    sha256: str | None = None

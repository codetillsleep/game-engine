"""Pydantic v2 schemas for jobs, audit logs, usage metering, and internal admin."""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from api.modules.jobs.models import AuditEvent, Job


class JobType(StrEnum):
    """Supported async job types."""

    INGEST = "ingest"
    CANONICALIZE = "canonicalize"
    ANALYZE = "analyze"
    REPAIR = "repair"
    FBX_CONVERT = "fbx_convert"
    AUTO_RIG = "auto_rig"
    RIG_REWEIGHT = "rig_reweight"
    RIG_DEFORMATION_TEST = "rig_deformation_test"
    RIG_EXPORT = "rig_export"


class JobCreateRequest(BaseModel):
    """Create and enqueue an org-scoped async job."""

    type: JobType
    input_refs: dict[str, Any] = Field(default_factory=dict)
    max_attempts: int = Field(default=3, ge=1, le=5)
    pipeline_version: str = Field(default="1.0.0", min_length=1, max_length=32)
    model_version: str | None = Field(default=None, max_length=64)


class JobOut(BaseModel):
    """Job state representation per PRD Section 5.5."""

    id: str
    org_id: str
    type: str
    state: str
    input_refs: dict[str, Any]
    output_refs: dict[str, Any]
    progress: int
    attempt: int
    max_attempts: int
    error_code: str | None = None
    error_message: str | None = None
    pipeline_version: str
    model_version: str | None = None
    trace_id: str | None = None
    celery_task_id: str | None = None
    created_by: str
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None
    created_at: datetime
    updated_at: datetime


class AuditEventOut(BaseModel):
    """Audit log entry representation."""

    id: str
    org_id: str | None = None
    actor_user_id: str | None = None
    action: str
    resource_type: str
    resource_id: str | None = None
    metadata: dict[str, Any]
    trace_id: str | None = None
    created_at: datetime


class UsageSummaryOut(BaseModel):
    """Aggregated org-scoped usage metrics."""

    org_id: str
    storage_bytes: int
    job_count: int
    job_duration_ms: int


class AdminUserOut(BaseModel):
    """Internal platform admin user lookup record."""

    id: str
    email: str
    display_name: str
    email_verified: bool
    is_active: bool
    is_platform_admin: bool
    created_at: datetime


def to_job_out(job: Job) -> JobOut:
    """Convert a Job ORM row into JobOut."""
    return JobOut(
        id=job.id,
        org_id=job.org_id,
        type=job.type,
        state=job.state,
        input_refs=json.loads(job.input_refs_json),
        output_refs=json.loads(job.output_refs_json),
        progress=job.progress,
        attempt=job.attempt,
        max_attempts=job.max_attempts,
        error_code=job.error_code,
        error_message=job.error_message,
        pipeline_version=job.pipeline_version,
        model_version=job.model_version,
        trace_id=job.trace_id,
        celery_task_id=job.celery_task_id,
        created_by=job.created_by,
        started_at=job.started_at,
        finished_at=job.finished_at,
        duration_ms=job.duration_ms,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def to_audit_out(event: AuditEvent) -> AuditEventOut:
    """Convert an AuditEvent ORM row into AuditEventOut."""
    return AuditEventOut(
        id=event.id,
        org_id=event.org_id,
        actor_user_id=event.actor_user_id,
        action=event.action,
        resource_type=event.resource_type,
        resource_id=event.resource_id,
        metadata=json.loads(event.metadata_json),
        trace_id=event.trace_id,
        created_at=event.created_at,
    )

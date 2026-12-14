"""Org-scoped async jobs, SSE progress streaming, audit logs, and usage endpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.db import get_db
from api.modules.assets.router import TaskDispatcher, get_task_dispatcher
from api.modules.auth.dependencies import CurrentPrincipal, require_role
from api.modules.auth.models import OrgRole
from api.modules.jobs.models import TERMINAL_JOB_STATES, AuditEvent, Job, UsageEvent
from api.modules.jobs.pubsub import JobEventBroker, get_job_event_broker
from api.modules.jobs.schemas import (
    AuditEventOut,
    JobCreateRequest,
    JobOut,
    JobType,
    UsageSummaryOut,
    to_audit_out,
    to_job_out,
)
from api.modules.jobs.service import cancel_job, create_job, job_event_payload

router = APIRouter(tags=["jobs"])

_require_viewer = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR, OrgRole.VIEWER)
_require_editor = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR)
_require_admin_role = require_role(OrgRole.OWNER, OrgRole.ADMIN)

JOB_TASK_ROUTES: dict[str, tuple[str, str]] = {
    JobType.INGEST.value: ("cpu_worker.tasks.ingest_uploaded_asset", "cpu"),
    JobType.CANONICALIZE.value: ("cpu_worker.tasks.canonicalize_asset", "cpu"),
    JobType.ANALYZE.value: ("cpu_worker.tasks.analyze_asset", "cpu"),
    JobType.REPAIR.value: ("cpu_worker.tasks.repair_asset", "cpu"),
    JobType.FBX_CONVERT.value: ("blender_worker.tasks.convert_fbx_to_glb", "blender"),
    JobType.AUTO_RIG.value: ("gpu_worker.tasks.rigging.auto_rig_asset", "gpu"),
    JobType.RIG_REWEIGHT.value: ("gpu_worker.tasks.rigging.reweight_rig", "gpu"),
    JobType.RIG_DEFORMATION_TEST.value: (
        "gpu_worker.tasks.rigging.run_rig_deformation_tests",
        "gpu",
    ),
    JobType.RIG_EXPORT.value: ("gpu_worker.tasks.rigging.export_rig_asset", "gpu"),
}


def _get_org_job(db: Session, *, job_id: str, org_id: str) -> Job:
    job = db.scalar(select(Job).where(Job.id == job_id, Job.org_id == org_id))
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return job


@router.post("/jobs", response_model=JobOut, status_code=status.HTTP_201_CREATED)
def submit_job(
    payload: JobCreateRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> JobOut:
    """Create a durable job row in Postgres and enqueue its Celery task."""
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type=payload.type.value,
        input_refs=payload.input_refs,
        idempotency_key=idempotency_key,
        max_attempts=payload.max_attempts,
        pipeline_version=payload.pipeline_version,
        model_version=payload.model_version,
        broker=broker,
    )
    if created:
        task_name, queue = JOB_TASK_ROUTES[payload.type.value]
        task_id = dispatcher.dispatch(
            task_name,
            kwargs={"job_id": job.id, "org_id": job.org_id, **payload.input_refs},
            queue=queue,
        )
        job.celery_task_id = task_id
        db.commit()
        db.refresh(job)
    return to_job_out(job)


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(
    state: str | None = Query(default=None),
    limit: int = Query(default=24, ge=1, le=100),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> list[JobOut]:
    """List org-scoped jobs."""
    stmt = select(Job).where(Job.org_id == principal.org_id)
    if state:
        stmt = stmt.where(Job.state == state)
    rows = list(db.scalars(stmt.order_by(Job.created_at.desc()).limit(limit)).all())
    return [to_job_out(row) for row in rows]


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(
    job_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> JobOut:
    """Fetch a single org-scoped job."""
    job = _get_org_job(db, job_id=job_id, org_id=principal.org_id)
    return to_job_out(job)


@router.get("/jobs/{job_id}/events")
def stream_job_events(
    job_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
) -> StreamingResponse:
    """Stream live job progress and state updates via Server-Sent Events (SSE)."""
    job = _get_org_job(db, job_id=job_id, org_id=principal.org_id)
    initial_payload = job_event_payload(job)
    initial_terminal = job.state in TERMINAL_JOB_STATES

    def _event_stream() -> Iterator[str]:
        yield f"event: status\ndata: {json.dumps(initial_payload)}\n\n"
        if initial_terminal:
            return
        for event in broker.subscribe(job_id):
            yield f"event: status\ndata: {json.dumps(event)}\n\n"
            if event.get("state") in TERMINAL_JOB_STATES:
                break

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/jobs/{job_id}:cancel", response_model=JobOut)
def cancel_org_job(
    job_id: str,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
) -> JobOut:
    """Cancel an org-scoped queued or running job."""
    job = _get_org_job(db, job_id=job_id, org_id=principal.org_id)
    updated = cancel_job(
        db,
        job,
        actor_user_id=principal.user_id,
        is_admin=False,
        broker=broker,
    )
    return to_job_out(updated)


@router.get("/audit-logs", response_model=list[AuditEventOut])
def list_audit_logs(
    action: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: CurrentPrincipal = Depends(_require_admin_role),
    db: Session = Depends(get_db),
) -> list[AuditEventOut]:
    """List org-scoped audit log entries (Owner/Admin only)."""
    stmt = select(AuditEvent).where(AuditEvent.org_id == principal.org_id)
    if action:
        stmt = stmt.where(AuditEvent.action == action)
    rows = list(db.scalars(stmt.order_by(AuditEvent.created_at.desc()).limit(limit)).all())
    return [to_audit_out(row) for row in rows]


@router.get("/usage/summary", response_model=UsageSummaryOut)
def get_usage_summary(
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> UsageSummaryOut:
    """Return org-scoped usage totals for storage bytes, job count, and job duration."""

    def _sum_metric(metric_name: str) -> int:
        val = db.scalar(
            select(func.coalesce(func.sum(UsageEvent.quantity), 0)).where(
                UsageEvent.org_id == principal.org_id,
                UsageEvent.metric == metric_name,
            )
        )
        return int(val or 0)

    return UsageSummaryOut(
        org_id=principal.org_id,
        storage_bytes=_sum_metric("storage_bytes"),
        job_count=_sum_metric("job_count"),
        job_duration_ms=_sum_metric("job_duration_ms"),
    )

"""Fault-tolerant Postgres-backed Job state machine (P1-23, P1-26)."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import as_utc, new_id, utcnow
from api.modules.jobs.audit import record_audit_event, record_usage_event
from api.modules.jobs.models import TERMINAL_JOB_STATES, Job, JobState
from api.modules.jobs.pubsub import JobEventBroker
from api.observability import get_current_trace_id

logger = logging.getLogger(__name__)


def job_event_payload(job: Job) -> dict[str, Any]:
    """Serialize a Job row into a compact SSE event payload."""
    return {
        "job_id": job.id,
        "type": job.type,
        "state": job.state,
        "progress": job.progress,
        "attempt": job.attempt,
        "max_attempts": job.max_attempts,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "output_refs": json.loads(job.output_refs_json),
        "trace_id": job.trace_id,
    }


def _safe_publish(broker: JobEventBroker | None, job: Job) -> None:
    """Best-effort pub/sub publish; a broker drop never fails durable DB state."""
    if broker is None:
        return
    try:
        broker.publish(job.id, job_event_payload(job))
    except Exception:
        logger.warning("Failed to publish job event for %s (broker dropped)", job.id, exc_info=True)


def create_job(
    db: Session,
    *,
    org_id: str,
    created_by: str,
    job_type: str,
    input_refs: dict[str, Any],
    idempotency_key: str | None = None,
    max_attempts: int = 3,
    pipeline_version: str = "1.0.0",
    model_version: str | None = None,
    broker: JobEventBroker | None = None,
) -> tuple[Job, bool]:
    """Create a durable Job row in Postgres (idempotent on org_id + type + idempotency_key)."""
    serialized_inputs = json.dumps(input_refs, sort_keys=True)
    clean_key = idempotency_key.strip() if idempotency_key is not None else None

    if clean_key is not None:
        if not clean_key or len(clean_key) > 128:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Idempotency-Key must be between 1 and 128 characters.",
            )
        existing = db.scalar(
            select(Job).where(
                Job.org_id == org_id,
                Job.type == job_type,
                Job.idempotency_key == clean_key,
            )
        )
        if existing is not None:
            if existing.input_refs_json != serialized_inputs:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency-Key already used with different job inputs.",
                )
            return existing, False

    now = utcnow()
    job = Job(
        id=new_id(),
        org_id=org_id,
        type=job_type,
        state=JobState.QUEUED.value,
        idempotency_key=clean_key,
        input_refs_json=serialized_inputs,
        output_refs_json="{}",
        progress=0,
        attempt=0,
        max_attempts=max_attempts,
        pipeline_version=pipeline_version,
        model_version=model_version,
        trace_id=get_current_trace_id(),
        created_by=created_by,
        created_at=now,
        updated_at=now,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    _safe_publish(broker, job)
    return job, True


def start_job_attempt(
    db: Session,
    job_id: str,
    *,
    broker: JobEventBroker | None = None,
) -> Job | None:
    """Transition a queued job to running and increment attempt (idempotent on terminal states)."""
    job = db.get(Job, job_id)
    if job is None:
        return None
    if job.state in {JobState.SUCCEEDED.value, JobState.CANCELLED.value}:
        return job

    now = utcnow()
    job.state = JobState.RUNNING.value
    job.attempt += 1
    if job.started_at is None:
        job.started_at = now
    job.error_code = None
    job.error_message = None
    job.updated_at = now
    db.commit()
    db.refresh(job)
    _safe_publish(broker, job)
    return job


def update_job_progress(
    db: Session,
    job_id: str,
    *,
    progress: int,
    broker: JobEventBroker | None = None,
) -> Job | None:
    """Persist job progress (0..100) to Postgres and publish best-effort SSE event."""
    job = db.get(Job, job_id)
    if job is None or job.state in TERMINAL_JOB_STATES:
        return job
    job.progress = max(0, min(100, progress))
    job.updated_at = utcnow()
    db.commit()
    db.refresh(job)
    _safe_publish(broker, job)
    return job


def complete_job(
    db: Session,
    job_id: str,
    *,
    output_refs: dict[str, Any],
    broker: JobEventBroker | None = None,
) -> Job | None:
    """Mark a job succeeded idempotently and record usage metering once."""
    job = db.get(Job, job_id)
    if job is None:
        return None
    if job.state == JobState.SUCCEEDED.value:
        return job
    if job.state == JobState.CANCELLED.value:
        return job

    now = utcnow()
    duration_ms = (
        max(0, int((now - as_utc(job.started_at)).total_seconds() * 1000))
        if job.started_at is not None
        else 0
    )
    job.state = JobState.SUCCEEDED.value
    job.progress = 100
    job.output_refs_json = json.dumps(output_refs, sort_keys=True)
    job.finished_at = now
    job.duration_ms = duration_ms
    job.updated_at = now

    record_usage_event(
        db,
        org_id=job.org_id,
        metric="job_count",
        quantity=1,
        resource_id=job.id,
        metadata={"type": job.type, "state": JobState.SUCCEEDED.value},
    )
    record_usage_event(
        db,
        org_id=job.org_id,
        metric="job_duration_ms",
        quantity=duration_ms,
        resource_id=job.id,
        metadata={"type": job.type},
    )
    db.commit()
    db.refresh(job)
    _safe_publish(broker, job)
    return job


def fail_job_attempt(
    db: Session,
    job_id: str,
    *,
    error_code: str,
    error_message: str,
    broker: JobEventBroker | None = None,
) -> Job | None:
    """Record a failed attempt; re-queue if retries remain, else mark terminal failed."""
    job = db.get(Job, job_id)
    if job is None or job.state in TERMINAL_JOB_STATES:
        return job

    now = utcnow()
    job.error_code = error_code
    job.error_message = error_message
    job.updated_at = now

    if job.attempt < job.max_attempts:
        job.state = JobState.QUEUED.value
    else:
        duration_ms = (
            max(0, int((now - as_utc(job.started_at)).total_seconds() * 1000))
            if job.started_at is not None
            else 0
        )
        job.state = JobState.FAILED.value
        job.finished_at = now
        job.duration_ms = duration_ms
        record_usage_event(
            db,
            org_id=job.org_id,
            metric="job_count",
            quantity=1,
            resource_id=job.id,
            metadata={"type": job.type, "state": JobState.FAILED.value},
        )
        record_usage_event(
            db,
            org_id=job.org_id,
            metric="job_duration_ms",
            quantity=duration_ms,
            resource_id=job.id,
            metadata={"type": job.type},
        )

    db.commit()
    db.refresh(job)
    _safe_publish(broker, job)
    return job


def recover_orphaned_running_job(
    db: Session,
    job_id: str,
    *,
    broker: JobEventBroker | None = None,
) -> Job | None:
    """Recover a job left in RUNNING after a worker crash mid-job."""
    job = db.get(Job, job_id)
    if job is None or job.state != JobState.RUNNING.value:
        return job
    return fail_job_attempt(
        db,
        job_id,
        error_code="WORKER_INTERRUPTED",
        error_message="Worker died mid-job; recovering for retry.",
        broker=broker,
    )


def cancel_job(
    db: Session,
    job: Job,
    *,
    actor_user_id: str,
    is_admin: bool = False,
    broker: JobEventBroker | None = None,
) -> Job:
    """Cancel a queued or running job and write an audit log entry."""
    if job.state in {JobState.SUCCEEDED.value, JobState.FAILED.value}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot cancel job in terminal state '{job.state}'.",
        )
    if job.state != JobState.CANCELLED.value:
        now = utcnow()
        job.state = JobState.CANCELLED.value
        job.finished_at = now
        job.updated_at = now
        record_audit_event(
            db,
            org_id=job.org_id,
            actor_user_id=actor_user_id,
            action="admin.job_cancel" if is_admin else "job.cancel",
            resource_type="job",
            resource_id=job.id,
            metadata={"type": job.type},
        )
        db.commit()
        db.refresh(job)
        _safe_publish(broker, job)
    return job


def requeue_job(
    db: Session,
    job: Job,
    *,
    actor_user_id: str,
    broker: JobEventBroker | None = None,
) -> Job:
    """Admin requeue for failed, cancelled, or stalled jobs."""
    if job.state == JobState.SUCCEEDED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot requeue an already succeeded job.",
        )
    now = utcnow()
    job.state = JobState.QUEUED.value
    job.progress = 0
    job.error_code = None
    job.error_message = None
    job.finished_at = None
    if job.attempt >= job.max_attempts:
        job.max_attempts = job.attempt + 1
    job.updated_at = now
    record_audit_event(
        db,
        org_id=job.org_id,
        actor_user_id=actor_user_id,
        action="admin.job_requeue",
        resource_type="job",
        resource_id=job.id,
        metadata={"type": job.type},
    )
    db.commit()
    db.refresh(job)
    _safe_publish(broker, job)
    return job

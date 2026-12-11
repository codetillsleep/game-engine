"""Internal platform admin endpoints (P1-25): lookup users/jobs, requeue, cancel."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db
from api.modules.assets.router import TaskDispatcher, get_task_dispatcher
from api.modules.auth.dependencies import get_current_user
from api.modules.auth.models import User
from api.modules.jobs.models import Job
from api.modules.jobs.pubsub import JobEventBroker, get_job_event_broker
from api.modules.jobs.router import JOB_TASK_ROUTES
from api.modules.jobs.schemas import AdminUserOut, JobOut, to_job_out
from api.modules.jobs.service import cancel_job, requeue_job

router = APIRouter(prefix="/admin", tags=["admin"])


def _require_platform_admin(user: User = Depends(get_current_user)) -> User:
    if not user.is_platform_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform administrator privileges required.",
        )
    return user


@router.get("/users", response_model=list[AdminUserOut])
def admin_lookup_users(
    email: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    _admin: User = Depends(_require_platform_admin),
    db: Session = Depends(get_db),
) -> list[AdminUserOut]:
    """Internal admin: look up users by email substring or user_id."""
    stmt = select(User)
    if user_id:
        stmt = stmt.where(User.id == user_id)
    if email:
        stmt = stmt.where(User.email.ilike(f"%{email.strip()}%"))
    users = list(db.scalars(stmt.order_by(User.created_at.desc()).limit(limit)).all())
    return [
        AdminUserOut(
            id=u.id,
            email=u.email,
            display_name=u.display_name,
            email_verified=u.email_verified_at is not None,
            is_active=u.is_active,
            is_platform_admin=u.is_platform_admin,
            created_at=u.created_at,
        )
        for u in users
    ]


@router.get("/jobs", response_model=list[JobOut])
def admin_lookup_jobs(
    org_id: str | None = Query(default=None),
    state: str | None = Query(default=None),
    job_type: str | None = Query(default=None),
    job_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    _admin: User = Depends(_require_platform_admin),
    db: Session = Depends(get_db),
) -> list[JobOut]:
    """Internal admin: look up jobs across organizations."""
    stmt = select(Job)
    if job_id:
        stmt = stmt.where(Job.id == job_id)
    if org_id:
        stmt = stmt.where(Job.org_id == org_id)
    if state:
        stmt = stmt.where(Job.state == state)
    if job_type:
        stmt = stmt.where(Job.type == job_type)
    rows = list(db.scalars(stmt.order_by(Job.created_at.desc()).limit(limit)).all())
    return [to_job_out(row) for row in rows]


@router.post("/jobs/{job_id}:requeue", response_model=JobOut)
def admin_requeue_job(
    job_id: str,
    admin: User = Depends(_require_platform_admin),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> JobOut:
    """Internal admin: requeue a failed, cancelled, or stalled job."""
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")

    updated = requeue_job(db, job, actor_user_id=admin.id, broker=broker)
    route = JOB_TASK_ROUTES.get(updated.type)
    if route is not None:
        task_name, queue = route
        inputs = json.loads(updated.input_refs_json)
        task_id = dispatcher.dispatch(
            task_name,
            kwargs={"job_id": updated.id, "org_id": updated.org_id, **inputs},
            queue=queue,
        )
        updated.celery_task_id = task_id
        db.commit()
        db.refresh(updated)
    return to_job_out(updated)


@router.post("/jobs/{job_id}:cancel", response_model=JobOut)
def admin_cancel_job(
    job_id: str,
    admin: User = Depends(_require_platform_admin),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
) -> JobOut:
    """Internal admin: cancel a queued or running job."""
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    updated = cancel_job(db, job, actor_user_id=admin.id, is_admin=True, broker=broker)
    return to_job_out(updated)

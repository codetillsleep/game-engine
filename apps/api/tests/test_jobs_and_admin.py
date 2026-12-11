"""Tests for P1-23 (Jobs + SSE), P1-24 (Audit + Metering), P1-25 (Internal Admin), and tenancy."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db
from api.main import create_app
from api.modules.assets.router import get_task_dispatcher
from api.modules.auth.models import OrgRole, User
from api.modules.jobs.models import JobState
from api.modules.jobs.pubsub import InMemoryJobEventBroker, get_job_event_broker
from api.modules.jobs.service import (
    complete_job,
    fail_job_attempt,
    start_job_attempt,
    update_job_progress,
)


@dataclass
class FakeDispatcher:
    dispatched: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)

    def dispatch(self, task_name: str, *, kwargs: dict[str, Any], queue: str) -> str:
        self.dispatched.append((task_name, kwargs, queue))
        return f"celery-{len(self.dispatched)}"


@pytest.fixture()
def broker() -> InMemoryJobEventBroker:
    return InMemoryJobEventBroker()


@pytest.fixture()
def dispatcher() -> FakeDispatcher:
    return FakeDispatcher()


@pytest.fixture()
def jobs_client(
    db_session: Session,
    broker: InMemoryJobEventBroker,
    dispatcher: FakeDispatcher,
) -> Iterator[TestClient]:
    app = create_app()

    def _override_db() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_job_event_broker] = lambda: broker
    app.dependency_overrides[get_task_dispatcher] = lambda: dispatcher

    with TestClient(app) as client:
        yield client


def _register(client: TestClient, email: str, name: str) -> tuple[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "display_name": name},
    )
    assert resp.status_code == 201
    data = resp.json()
    return str(data["access_token"]), str(data["default_org_id"])


def _headers(token: str, org_id: str | None = None) -> dict[str, str]:
    h = {"Authorization": f"Bearer {token}"}
    if org_id is not None:
        h["X-Org-Id"] = org_id
    return h


def test_job_lifecycle_retries_cancel_and_sse_events(
    jobs_client: TestClient,
    db_session: Session,
    broker: InMemoryJobEventBroker,
    dispatcher: FakeDispatcher,
) -> None:
    token, org_id = _register(jobs_client, "jobs@example.com", "Jobs User")
    idem_headers = {**_headers(token, org_id), "Idempotency-Key": "job-idem-1"}

    create_resp = jobs_client.post(
        "/v1/jobs",
        json={
            "type": "canonicalize",
            "input_refs": {"asset_id": "a1", "version_id": "v1"},
            "max_attempts": 2,
        },
        headers=idem_headers,
    )
    assert create_resp.status_code == 201
    job_id = create_resp.json()["id"]
    assert create_resp.json()["state"] == JobState.QUEUED.value
    assert len(dispatcher.dispatched) == 1

    # Idempotent replay does not duplicate job or dispatch twice
    replay = jobs_client.post(
        "/v1/jobs",
        json={
            "type": "canonicalize",
            "input_refs": {"asset_id": "a1", "version_id": "v1"},
            "max_attempts": 2,
        },
        headers=idem_headers,
    )
    assert replay.status_code == 201
    assert replay.json()["id"] == job_id
    assert len(dispatcher.dispatched) == 1

    # Attempt 1 fails -> automatically re-queued; attempt 2 succeeds with progress
    start_job_attempt(db_session, job_id, broker=broker)
    fail_job_attempt(
        db_session,
        job_id,
        error_code="TRANSIENT",
        error_message="Temporary glitch",
        broker=broker,
    )
    mid_job = jobs_client.get(f"/v1/jobs/{job_id}", headers=_headers(token, org_id)).json()
    assert mid_job["state"] == JobState.QUEUED.value
    assert mid_job["attempt"] == 1

    start_job_attempt(db_session, job_id, broker=broker)
    update_job_progress(db_session, job_id, progress=60, broker=broker)
    complete_job(
        db_session,
        job_id,
        output_refs={"preview_glb": "org/p/a1/v1/preview.glb"},
        broker=broker,
    )

    # SSE stream returns initial snapshot (and would stream events if non-terminal)
    sse_resp = jobs_client.get(f"/v1/jobs/{job_id}/events", headers=_headers(token, org_id))
    assert sse_resp.status_code == 200
    assert sse_resp.headers["content-type"].startswith("text/event-stream")
    data_lines = [line for line in sse_resp.text.splitlines() if line.startswith("data: ")]
    assert len(data_lines) >= 1
    first_event = json.loads(data_lines[0].removeprefix("data: "))
    assert first_event["job_id"] == job_id
    assert first_event["state"] == JobState.SUCCEEDED.value
    assert first_event["progress"] == 100

    # Cancel on succeeded job returns 409
    assert (
        jobs_client.post(f"/v1/jobs/{job_id}:cancel", headers=_headers(token, org_id)).status_code
        == 409
    )

    # Create a queued job and verify SSE streams live buffered broker progress -> terminal
    job2 = jobs_client.post(
        "/v1/jobs",
        json={"type": "analyze", "input_refs": {"asset_id": "a1"}},
        headers=_headers(token, org_id),
    ).json()
    job2_id = job2["id"]
    broker.publish(job2_id, {"job_id": job2_id, "state": "running", "progress": 50})
    broker.publish(job2_id, {"job_id": job2_id, "state": "succeeded", "progress": 100})

    sse2 = jobs_client.get(f"/v1/jobs/{job2_id}/events", headers=_headers(token, org_id))
    assert sse2.status_code == 200
    events = [
        json.loads(line.removeprefix("data: "))
        for line in sse2.text.splitlines()
        if line.startswith("data: ")
    ]
    assert [e["progress"] for e in events] == [0, 0, 50, 100]

    # Cancel queued job3 succeeds
    job3 = jobs_client.post(
        "/v1/jobs",
        json={"type": "repair", "input_refs": {"asset_id": "a1"}},
        headers=_headers(token, org_id),
    ).json()
    cancel_resp = jobs_client.post(
        f"/v1/jobs/{job3['id']}:cancel",
        headers=_headers(token, org_id),
    )
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["state"] == JobState.CANCELLED.value


def test_audit_log_usage_summary_internal_admin_and_tenancy(
    jobs_client: TestClient,
    db_session: Session,
    broker: InMemoryJobEventBroker,
    dispatcher: FakeDispatcher,
) -> None:
    owner_token, owner_org = _register(jobs_client, "owner@example.com", "Owner")
    viewer_token, _ = _register(jobs_client, "viewer@example.com", "Viewer")
    other_token, other_org = _register(jobs_client, "other@example.com", "Other")

    # Add viewer to owner's org
    org_id = jobs_client.post(
        "/v1/orgs",
        json={"name": "Audit Org"},
        headers=_headers(owner_token),
    ).json()["id"]
    jobs_client.post(
        f"/v1/orgs/{org_id}/members",
        json={"email": "viewer@example.com", "role": OrgRole.VIEWER.value},
        headers=_headers(owner_token),
    )

    # Project delete & restore emit audit events
    proj_id = jobs_client.post(
        "/v1/projects",
        json={"name": "Audited Project"},
        headers=_headers(owner_token, org_id),
    ).json()["id"]
    assert (
        jobs_client.delete(
            f"/v1/projects/{proj_id}", headers=_headers(owner_token, org_id)
        ).status_code
        == 204
    )
    assert (
        jobs_client.post(
            f"/v1/projects/{proj_id}:restore",
            headers=_headers(owner_token, org_id),
        ).status_code
        == 200
    )

    # Audit logs: Owner can read, Viewer gets 403
    audit_resp = jobs_client.get("/v1/audit-logs", headers=_headers(owner_token, org_id))
    assert audit_resp.status_code == 200
    actions = {entry["action"] for entry in audit_resp.json()}
    assert {"project.delete", "project.restore"} <= actions
    assert (
        jobs_client.get("/v1/audit-logs", headers=_headers(viewer_token, org_id)).status_code == 403
    )

    # Also verify auth.register was recorded in owner's personal org
    personal_audit = jobs_client.get("/v1/audit-logs", headers=_headers(owner_token, owner_org))
    assert any(item["action"] == "auth.register" for item in personal_audit.json())

    # Complete a job and verify usage summary
    job = jobs_client.post(
        "/v1/jobs",
        json={"type": "canonicalize", "input_refs": {"asset_id": "a1"}},
        headers=_headers(owner_token, org_id),
    ).json()
    start_job_attempt(db_session, job["id"], broker=broker)
    complete_job(db_session, job["id"], output_refs={"ok": True}, broker=broker)

    usage = jobs_client.get("/v1/usage/summary", headers=_headers(owner_token, org_id)).json()
    assert usage["job_count"] == 1
    assert usage["job_duration_ms"] >= 0

    # Cross-tenant isolation on jobs, SSE, audit, usage
    assert (
        jobs_client.get(
            f"/v1/jobs/{job['id']}", headers=_headers(other_token, other_org)
        ).status_code
        == 404
    )
    assert (
        jobs_client.get(
            f"/v1/jobs/{job['id']}/events",
            headers=_headers(other_token, other_org),
        ).status_code
        == 404
    )
    assert (
        jobs_client.post(
            f"/v1/jobs/{job['id']}:cancel",
            headers=_headers(other_token, other_org),
        ).status_code
        == 404
    )
    assert (
        jobs_client.get("/v1/audit-logs", headers=_headers(other_token, org_id)).status_code == 403
    )
    assert (
        jobs_client.get("/v1/usage/summary", headers=_headers(other_token, org_id)).status_code
        == 403
    )

    # Internal admin endpoints strictly gated by is_platform_admin
    assert jobs_client.get("/v1/admin/users", headers=_headers(owner_token)).status_code == 403
    assert jobs_client.get("/v1/admin/jobs", headers=_headers(owner_token)).status_code == 403

    # Promote owner@example.com to platform admin
    admin_user = db_session.scalar(select(User).where(User.email == "owner@example.com"))
    assert admin_user is not None
    admin_user.is_platform_admin = True
    db_session.commit()

    users_resp = jobs_client.get(
        "/v1/admin/users",
        params={"email": "viewer@example.com"},
        headers=_headers(owner_token),
    )
    assert users_resp.status_code == 200
    assert len(users_resp.json()) == 1

    # Admin creates/cancels/requeues another org's job
    other_job = jobs_client.post(
        "/v1/jobs",
        json={"type": "fbx_convert", "input_refs": {"key": "k.fbx"}},
        headers=_headers(other_token, other_org),
    ).json()
    admin_jobs = jobs_client.get(
        "/v1/admin/jobs",
        params={"org_id": other_org},
        headers=_headers(owner_token),
    )
    assert admin_jobs.status_code == 200
    assert len(admin_jobs.json()) == 1

    admin_cancel = jobs_client.post(
        f"/v1/admin/jobs/{other_job['id']}:cancel",
        headers=_headers(owner_token),
    )
    assert admin_cancel.status_code == 200
    assert admin_cancel.json()["state"] == JobState.CANCELLED.value

    prev_dispatches = len(dispatcher.dispatched)
    admin_requeue = jobs_client.post(
        f"/v1/admin/jobs/{other_job['id']}:requeue",
        headers=_headers(owner_token),
    )
    assert admin_requeue.status_code == 200
    assert admin_requeue.json()["state"] == JobState.QUEUED.value
    assert len(dispatcher.dispatched) == prev_dispatches + 1

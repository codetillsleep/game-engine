"""Fault-injection tests (P1-26): kill worker / drop broker mid-job -> zero lost/duped results."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.modules.auth.models import Organization, User
from api.modules.jobs.models import Job, JobState, UsageEvent
from api.modules.jobs.pubsub import InMemoryJobEventBroker
from api.modules.jobs.service import (
    complete_job,
    create_job,
    recover_orphaned_running_job,
    start_job_attempt,
    update_job_progress,
)


class DroppingBroker:
    """Simulated failing Redis pub/sub broker that drops every connection mid-job."""

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        _ = (job_id, event)
        raise ConnectionError("Simulated Redis broker drop mid-job")

    def subscribe(self, job_id: str) -> Iterator[dict[str, Any]]:
        _ = job_id
        return iter(())


def _seed_org_and_user(db: Session) -> tuple[str, str]:
    user = User(email="fault@example.com", display_name="Fault Tester", is_active=True)
    db.add(user)
    db.flush()
    org = Organization(name="Fault Org", slug="fault-org", is_personal=True)
    db.add(org)
    db.commit()
    return org.id, user.id


def test_kill_worker_mid_job_recovers_with_no_lost_or_duplicated_results(
    db_session: Session,
) -> None:
    org_id, user_id = _seed_org_and_user(db_session)
    broker = InMemoryJobEventBroker()

    job, created = create_job(
        db_session,
        org_id=org_id,
        created_by=user_id,
        job_type="canonicalize",
        input_refs={"asset_id": "asset-1", "version_id": "ver-1"},
        idempotency_key="fault-idem-1",
        max_attempts=3,
        broker=broker,
    )
    assert created is True

    # Worker 1 starts attempt 1, advances to 45%, then crashes mid-job (never calls complete_job).
    running = start_job_attempt(db_session, job.id, broker=broker)
    assert running is not None
    assert running.state == JobState.RUNNING.value
    assert running.attempt == 1
    update_job_progress(db_session, job.id, progress=45, broker=broker)

    # Supervisor / visibility timeout detects orphaned RUNNING job and recovers it to QUEUED.
    recovered = recover_orphaned_running_job(db_session, job.id, broker=broker)
    assert recovered is not None
    assert recovered.state == JobState.QUEUED.value
    assert recovered.error_code == "WORKER_INTERRUPTED"

    # Worker 2 picks up attempt 2 and finishes cleanly.
    restarted = start_job_attempt(db_session, job.id, broker=broker)
    assert restarted is not None
    assert restarted.attempt == 2
    completed = complete_job(
        db_session,
        job.id,
        output_refs={"canonical_npz": "org/proj/asset-1/v1/canonical.npz"},
        broker=broker,
    )
    assert completed is not None
    assert completed.state == JobState.SUCCEEDED.value

    # Simulate duplicate broker redelivery after completion: must be strict no-op.
    start_job_attempt(db_session, job.id, broker=broker)
    complete_job(
        db_session,
        job.id,
        output_refs={"canonical_npz": "should-not-overwrite"},
        broker=broker,
    )

    persisted = db_session.get(Job, job.id)
    assert persisted is not None
    assert persisted.state == JobState.SUCCEEDED.value
    assert persisted.attempt == 2
    assert json.loads(persisted.output_refs_json) == {
        "canonical_npz": "org/proj/asset-1/v1/canonical.npz"
    }

    job_count_rows = db_session.scalar(
        select(func.count(UsageEvent.id)).where(
            UsageEvent.org_id == org_id,
            UsageEvent.metric == "job_count",
            UsageEvent.resource_id == job.id,
        )
    )
    assert job_count_rows == 1


def test_drop_broker_mid_job_preserves_durable_postgres_state(db_session: Session) -> None:
    org_id, user_id = _seed_org_and_user(db_session)
    dropping_broker = DroppingBroker()

    job, _ = create_job(
        db_session,
        org_id=org_id,
        created_by=user_id,
        job_type="ingest",
        input_refs={"asset_id": "asset-2"},
        broker=dropping_broker,
    )
    start_job_attempt(db_session, job.id, broker=dropping_broker)
    update_job_progress(db_session, job.id, progress=75, broker=dropping_broker)
    complete_job(
        db_session,
        job.id,
        output_refs={"sha256": "abc123"},
        broker=dropping_broker,
    )

    persisted = db_session.get(Job, job.id)
    assert persisted is not None
    assert persisted.state == JobState.SUCCEEDED.value
    assert persisted.progress == 100
    assert json.loads(persisted.output_refs_json) == {"sha256": "abc123"}

    job_count_sum = db_session.scalar(
        select(func.coalesce(func.sum(UsageEvent.quantity), 0)).where(
            UsageEvent.org_id == org_id,
            UsageEvent.metric == "job_count",
        )
    )
    assert job_count_sum == 1

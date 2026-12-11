"""Audit log and usage metering helpers (P1-24)."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session

from api.modules.jobs.models import AuditEvent, UsageEvent
from api.observability import get_current_trace_id


def record_audit_event(
    db: Session,
    *,
    org_id: str | None,
    actor_user_id: str | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> AuditEvent:
    """Append an audit log row in the caller's DB transaction."""
    event = AuditEvent(
        org_id=org_id,
        actor_user_id=actor_user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        metadata_json=json.dumps(metadata or {}, sort_keys=True),
        trace_id=trace_id if trace_id is not None else get_current_trace_id(),
    )
    db.add(event)
    return event


def record_usage_event(
    db: Session,
    *,
    org_id: str,
    metric: str,
    quantity: int,
    resource_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> UsageEvent:
    """Append an org-scoped usage metering event in the caller's DB transaction."""
    event = UsageEvent(
        org_id=org_id,
        metric=metric,
        quantity=quantity,
        resource_id=resource_id,
        metadata_json=json.dumps(metadata or {}, sort_keys=True),
    )
    db.add(event)
    return event

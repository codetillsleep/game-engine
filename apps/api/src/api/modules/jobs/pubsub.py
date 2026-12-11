"""Job progress event pub/sub broker (Redis + in-memory test implementation)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from typing import Any, Protocol, cast

import redis
from fastapi import Depends

from api.config import Settings, get_settings
from api.modules.jobs.models import TERMINAL_JOB_STATES


class JobEventBroker(Protocol):
    """Pub/sub interface for streaming job progress events over SSE."""

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        """Publish a job progress/status event."""

    def subscribe(self, job_id: str) -> Iterator[dict[str, Any]]:
        """Yield job events until a terminal state or end-of-stream."""


class RedisJobEventBroker:
    """Redis pub/sub implementation for SSE job progress events."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        client = redis.Redis.from_url(self._redis_url, decode_responses=True)
        try:
            client.publish(f"job_events:{job_id}", json.dumps(event))
        finally:
            client.close()

    def subscribe(self, job_id: str) -> Iterator[dict[str, Any]]:
        client = redis.Redis.from_url(self._redis_url, decode_responses=True)
        pubsub: Any = client.pubsub(ignore_subscribe_messages=True)
        channel = f"job_events:{job_id}"
        pubsub.subscribe(channel)
        try:
            for msg in pubsub.listen():
                if not isinstance(msg, dict) or msg.get("type") != "message":
                    continue
                raw = msg.get("data")
                if not isinstance(raw, str):
                    continue
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    yield cast(dict[str, Any], parsed)
                    if parsed.get("state") in TERMINAL_JOB_STATES:
                        break
        finally:
            pubsub.unsubscribe(channel)
            pubsub.close()
            client.close()


class InMemoryJobEventBroker:
    """Deterministic in-memory event broker for unit and SSE tests."""

    def __init__(self) -> None:
        self._events: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def publish(self, job_id: str, event: dict[str, Any]) -> None:
        self._events[job_id].append(dict(event))

    def subscribe(self, job_id: str) -> Iterator[dict[str, Any]]:
        queued = list(self._events.get(job_id, []))
        for item in queued:
            yield item
            if item.get("state") in TERMINAL_JOB_STATES:
                break


def get_job_event_broker(
    settings: Settings = Depends(get_settings),
) -> JobEventBroker:
    """FastAPI dependency returning the Redis job event broker."""
    return RedisJobEventBroker(settings.redis_url)

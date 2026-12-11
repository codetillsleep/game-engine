"""JSON-only Celery producer client with W3C trace context propagation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from celery import Celery

from api.config import get_settings
from api.observability import inject_trace_headers


@lru_cache(maxsize=1)
def get_celery_client() -> Celery:
    """Return a cached JSON-only Celery producer client."""
    settings = get_settings()
    client = Celery("api_producer", broker=settings.redis_url, backend=settings.redis_url)
    client.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
    )
    return client


def enqueue_task(
    task_name: str,
    *,
    kwargs: dict[str, Any],
    queue: str,
) -> str:
    """Enqueue a Celery task with injected trace context headers and return its ID."""
    headers = inject_trace_headers()
    result = get_celery_client().send_task(
        task_name,
        kwargs=kwargs,
        queue=queue,
        headers=headers,
    )
    return str(result.id)

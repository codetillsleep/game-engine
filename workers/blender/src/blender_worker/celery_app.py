"""Celery application configuration for sandboxed headless Blender workers."""

from __future__ import annotations

import os

from celery import Celery
from celery.signals import worker_process_init

from blender_worker.observability import configure_worker_observability

broker_url = os.getenv("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery("blender_worker", broker=broker_url, backend=broker_url)
celery_app.conf.update(
    task_default_queue="blender",
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_hijack_root_logger=False,
)


@worker_process_init.connect
def _init_observability(**_kwargs: object) -> None:
    configure_worker_observability("ai3d-worker-blender")

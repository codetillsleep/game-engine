"""Celery application configuration for sandboxed CPU workers."""

from __future__ import annotations

import os

from celery import Celery
from celery.signals import worker_process_init

from cpu_worker.observability import configure_worker_observability

broker_url = os.getenv("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery(
    "cpu_worker",
    broker=broker_url,
    backend=broker_url,
    include=[
        "cpu_worker.tasks.ingest",
        "cpu_worker.tasks.canonicalize",
        "cpu_worker.tasks.analyze",
        "cpu_worker.tasks.repair",
        "cpu_worker.tasks.features",
    ],
)
celery_app.conf.update(
    task_default_queue="cpu",
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_hijack_root_logger=False,
)


@worker_process_init.connect
def _init_observability(**_kwargs: object) -> None:
    configure_worker_observability("ai3d-worker-cpu")

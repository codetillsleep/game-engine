"""OpenTelemetry and Sentry tests for the Celery CPU worker."""

from __future__ import annotations

from opentelemetry import propagate, trace
from opentelemetry.sdk.trace import TracerProvider

from cpu_worker.observability import (
    configure_worker_sentry,
    extract_trace_context,
    get_current_trace_id,
)


def test_worker_extracts_traceparent_header() -> None:
    """Worker extracts W3C traceparent headers and preserves trace_id in child spans."""
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        trace.set_tracer_provider(TracerProvider())

    tracer = trace.get_tracer("test.worker")
    carrier: dict[str, str] = {}
    with tracer.start_as_current_span("api.request") as parent_span:
        expected_trace_id = f"{parent_span.get_span_context().trace_id:032x}"
        propagate.inject(carrier)

    ctx = extract_trace_context(carrier)
    with tracer.start_as_current_span("cpu_worker.task", context=ctx):
        assert get_current_trace_id() == expected_trace_id


def test_worker_sentry_noop_without_dsn() -> None:
    """Worker Sentry initialization returns False when DSN is empty."""
    assert configure_worker_sentry(dsn="", environment="test", service_name="ai3d-cpu") is False

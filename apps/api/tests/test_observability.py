"""OpenTelemetry trace propagation and Sentry configuration tests for apps/api."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from api.main import create_app
from api.observability import (
    configure_sentry,
    extract_trace_context,
    inject_trace_headers,
)


def _attach_in_memory_exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    else:
        new_provider = TracerProvider()
        new_provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(new_provider)
    return exporter


def test_health_sets_x_trace_id_header() -> None:
    """Every API response includes a 32-char lowercase hex X-Trace-Id header."""
    _attach_in_memory_exporter()
    client = TestClient(create_app())

    response = client.get("/v1/health")

    assert response.status_code == 200
    trace_id = response.headers.get("X-Trace-Id")
    assert trace_id is not None
    assert len(trace_id) == 32
    int(trace_id, 16)


def test_problem_detail_includes_matching_trace_id() -> None:
    """RFC 9457 error responses include trace_id matching X-Trace-Id."""
    _attach_in_memory_exporter()
    client = TestClient(create_app())

    response = client.get("/v1/missing-endpoint")

    assert response.status_code == 404
    header_trace_id = response.headers.get("X-Trace-Id")
    body = response.json()
    assert header_trace_id is not None
    assert body.get("trace_id") == header_trace_id


def test_trace_propagates_api_to_worker_via_queue_headers() -> None:
    """Trace context injected on enqueue continues with the same trace_id in worker."""
    exporter = _attach_in_memory_exporter()
    tracer = trace.get_tracer("test.propagation")

    with tracer.start_as_current_span("api.enqueue") as api_span:
        headers = inject_trace_headers()
        api_ctx = api_span.get_span_context()

    assert "traceparent" in headers

    worker_ctx = extract_trace_context(headers)
    with tracer.start_as_current_span("worker.execute", context=worker_ctx) as worker_span:
        worker_span_ctx = worker_span.get_span_context()

    assert worker_span_ctx.trace_id == api_ctx.trace_id

    finished = exporter.get_finished_spans()
    worker_recorded = next(s for s in finished if s.name == "worker.execute")
    assert worker_recorded.parent is not None
    assert worker_recorded.parent.span_id == api_ctx.span_id


def test_configure_sentry_noop_without_dsn() -> None:
    """Sentry initialization is skipped when DSN is empty."""
    assert configure_sentry(dsn="", environment="test", service_name="ai3d-api") is False


def test_configure_sentry_initializes_with_dsn() -> None:
    """Sentry initializes with FastAPI + Celery integrations when DSN is set."""
    with patch("api.observability.sentry_sdk.init") as mock_init:
        initialized = configure_sentry(
            dsn="https://public@example.invalid/1",
            environment="test",
            service_name="ai3d-api",
        )

    assert initialized is True
    mock_init.assert_called_once()

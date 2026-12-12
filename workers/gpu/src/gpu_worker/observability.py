"""OpenTelemetry tracing and Sentry configuration for gpu_worker."""

from __future__ import annotations

import os
from collections.abc import Mapping

import sentry_sdk
from opentelemetry import propagate, trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.celery import CeleryInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from sentry_sdk.integrations.celery import CeleryIntegration

_CELERY_INSTRUMENTED = False


def configure_worker_opentelemetry(
    *,
    service_name: str,
    environment: str,
    otlp_endpoint: str = "",
) -> TracerProvider:
    """Configure OpenTelemetry TracerProvider and Celery trace extraction."""
    global _CELERY_INSTRUMENTED

    existing_provider = trace.get_tracer_provider()
    if isinstance(existing_provider, TracerProvider):
        provider = existing_provider
    else:
        resource = Resource.create(
            {
                "service.name": service_name,
                "deployment.environment": environment,
            }
        )
        provider = TracerProvider(resource=resource)
        if otlp_endpoint.strip():
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint.strip())
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)

    if not _CELERY_INSTRUMENTED:
        CeleryInstrumentor().instrument()  # type: ignore[no-untyped-call]
        _CELERY_INSTRUMENTED = True

    return provider


def configure_worker_sentry(*, dsn: str, environment: str, service_name: str) -> bool:
    """Initialize Sentry with CeleryIntegration when DSN is configured."""
    if not dsn.strip():
        return False
    sentry_sdk.init(
        dsn=dsn.strip(),
        environment=environment,
        integrations=[CeleryIntegration()],
        traces_sample_rate=0.0,
    )
    sentry_sdk.set_tag("service", service_name)
    return True


def configure_worker_observability(service_name: str) -> None:
    """Initialize OpenTelemetry and Sentry using environment variables."""
    environment = os.getenv("ENVIRONMENT", "development")
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    sentry_dsn = os.getenv("SENTRY_DSN", "")
    configure_worker_opentelemetry(
        service_name=service_name,
        environment=environment,
        otlp_endpoint=otlp_endpoint,
    )
    configure_worker_sentry(
        dsn=sentry_dsn,
        environment=environment,
        service_name=service_name,
    )


def extract_trace_context(headers: Mapping[str, str] | None) -> Context:
    """Extract W3C trace context from incoming Celery task headers."""
    return propagate.extract(dict(headers or {}))


def get_current_trace_id() -> str | None:
    """Return the active 32-char lowercase hex trace_id, or None when absent."""
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return None
    return f"{ctx.trace_id:032x}"

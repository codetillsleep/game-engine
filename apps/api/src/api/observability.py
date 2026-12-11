"""OpenTelemetry tracing and Sentry error reporting setup for apps/api."""

from __future__ import annotations

from collections.abc import Mapping

import sentry_sdk
from fastapi import FastAPI
from opentelemetry import propagate, trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.celery import CeleryInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from sentry_sdk.integrations.celery import CeleryIntegration
from sentry_sdk.integrations.fastapi import FastApiIntegration

_CELERY_INSTRUMENTED = False


def configure_opentelemetry(
    *,
    service_name: str,
    environment: str,
    otlp_endpoint: str = "",
) -> TracerProvider:
    """Configure OpenTelemetry TracerProvider and Celery trace propagation."""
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


def instrument_fastapi(application: FastAPI) -> None:
    """Attach OpenTelemetry ASGI middleware to a FastAPI application."""
    FastAPIInstrumentor.instrument_app(application)


def configure_sentry(*, dsn: str, environment: str, service_name: str) -> bool:
    """Initialize Sentry with FastAPI and Celery integrations when DSN is configured."""
    if not dsn.strip():
        return False
    sentry_sdk.init(
        dsn=dsn.strip(),
        environment=environment,
        integrations=[FastApiIntegration(), CeleryIntegration()],
        traces_sample_rate=0.0,
    )
    sentry_sdk.set_tag("service", service_name)
    return True


def get_current_trace_id() -> str | None:
    """Return the active 32-char lowercase hex trace_id, or None when absent."""
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return None
    return f"{ctx.trace_id:032x}"


def inject_trace_headers(headers: dict[str, str] | None = None) -> dict[str, str]:
    """Inject W3C trace context headers (traceparent/tracestate) into a carrier dict."""
    carrier: dict[str, str] = dict(headers) if headers is not None else {}
    propagate.inject(carrier)
    return carrier


def extract_trace_context(headers: Mapping[str, str] | None) -> Context:
    """Extract W3C trace context from message headers."""
    return propagate.extract(dict(headers or {}))

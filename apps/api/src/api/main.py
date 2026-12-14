"""FastAPI application entrypoint."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from http import HTTPStatus

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.config import get_settings
from api.errors import ProblemHTTPException, problem_response
from api.modules.analysis.router import router as analysis_router
from api.modules.assets.router import router as assets_router
from api.modules.auth.orgs_router import router as orgs_router
from api.modules.auth.router import router as auth_router
from api.modules.jobs.admin_router import router as admin_router
from api.modules.jobs.router import router as jobs_router
from api.modules.projects.router import router as projects_router
from api.modules.rigs.router import router as rigs_router
from api.observability import (
    configure_opentelemetry,
    configure_sentry,
    get_current_trace_id,
    instrument_fastapi,
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    configure_opentelemetry(
        service_name=settings.otel_service_name,
        environment=settings.environment,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )
    configure_sentry(
        dsn=settings.sentry_dsn,
        environment=settings.environment,
        service_name=settings.otel_service_name,
    )

    application = FastAPI(
        title="AI 3D Platform API",
        version="0.1.0",
        openapi_url=f"{settings.api_prefix}/openapi.json",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    v1_router = APIRouter(prefix=settings.api_prefix)

    @v1_router.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        """Liveness health check."""
        return {"status": "ok"}

    v1_router.include_router(auth_router)
    v1_router.include_router(orgs_router)
    v1_router.include_router(projects_router)
    v1_router.include_router(assets_router)
    v1_router.include_router(analysis_router)
    v1_router.include_router(jobs_router)
    v1_router.include_router(admin_router)
    v1_router.include_router(rigs_router)
    application.include_router(v1_router)

    @application.middleware("http")
    async def attach_trace_id_header(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Expose the active OpenTelemetry trace_id via X-Trace-Id."""
        response = await call_next(request)
        trace_id = get_current_trace_id()
        if trace_id is not None:
            response.headers["X-Trace-Id"] = trace_id
        return response

    @application.exception_handler(ProblemHTTPException)
    async def problem_http_exception_handler(
        request: Request,
        exc: ProblemHTTPException,
    ) -> JSONResponse:
        """Render domain ProblemHTTPException as RFC 9457 Problem Details."""
        return problem_response(
            status=exc.status_code,
            title=exc.title,
            detail=exc.detail,
            type_uri=exc.type_uri,
            instance=str(request.url.path),
            trace_id=get_current_trace_id(),
            extensions=exc.extensions,
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        """Render HTTP exceptions as RFC 9457 Problem Details."""
        try:
            title = HTTPStatus(exc.status_code).phrase
        except ValueError:
            title = "HTTP Error"
        detail = str(exc.detail) if exc.detail else None
        return problem_response(
            status=exc.status_code,
            title=title,
            detail=detail,
            instance=str(request.url.path),
            trace_id=get_current_trace_id(),
        )

    # Instrument after registering HTTP middleware so OTel spans wrap request handling.
    instrument_fastapi(application)

    return application


app = create_app()

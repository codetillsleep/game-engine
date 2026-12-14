"""RFC 9457 Problem Details error schema and response helpers."""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ProblemDetail(BaseModel):
    """RFC 9457 Problem Details representation."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None
    trace_id: str | None = None


class ProblemHTTPException(Exception):
    """Structured HTTP error carrying RFC 9457 Problem Details extension members."""

    def __init__(
        self,
        *,
        status_code: int,
        title: str,
        detail: str | None = None,
        type_uri: str = "about:blank",
        extensions: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail or title)
        self.status_code = status_code
        self.title = title
        self.detail = detail
        self.type_uri = type_uri
        self.extensions = extensions or {}


def problem_response(
    *,
    status: int,
    title: str,
    detail: str | None = None,
    type_uri: str = "about:blank",
    instance: str | None = None,
    trace_id: str | None = None,
    extensions: dict[str, Any] | None = None,
) -> JSONResponse:
    """Build an application/problem+json response."""
    problem = ProblemDetail(
        type=type_uri,
        title=title,
        status=status,
        detail=detail,
        instance=instance,
        trace_id=trace_id,
    )
    content = problem.model_dump(exclude_none=True)
    if extensions:
        for key, value in extensions.items():
            if key not in {"type", "title", "status", "detail", "instance", "trace_id"}:
                content[key] = value
    return JSONResponse(
        status_code=status,
        content=content,
        media_type="application/problem+json",
    )

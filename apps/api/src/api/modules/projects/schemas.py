"""Pydantic v2 schemas for org-scoped Project CRUD and cursor pagination."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class ProjectSort(StrEnum):
    """Supported sort orders for project listings."""

    UPDATED_AT_DESC = "updated_at_desc"
    UPDATED_AT_ASC = "updated_at_asc"
    CREATED_AT_DESC = "created_at_desc"
    CREATED_AT_ASC = "created_at_asc"
    NAME_ASC = "name_asc"
    NAME_DESC = "name_desc"


class ProjectCreate(BaseModel):
    """Create project request payload."""

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)


class ProjectUpdate(BaseModel):
    """Partial update payload for a project."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)


class ProjectOut(BaseModel):
    """Project response representation."""

    id: str
    org_id: str
    name: str
    description: str
    created_by: str
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


class ProjectListResponse(BaseModel):
    """Cursor-paginated project list response."""

    items: list[ProjectOut]
    next_cursor: str | None = None
    has_more: bool

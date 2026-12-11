"""Org-scoped Project CRUD, Idempotency-Key, soft delete, 30-day restore, cursor pagination."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from datetime import datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import InstrumentedAttribute, Session

from api.db import as_utc, get_db, new_id, utcnow
from api.modules.auth.dependencies import CurrentPrincipal, require_role
from api.modules.auth.models import OrgRole
from api.modules.jobs.audit import record_audit_event
from api.modules.projects.models import IdempotencyKey, Project
from api.modules.projects.schemas import (
    ProjectCreate,
    ProjectListResponse,
    ProjectOut,
    ProjectSort,
    ProjectUpdate,
)

router = APIRouter(prefix="/projects", tags=["projects"])

SOFT_DELETE_RETENTION = timedelta(days=30)

_require_viewer = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR, OrgRole.VIEWER)
_require_editor = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR)


def _to_project_out(project: Project) -> ProjectOut:
    return ProjectOut(
        id=project.id,
        org_id=project.org_id,
        name=project.name,
        description=project.description,
        created_by=project.created_by,
        created_at=project.created_at,
        updated_at=project.updated_at,
        deleted_at=project.deleted_at,
    )


def _sort_spec(
    sort: ProjectSort,
) -> tuple[InstrumentedAttribute[Any], bool]:
    if sort == ProjectSort.UPDATED_AT_DESC:
        return Project.updated_at, True
    if sort == ProjectSort.UPDATED_AT_ASC:
        return Project.updated_at, False
    if sort == ProjectSort.CREATED_AT_DESC:
        return Project.created_at, True
    if sort == ProjectSort.CREATED_AT_ASC:
        return Project.created_at, False
    if sort == ProjectSort.NAME_ASC:
        return Project.name, False
    return Project.name, True


def _encode_cursor(sort: ProjectSort, project: Project) -> str:
    if sort in {ProjectSort.UPDATED_AT_DESC, ProjectSort.UPDATED_AT_ASC}:
        raw_val: str = as_utc(project.updated_at).isoformat()
    elif sort in {ProjectSort.CREATED_AT_DESC, ProjectSort.CREATED_AT_ASC}:
        raw_val = as_utc(project.created_at).isoformat()
    else:
        raw_val = project.name

    payload = json.dumps({"s": sort.value, "v": raw_val, "id": project.id}, separators=(",", ":"))
    return base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str, expected_sort: ProjectSort) -> tuple[datetime | str, str]:
    try:
        decoded = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        data = json.loads(decoded)
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid pagination cursor.",
        ) from exc

    if (
        not isinstance(data, dict)
        or data.get("s") != expected_sort.value
        or not isinstance(data.get("id"), str)
        or not isinstance(data.get("v"), str)
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Pagination cursor does not match sort order.",
        )

    raw_val = data["v"]
    if expected_sort in {
        ProjectSort.UPDATED_AT_DESC,
        ProjectSort.UPDATED_AT_ASC,
        ProjectSort.CREATED_AT_DESC,
        ProjectSort.CREATED_AT_ASC,
    }:
        try:
            parsed_val: datetime | str = datetime.fromisoformat(raw_val)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid datetime in pagination cursor.",
            ) from exc
    else:
        parsed_val = raw_val
    return parsed_val, data["id"]


@router.post(
    "",
    response_model=ProjectOut,
    status_code=status.HTTP_201_CREATED,
)
def create_project(
    payload: ProjectCreate,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
) -> ProjectOut | Response:
    """Create an org-scoped project, honoring Idempotency-Key."""
    clean_name = payload.name.strip()
    clean_desc = payload.description
    request_hash = hashlib.sha256(
        json.dumps({"name": clean_name, "description": clean_desc}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if idempotency_key is not None:
        key_val = idempotency_key.strip()
        if not key_val or len(key_val) > 128:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Idempotency-Key must be between 1 and 128 characters.",
            )
        existing_idem = db.scalar(
            select(IdempotencyKey).where(
                IdempotencyKey.org_id == principal.org_id,
                IdempotencyKey.key == key_val,
                IdempotencyKey.method == "POST",
                IdempotencyKey.path == "/v1/projects",
            )
        )
        if existing_idem is not None:
            if existing_idem.request_hash != request_hash:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency-Key already used with a different request payload.",
                )
            return JSONResponse(
                status_code=existing_idem.status_code,
                content=json.loads(existing_idem.response_body),
            )
    else:
        key_val = ""

    now = utcnow()
    project = Project(
        id=new_id(),
        org_id=principal.org_id,
        name=clean_name,
        description=clean_desc,
        created_by=principal.user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(project)
    db.flush()

    out = _to_project_out(project)
    if key_val:
        db.add(
            IdempotencyKey(
                id=new_id(),
                org_id=principal.org_id,
                key=key_val,
                method="POST",
                path="/v1/projects",
                request_hash=request_hash,
                status_code=status.HTTP_201_CREATED,
                response_body=out.model_dump_json(),
            )
        )
    db.commit()
    return out


@router.get("", response_model=ProjectListResponse)
def list_projects(
    principal: CurrentPrincipal = Depends(_require_viewer),
    search: str | None = Query(default=None, max_length=160),
    sort: ProjectSort = Query(default=ProjectSort.UPDATED_AT_DESC),
    limit: int = Query(default=24, ge=1, le=100),
    cursor: str | None = Query(default=None),
    include_deleted: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> ProjectListResponse:
    """List org-scoped projects with search, sort, and cursor pagination (24/page default)."""
    stmt = select(Project).where(Project.org_id == principal.org_id)

    if not include_deleted:
        stmt = stmt.where(Project.deleted_at.is_(None))

    if search is not None and search.strip():
        term = f"%{search.strip()}%"
        stmt = stmt.where(or_(Project.name.ilike(term), Project.description.ilike(term)))

    sort_col, is_desc = _sort_spec(sort)
    if cursor is not None:
        cursor_val, cursor_id = _decode_cursor(cursor, sort)
        if is_desc:
            stmt = stmt.where(
                or_(
                    sort_col < cursor_val,
                    and_(sort_col == cursor_val, Project.id < cursor_id),
                )
            )
        else:
            stmt = stmt.where(
                or_(
                    sort_col > cursor_val,
                    and_(sort_col == cursor_val, Project.id > cursor_id),
                )
            )

    if is_desc:
        stmt = stmt.order_by(sort_col.desc(), Project.id.desc())
    else:
        stmt = stmt.order_by(sort_col.asc(), Project.id.asc())

    rows = list(db.scalars(stmt.limit(limit + 1)).all())
    has_more = len(rows) > limit
    page_rows = rows[:limit]
    next_cursor = _encode_cursor(sort, page_rows[-1]) if has_more and page_rows else None

    return ProjectListResponse(
        items=[_to_project_out(row) for row in page_rows],
        next_cursor=next_cursor,
        has_more=has_more,
    )


def _get_org_project(db: Session, *, project_id: str, org_id: str) -> Project:
    project = db.scalar(select(Project).where(Project.id == project_id, Project.org_id == org_id))
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    return project


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(
    project_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    include_deleted: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> ProjectOut:
    """Fetch a single org-scoped project by ID."""
    project = _get_org_project(db, project_id=project_id, org_id=principal.org_id)
    if project.deleted_at is not None and not include_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    return _to_project_out(project)


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(
    project_id: str,
    payload: ProjectUpdate,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
) -> ProjectOut:
    """Update an active org-scoped project."""
    project = _get_org_project(db, project_id=project_id, org_id=principal.org_id)
    if project.deleted_at is not None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    if payload.name is not None:
        project.name = payload.name.strip()
    if payload.description is not None:
        project.description = payload.description
    project.updated_at = utcnow()
    db.commit()
    db.refresh(project)
    return _to_project_out(project)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: str,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
) -> None:
    """Soft-delete an org-scoped project (recoverable for 30 days)."""
    project = _get_org_project(db, project_id=project_id, org_id=principal.org_id)
    if project.deleted_at is None:
        now = utcnow()
        project.deleted_at = now
        project.updated_at = now
        record_audit_event(
            db,
            org_id=principal.org_id,
            actor_user_id=principal.user_id,
            action="project.delete",
            resource_type="project",
            resource_id=project.id,
        )
        db.commit()


@router.post("/{project_id}:restore", response_model=ProjectOut)
def restore_project(
    project_id: str,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
) -> ProjectOut:
    """Restore a soft-deleted project within the 30-day retention window."""
    project = _get_org_project(db, project_id=project_id, org_id=principal.org_id)
    if project.deleted_at is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project is not deleted.",
        )

    now = utcnow()
    if now - as_utc(project.deleted_at) > SOFT_DELETE_RETENTION:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Project recovery window (30 days) has expired.",
        )

    project.deleted_at = None
    project.updated_at = now
    record_audit_event(
        db,
        org_id=principal.org_id,
        actor_user_id=principal.user_id,
        action="project.restore",
        resource_type="project",
        resource_id=project.id,
    )
    db.commit()
    db.refresh(project)
    return _to_project_out(project)

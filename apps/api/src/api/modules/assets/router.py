"""Asset upload, resumable multipart, version listing, and signed download endpoints."""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
from typing import Any, Protocol

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.celery_client import enqueue_task
from api.config import Settings, get_settings
from api.db import get_db, new_id, utcnow
from api.modules.assets.models import Asset, AssetStatus, AssetVersion
from api.modules.assets.schemas import (
    AssetOut,
    AssetVersionOut,
    CompleteUploadRequest,
    CompleteUploadResponse,
    InitUploadRequest,
    InitUploadResponse,
    PresignedPartOut,
    ResumeUploadRequest,
    ResumeUploadResponse,
    SignedDownloadResponse,
    UploadedPartOut,
)
from api.modules.assets.storage import (
    CompletedPart,
    StorageClient,
    build_original_key,
    build_quarantine_key,
    get_storage_client,
)
from api.modules.auth.dependencies import CurrentPrincipal, require_role
from api.modules.auth.models import OrgRole
from api.modules.jobs.audit import record_audit_event, record_usage_event
from api.modules.projects.models import IdempotencyKey, Project

router = APIRouter(tags=["assets"])

ALLOWED_EXTENSIONS = frozenset({"glb", "gltf", "obj", "fbx", "ply", "stl", "zip"})

_require_viewer = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR, OrgRole.VIEWER)
_require_editor = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR)


class TaskDispatcher(Protocol):
    """Async background task dispatcher (overridable in tests)."""

    def dispatch(self, task_name: str, *, kwargs: dict[str, Any], queue: str) -> str:
        """Enqueue a task and return its task ID."""


class CeleryTaskDispatcher:
    """Default Celery task dispatcher with W3C trace propagation."""

    def dispatch(self, task_name: str, *, kwargs: dict[str, Any], queue: str) -> str:
        return enqueue_task(task_name, kwargs=kwargs, queue=queue)


_DEFAULT_DISPATCHER = CeleryTaskDispatcher()


def get_task_dispatcher() -> TaskDispatcher:
    """FastAPI dependency returning the task dispatcher."""
    return _DEFAULT_DISPATCHER


def _extract_extension(filename: str) -> str:
    clean = posixpath.basename(filename.replace("\\", "/")).strip()
    _, ext = posixpath.splitext(clean)
    normalized = ext.lstrip(".").lower()
    if normalized not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '.{normalized or 'none'}'.",
        )
    return normalized


def _to_version_out(version: AssetVersion) -> AssetVersionOut:
    return AssetVersionOut(
        id=version.id,
        org_id=version.org_id,
        asset_id=version.asset_id,
        version_number=version.version_number,
        status=version.status,
        declared_format=version.declared_format,
        detected_format=version.detected_format,
        original_filename=version.original_filename,
        content_type=version.content_type,
        size_bytes=version.size_bytes,
        sha256=version.sha256,
        storage_key=version.storage_key,
        scan_status=version.scan_status,
        scan_signature=version.scan_signature,
        error_code=version.error_code,
        error_message=version.error_message,
        created_at=version.created_at,
        updated_at=version.updated_at,
    )


def _to_asset_out(asset: Asset, latest_version: AssetVersion | None = None) -> AssetOut:
    return AssetOut(
        id=asset.id,
        org_id=asset.org_id,
        project_id=asset.project_id,
        name=asset.name,
        current_version_id=asset.current_version_id,
        created_by=asset.created_by,
        created_at=asset.created_at,
        updated_at=asset.updated_at,
        latest_version=_to_version_out(latest_version) if latest_version is not None else None,
    )


def _get_org_project_active(db: Session, *, project_id: str, org_id: str) -> Project:
    project = db.scalar(
        select(Project).where(
            Project.id == project_id,
            Project.org_id == org_id,
            Project.deleted_at.is_(None),
        )
    )
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


def _get_org_asset(db: Session, *, asset_id: str, org_id: str) -> Asset:
    asset = db.scalar(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == org_id,
            Asset.deleted_at.is_(None),
        )
    )
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found.")
    return asset


@router.post(
    "/projects/{project_id}/assets:initUpload",
    response_model=InitUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def init_upload(
    project_id: str,
    payload: InitUploadRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    storage: StorageClient = Depends(get_storage_client),
) -> InitUploadResponse | Response:
    """Initialize a resumable presigned multipart upload directly to object storage."""
    _get_org_project_active(db, project_id=project_id, org_id=principal.org_id)

    if payload.size_bytes > settings.upload_max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Upload exceeds maximum allowed size of {settings.upload_max_bytes} bytes.",
        )

    ext = _extract_extension(payload.filename)
    idem_path = f"/v1/projects/{project_id}/assets:initUpload"
    request_hash = hashlib.sha256(
        json.dumps(
            {
                "filename": payload.filename,
                "size_bytes": payload.size_bytes,
                "content_type": payload.content_type,
                "asset_id": payload.asset_id,
                "name": payload.name,
            },
            sort_keys=True,
        ).encode("utf-8")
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
                IdempotencyKey.path == idem_path,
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
    if payload.asset_id is not None:
        asset = _get_org_asset(db, asset_id=payload.asset_id, org_id=principal.org_id)
        if asset.project_id != project_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found.")
        max_ver = db.scalar(
            select(func.max(AssetVersion.version_number)).where(AssetVersion.asset_id == asset.id)
        )
        version_number = int(max_ver or 0) + 1
    else:
        clean_name = (
            payload.name or posixpath.basename(payload.filename.replace("\\", "/"))
        ).strip()
        asset = Asset(
            id=new_id(),
            org_id=principal.org_id,
            project_id=project_id,
            name=clean_name[:160] or "Untitled Asset",
            created_by=principal.user_id,
            created_at=now,
            updated_at=now,
        )
        db.add(asset)
        db.flush()
        version_number = 1

    version_id = new_id()
    storage_key = build_original_key(
        org_id=principal.org_id,
        project_id=project_id,
        asset_id=asset.id,
        version_number=version_number,
        ext=ext,
    )
    upload_id = storage.create_multipart_upload(key=storage_key, content_type=payload.content_type)

    part_size = settings.upload_part_size_bytes
    total_parts = max(1, math.ceil(payload.size_bytes / part_size))
    presigned_parts = [
        PresignedPartOut(
            part_number=part_num,
            url=storage.presign_upload_part(
                key=storage_key,
                upload_id=upload_id,
                part_number=part_num,
                expires_in=settings.upload_presign_ttl_seconds,
            ),
        )
        for part_num in range(1, total_parts + 1)
    ]

    version = AssetVersion(
        id=version_id,
        org_id=principal.org_id,
        asset_id=asset.id,
        version_number=version_number,
        status=AssetStatus.UPLOADING.value,
        declared_format=ext,
        original_filename=posixpath.basename(payload.filename.replace("\\", "/"))[:255],
        content_type=payload.content_type,
        size_bytes=payload.size_bytes,
        storage_key=storage_key,
        upload_id=upload_id,
        scan_status="pending",
        created_by=principal.user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(version)
    asset.current_version_id = version_id
    asset.updated_at = now
    db.flush()

    response_payload = InitUploadResponse(
        asset_id=asset.id,
        version_id=version_id,
        version_number=version_number,
        upload_id=upload_id,
        storage_key=storage_key,
        part_size_bytes=part_size,
        total_parts=total_parts,
        parts=presigned_parts,
    )
    if key_val:
        db.add(
            IdempotencyKey(
                id=new_id(),
                org_id=principal.org_id,
                key=key_val,
                method="POST",
                path=idem_path,
                request_hash=request_hash,
                status_code=status.HTTP_201_CREATED,
                response_body=response_payload.model_dump_json(),
            )
        )
    db.commit()
    return response_payload


@router.post("/assets/{asset_id}:resumeUpload", response_model=ResumeUploadResponse)
def resume_upload(
    asset_id: str,
    payload: ResumeUploadRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    storage: StorageClient = Depends(get_storage_client),
) -> ResumeUploadResponse:
    """List already-uploaded parts and reissue presigned URLs for missing parts."""
    _get_org_asset(db, asset_id=asset_id, org_id=principal.org_id)
    version = db.scalar(
        select(AssetVersion).where(
            AssetVersion.id == payload.version_id,
            AssetVersion.asset_id == asset_id,
            AssetVersion.org_id == principal.org_id,
        )
    )
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Asset version not found."
        )
    if version.status != AssetStatus.UPLOADING.value or not version.upload_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Upload is not in an active resumable state.",
        )

    uploaded = storage.list_uploaded_parts(key=version.storage_key, upload_id=version.upload_id)
    uploaded_numbers = {part.part_number for part in uploaded}
    total_parts = max(1, math.ceil(version.size_bytes / settings.upload_part_size_bytes))
    missing = [
        PresignedPartOut(
            part_number=part_num,
            url=storage.presign_upload_part(
                key=version.storage_key,
                upload_id=version.upload_id,
                part_number=part_num,
                expires_in=settings.upload_presign_ttl_seconds,
            ),
        )
        for part_num in range(1, total_parts + 1)
        if part_num not in uploaded_numbers
    ]
    return ResumeUploadResponse(
        asset_id=asset_id,
        version_id=version.id,
        upload_id=version.upload_id,
        uploaded_parts=[
            UploadedPartOut(part_number=p.part_number, etag=p.etag, size=p.size) for p in uploaded
        ],
        missing_parts=missing,
    )


@router.post(
    "/assets/{asset_id}:completeUpload",
    response_model=CompleteUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def complete_upload(
    asset_id: str,
    payload: CompleteUploadRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
    storage: StorageClient = Depends(get_storage_client),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> CompleteUploadResponse:
    """Finalize S3 multipart upload and enqueue ClamAV + format ingest task."""
    _get_org_asset(db, asset_id=asset_id, org_id=principal.org_id)
    version = db.scalar(
        select(AssetVersion).where(
            AssetVersion.id == payload.version_id,
            AssetVersion.asset_id == asset_id,
            AssetVersion.org_id == principal.org_id,
        )
    )
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Asset version not found."
        )
    if version.status != AssetStatus.UPLOADING.value or not version.upload_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Asset version is not awaiting upload completion.",
        )

    storage.complete_multipart_upload(
        key=version.storage_key,
        upload_id=version.upload_id,
        parts=[CompletedPart(part_number=p.part_number, etag=p.etag) for p in payload.parts],
    )
    version.status = AssetStatus.SCANNING.value
    version.updated_at = utcnow()
    record_audit_event(
        db,
        org_id=principal.org_id,
        actor_user_id=principal.user_id,
        action="asset.upload_complete",
        resource_type="asset_version",
        resource_id=version.id,
        metadata={"asset_id": asset_id, "size_bytes": version.size_bytes},
    )
    record_usage_event(
        db,
        org_id=principal.org_id,
        metric="storage_bytes",
        quantity=version.size_bytes,
        resource_id=version.id,
        metadata={"asset_id": asset_id},
    )
    db.commit()

    task_id = dispatcher.dispatch(
        "cpu_worker.tasks.ingest_uploaded_asset",
        kwargs={
            "asset_id": asset_id,
            "version_id": version.id,
            "storage_key": version.storage_key,
            "quarantine_key": build_quarantine_key(version.storage_key),
            "declared_format": version.declared_format,
        },
        queue="cpu",
    )
    return CompleteUploadResponse(
        asset_id=asset_id,
        version_id=version.id,
        status=version.status,
        task_id=task_id,
    )


@router.get("/projects/{project_id}/assets", response_model=list[AssetOut])
def list_project_assets(
    project_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> list[AssetOut]:
    """List org-scoped assets inside a project."""
    _get_org_project_active(db, project_id=project_id, org_id=principal.org_id)
    assets = list(
        db.scalars(
            select(Asset)
            .where(
                Asset.org_id == principal.org_id,
                Asset.project_id == project_id,
                Asset.deleted_at.is_(None),
            )
            .order_by(Asset.updated_at.desc())
        ).all()
    )
    results: list[AssetOut] = []
    for asset in assets:
        latest = (
            db.get(AssetVersion, asset.current_version_id) if asset.current_version_id else None
        )
        results.append(_to_asset_out(asset, latest))
    return results


@router.get("/assets/{asset_id}", response_model=AssetOut)
def get_asset(
    asset_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> AssetOut:
    """Fetch an org-scoped asset and its latest version."""
    asset = _get_org_asset(db, asset_id=asset_id, org_id=principal.org_id)
    latest = db.get(AssetVersion, asset.current_version_id) if asset.current_version_id else None
    return _to_asset_out(asset, latest)


@router.get("/assets/{asset_id}/versions", response_model=list[AssetVersionOut])
def list_asset_versions(
    asset_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> list[AssetVersionOut]:
    """List all versions of an org-scoped asset."""
    _get_org_asset(db, asset_id=asset_id, org_id=principal.org_id)
    versions = list(
        db.scalars(
            select(AssetVersion)
            .where(AssetVersion.asset_id == asset_id, AssetVersion.org_id == principal.org_id)
            .order_by(AssetVersion.version_number.desc())
        ).all()
    )
    return [_to_version_out(v) for v in versions]


@router.get("/assets/{asset_id}/download", response_model=SignedDownloadResponse)
def get_signed_download(
    asset_id: str,
    version_id: str | None = Query(default=None),
    expires_in: int = Query(default=900, ge=60, le=900),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    storage: StorageClient = Depends(get_storage_client),
) -> SignedDownloadResponse:
    """Return a short-lived (<= 15 min) signed download URL for a clean, ready version."""
    asset = _get_org_asset(db, asset_id=asset_id, org_id=principal.org_id)
    target_version_id = version_id or asset.current_version_id
    if not target_version_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No asset version found.")

    version = db.scalar(
        select(AssetVersion).where(
            AssetVersion.id == target_version_id,
            AssetVersion.asset_id == asset_id,
            AssetVersion.org_id == principal.org_id,
        )
    )
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Asset version not found."
        )
    if version.status == AssetStatus.QUARANTINED.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Download blocked: asset version is quarantined.",
        )
    if version.status != AssetStatus.READY.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Asset version is not ready for download (status={version.status}).",
        )

    ttl = min(expires_in, settings.download_presign_ttl_seconds, 900)
    url = storage.presign_download(
        key=version.storage_key,
        expires_in=ttl,
        filename=version.original_filename,
    )
    return SignedDownloadResponse(
        url=url,
        expires_in=ttl,
        filename=version.original_filename,
        content_type=version.content_type,
        size_bytes=version.size_bytes,
        sha256=version.sha256,
    )

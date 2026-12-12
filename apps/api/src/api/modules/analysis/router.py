"""Org-scoped asset analysis endpoints: POST :analyze and GET /analysis (P2-05)."""

from __future__ import annotations

import json
import posixpath

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.db import get_db, new_id, utcnow
from api.modules.analysis.models import AssetAnalysis, AssetClassification, AssetLandmarks
from api.modules.analysis.schemas import (
    AnalyzeAssetRequest,
    AnalyzeAssetResponse,
    AssetAnalysisOut,
    AssetClassificationOut,
    AssetLandmarksOut,
    ClassificationOverrideRequest,
    LandmarkPointOut,
    PoseSummaryOut,
    RepairAssetRequest,
    RepairAssetResponse,
)
from api.modules.assets.models import Asset, AssetStatus, AssetVersion
from api.modules.assets.router import TaskDispatcher, get_task_dispatcher
from api.modules.auth.dependencies import CurrentPrincipal, require_role
from api.modules.auth.models import OrgRole
from api.modules.jobs.audit import record_audit_event, record_usage_event
from api.modules.jobs.pubsub import JobEventBroker, get_job_event_broker
from api.modules.jobs.service import create_job
from meshcore.analysis import ANALYSIS_PIPELINE_VERSION
from meshcore.intelligence import INTELLIGENCE_SCHEMA_VERSION
from meshcore.repair import REPAIR_OPERATIONS

router = APIRouter(tags=["analysis"])

_require_viewer = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR, OrgRole.VIEWER)
_require_editor = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR)


def _to_analysis_out(row: AssetAnalysis) -> AssetAnalysisOut:
    return AssetAnalysisOut(
        id=row.id,
        org_id=row.org_id,
        asset_id=row.asset_id,
        asset_version_id=row.asset_version_id,
        input_sha256=row.input_sha256,
        pipeline_version=row.pipeline_version,
        schema_version=row.schema_version,
        storage_key=row.storage_key,
        compute_time_ms=row.compute_time_ms,
        report=json.loads(row.report_json),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _resolve_org_asset_and_version(
    db: Session,
    *,
    org_id: str,
    asset_id: str,
    version_id: str | None,
) -> tuple[Asset, AssetVersion]:
    asset = db.scalar(
        select(Asset).where(
            Asset.id == asset_id,
            Asset.org_id == org_id,
            Asset.deleted_at.is_(None),
        )
    )
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found.")

    if version_id is not None:
        version = db.scalar(
            select(AssetVersion).where(
                AssetVersion.id == version_id,
                AssetVersion.asset_id == asset.id,
                AssetVersion.org_id == org_id,
            )
        )
    elif asset.current_version_id is not None:
        version = db.scalar(
            select(AssetVersion).where(
                AssetVersion.id == asset.current_version_id,
                AssetVersion.asset_id == asset.id,
                AssetVersion.org_id == org_id,
            )
        )
    else:
        version = db.scalar(
            select(AssetVersion)
            .where(AssetVersion.asset_id == asset.id, AssetVersion.org_id == org_id)
            .order_by(AssetVersion.version_number.desc())
            .limit(1)
        )

    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Asset version not found.",
        )
    return asset, version


@router.post(
    "/assets/{asset_id}:analyze",
    response_model=AnalyzeAssetResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_asset_analysis(
    asset_id: str,
    response: Response,
    payload: AnalyzeAssetRequest | None = None,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> AnalyzeAssetResponse:
    """Return cached analysis report or enqueue async CPU analysis job (P2-05)."""
    req = payload or AnalyzeAssetRequest()
    asset, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=req.version_id,
    )

    if version.status != AssetStatus.READY.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Asset version is in status '{version.status}' and cannot be analyzed yet.",
        )

    if not req.force and version.sha256:
        cached = db.scalar(
            select(AssetAnalysis).where(
                AssetAnalysis.org_id == principal.org_id,
                AssetAnalysis.asset_version_id == version.id,
                AssetAnalysis.input_sha256 == version.sha256,
                AssetAnalysis.pipeline_version == ANALYSIS_PIPELINE_VERSION,
            )
        )
        if cached is not None:
            response.status_code = status.HTTP_200_OK
            return AnalyzeAssetResponse(
                cached=True,
                job_id=None,
                status="succeeded",
                analysis=_to_analysis_out(cached),
            )

    base_dir = posixpath.dirname(version.storage_key)
    canonical_npz_key = f"{base_dir}/canonical.npz"
    canonical_json_key = f"{base_dir}/canonical.json"
    analysis_key = f"{base_dir}/analysis.json"
    input_sha256 = version.sha256 or ""

    task_kwargs = {
        "asset_id": asset.id,
        "version_id": version.id,
        "canonical_npz_key": canonical_npz_key,
        "canonical_json_key": canonical_json_key,
        "analysis_key": analysis_key,
        "input_sha256": input_sha256,
        "pipeline_version": ANALYSIS_PIPELINE_VERSION,
        "force": req.force,
    }
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type="analyze",
        input_refs=task_kwargs,
        idempotency_key=idempotency_key,
        pipeline_version=ANALYSIS_PIPELINE_VERSION,
        broker=broker,
    )
    if created:
        task_id = dispatcher.dispatch(
            "cpu_worker.tasks.analyze_asset",
            kwargs={"job_id": job.id, **task_kwargs},
            queue="cpu",
        )
        job.celery_task_id = task_id
        record_audit_event(
            db,
            org_id=principal.org_id,
            actor_user_id=principal.user_id,
            action="asset.analyze_requested",
            resource_type="asset_version",
            resource_id=version.id,
            metadata={"job_id": job.id, "force": req.force},
        )
        record_usage_event(
            db,
            org_id=principal.org_id,
            metric="analysis_requested",
            quantity=1,
            resource_id=version.id,
            metadata={"asset_id": asset.id, "job_id": job.id},
        )
        db.commit()
        db.refresh(job)

    return AnalyzeAssetResponse(
        cached=False,
        job_id=job.id,
        status=job.state,
        analysis=None,
    )


@router.post(
    "/assets/{asset_id}:repair",
    response_model=RepairAssetResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_asset_repair(
    asset_id: str,
    payload: RepairAssetRequest | None = None,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> RepairAssetResponse:
    """Enqueue reversible mesh repair job creating a new immutable AssetVersion (P2-07)."""
    req = payload or RepairAssetRequest()
    asset, source_version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=req.version_id,
    )

    if source_version.status != AssetStatus.READY.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Asset version is in status '{source_version.status}' and cannot be repaired."
            ),
        )

    raw_ops = REPAIR_OPERATIONS if req.operations is None else req.operations
    operations = [str(op) for op in raw_ops]
    source_dir = posixpath.dirname(source_version.storage_key)
    source_canonical_npz_key = f"{source_dir}/canonical.npz"
    source_canonical_json_key = f"{source_dir}/canonical.json"

    job_inputs = {
        "asset_id": asset.id,
        "source_version_id": source_version.id,
        "source_canonical_npz_key": source_canonical_npz_key,
        "source_canonical_json_key": source_canonical_json_key,
        "operations": operations,
        "max_hole_edges": req.max_hole_edges,
        "min_component_face_ratio": req.min_component_face_ratio,
    }
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type="repair",
        input_refs=job_inputs,
        idempotency_key=idempotency_key,
        pipeline_version=ANALYSIS_PIPELINE_VERSION,
        broker=broker,
    )

    if not created:
        out_refs = json.loads(job.output_refs_json)
        return RepairAssetResponse(
            job_id=job.id,
            status=job.state,
            source_version_id=source_version.id,
            target_version_id=str(out_refs["target_version_id"]),
            target_version_number=int(out_refs["target_version_number"]),
            operations=operations,
        )

    max_ver = db.scalar(
        select(func.max(AssetVersion.version_number)).where(AssetVersion.asset_id == asset.id)
    )
    target_version_number = int(max_ver or 0) + 1
    target_prefix = f"{asset.org_id}/{asset.project_id}/{asset.id}/v{target_version_number}"
    now = utcnow()
    target_version = AssetVersion(
        id=new_id(),
        org_id=principal.org_id,
        asset_id=asset.id,
        version_number=target_version_number,
        status=AssetStatus.REPAIRING.value,
        declared_format=source_version.declared_format,
        detected_format=source_version.detected_format,
        original_filename=source_version.original_filename,
        content_type="application/octet-stream",
        size_bytes=0,
        sha256=None,
        storage_key=f"{target_prefix}/canonical.npz",
        scan_status="clean",
        created_by=principal.user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(target_version)
    db.flush()

    job.output_refs_json = json.dumps(
        {
            "target_version_id": target_version.id,
            "target_version_number": target_version_number,
            "target_prefix": target_prefix,
        },
        sort_keys=True,
    )
    task_id = dispatcher.dispatch(
        "cpu_worker.tasks.repair_asset",
        kwargs={
            "job_id": job.id,
            "asset_id": asset.id,
            "source_version_id": source_version.id,
            "target_version_id": target_version.id,
            "source_canonical_npz_key": source_canonical_npz_key,
            "source_canonical_json_key": source_canonical_json_key,
            "target_prefix": target_prefix,
            "operations": operations,
            "max_hole_edges": req.max_hole_edges,
            "min_component_face_ratio": req.min_component_face_ratio,
        },
        queue="cpu",
    )
    job.celery_task_id = task_id
    record_audit_event(
        db,
        org_id=principal.org_id,
        actor_user_id=principal.user_id,
        action="asset.repair_requested",
        resource_type="asset_version",
        resource_id=target_version.id,
        metadata={
            "job_id": job.id,
            "source_version_id": source_version.id,
            "target_version_number": target_version_number,
            "operations": operations,
        },
    )
    record_usage_event(
        db,
        org_id=principal.org_id,
        metric="repair_requested",
        quantity=1,
        resource_id=target_version.id,
        metadata={"asset_id": asset.id, "job_id": job.id},
    )
    db.commit()
    db.refresh(job)

    return RepairAssetResponse(
        job_id=job.id,
        status=job.state,
        source_version_id=source_version.id,
        target_version_id=target_version.id,
        target_version_number=target_version_number,
        operations=operations,
    )


@router.get("/assets/{asset_id}/analysis", response_model=AssetAnalysisOut)
def get_asset_analysis(
    asset_id: str,
    version_id: str | None = Query(default=None),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> AssetAnalysisOut:
    """Return latest persisted org-scoped AnalysisReport for an asset version (P2-05)."""
    _, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=version_id,
    )

    row = db.scalar(
        select(AssetAnalysis).where(
            AssetAnalysis.org_id == principal.org_id,
            AssetAnalysis.asset_version_id == version.id,
            AssetAnalysis.pipeline_version == ANALYSIS_PIPELINE_VERSION,
        )
    )
    if row is None:
        row = db.scalar(
            select(AssetAnalysis)
            .where(
                AssetAnalysis.org_id == principal.org_id,
                AssetAnalysis.asset_version_id == version.id,
            )
            .order_by(AssetAnalysis.created_at.desc())
            .limit(1)
        )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis report not found for this asset version.",
        )
    return _to_analysis_out(row)


def _to_classification_out(row: AssetClassification) -> AssetClassificationOut:
    effective = (
        row.user_override_class
        if row.is_user_override and row.user_override_class
        else row.predicted_class
    )
    return AssetClassificationOut(
        id=row.id,
        org_id=row.org_id,
        asset_id=row.asset_id,
        asset_version_id=row.asset_version_id,
        effective_class=effective,
        predicted_class=row.predicted_class,
        probabilities=json.loads(row.probabilities_json),
        confidence=row.confidence,
        temperature=row.temperature,
        is_ood=row.is_ood,
        ood=json.loads(row.ood_json),
        user_override_class=row.user_override_class,
        is_user_override=row.is_user_override,
        override_by_user_id=row.override_by_user_id,
        override_note=row.override_note,
        model_name=row.model_name,
        model_version=row.model_version,
        input_sha256=row.input_sha256,
        schema_version=row.schema_version,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_landmarks_out(row: AssetLandmarks) -> AssetLandmarksOut:
    points = [LandmarkPointOut(**item) for item in json.loads(row.landmarks_json)]
    return AssetLandmarksOut(
        id=row.id,
        org_id=row.org_id,
        asset_id=row.asset_id,
        asset_version_id=row.asset_version_id,
        landmarks=points,
        pose=PoseSummaryOut(
            pose=row.pose,
            pose_confidence=row.pose_confidence,
            up_axis=row.up_axis,
            up_axis_confidence=row.up_axis_confidence,
            facing=row.facing,
            facing_confidence=row.facing_confidence,
        ),
        model_name=row.model_name,
        model_version=row.model_version,
        input_sha256=row.input_sha256,
        schema_version=row.schema_version,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("/assets/{asset_id}/landmarks", response_model=AssetLandmarksOut)
def get_asset_landmarks(
    asset_id: str,
    version_id: str | None = Query(default=None),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> AssetLandmarksOut:
    """Return predicted 22-point landmarks and pose/orientation for an asset version (P2-18)."""
    _, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=version_id,
    )
    row = db.scalar(
        select(AssetLandmarks).where(
            AssetLandmarks.org_id == principal.org_id,
            AssetLandmarks.asset_version_id == version.id,
        )
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Landmarks not found for this asset version.",
        )
    return _to_landmarks_out(row)


@router.get("/assets/{asset_id}/classification", response_model=AssetClassificationOut)
def get_asset_classification(
    asset_id: str,
    version_id: str | None = Query(default=None),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> AssetClassificationOut:
    """Return calibrated mesh classification, OOD status, and user override (P2-16, P2-19)."""
    _, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=version_id,
    )
    row = db.scalar(
        select(AssetClassification).where(
            AssetClassification.org_id == principal.org_id,
            AssetClassification.asset_version_id == version.id,
        )
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Classification not found for this asset version.",
        )
    return _to_classification_out(row)


@router.put("/assets/{asset_id}/classification", response_model=AssetClassificationOut)
def override_asset_classification(
    asset_id: str,
    payload: ClassificationOverrideRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
) -> AssetClassificationOut:
    """Apply an org-scoped user classification override while preserving predictions."""
    asset, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=payload.version_id,
    )
    now = utcnow()
    row = db.scalar(
        select(AssetClassification).where(
            AssetClassification.org_id == principal.org_id,
            AssetClassification.asset_version_id == version.id,
        )
    )
    if row is None:
        row = AssetClassification(
            id=new_id(),
            org_id=principal.org_id,
            asset_id=asset.id,
            asset_version_id=version.id,
            predicted_class=payload.classification,
            probabilities_json=json.dumps({payload.classification: 1.0}),
            confidence=1.0,
            temperature=1.0,
            is_ood=False,
            ood_json=json.dumps({}),
            user_override_class=payload.classification,
            is_user_override=True,
            override_by_user_id=principal.user_id,
            override_note=payload.note,
            model_name="user_override",
            model_version="manual",
            input_sha256=version.sha256 or "",
            schema_version=INTELLIGENCE_SCHEMA_VERSION,
            created_at=now,
            updated_at=now,
        )
        db.add(row)
    else:
        row.user_override_class = payload.classification
        row.is_user_override = True
        row.override_by_user_id = principal.user_id
        row.override_note = payload.note
        row.updated_at = now

    record_audit_event(
        db,
        org_id=principal.org_id,
        actor_user_id=principal.user_id,
        action="asset.classification_overridden",
        resource_type="asset_version",
        resource_id=version.id,
        metadata={
            "asset_id": asset.id,
            "classification": payload.classification,
            "predicted_class": row.predicted_class,
        },
    )
    db.commit()
    db.refresh(row)
    return _to_classification_out(row)

"""Org-scoped Rigging, Eligibility Gate, Shadow Rollout, and Opt-In Consent endpoints (M8)."""

from __future__ import annotations

import hashlib
import json
import posixpath
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.config import get_settings
from api.db import get_db, new_id, utcnow
from api.errors import ProblemHTTPException
from api.modules.analysis.models import AssetAnalysis, AssetClassification, AssetLandmarks
from api.modules.analysis.router import _resolve_org_asset_and_version
from api.modules.assets.models import AssetStatus
from api.modules.assets.router import TaskDispatcher, get_task_dispatcher
from api.modules.auth.dependencies import CurrentPrincipal, require_role
from api.modules.auth.models import OrgRole, User
from api.modules.jobs.admin_router import _require_platform_admin
from api.modules.jobs.audit import record_audit_event, record_usage_event
from api.modules.jobs.pubsub import JobEventBroker, get_job_event_broker
from api.modules.jobs.service import create_job
from api.modules.rigs.eligibility import evaluate_rig_eligibility
from api.modules.rigs.models import (
    RigCorrectionQueueItem,
    RigRecord,
    RigShadowRun,
    RigVersionRecord,
    UserConsent,
)
from api.modules.rigs.schemas import (
    ConsentOut,
    ConsentUpdateRequest,
    CreateRigRequest,
    CreateRigResponse,
    EligibilityReasonOut,
    RevertRigRequest,
    ReweightRigRequest,
    RigCorrectionQueueOut,
    RigDeformationRequest,
    RigEligibilityOut,
    RigExportRequest,
    RigJobTriggerResponse,
    RigOut,
    RigRolloutStatusOut,
    RigRolloutUpdateRequest,
    RigValidationOut,
    RigVersionListResponse,
    RigVersionOut,
    ShadowPromotionSummary,
    UpdateRigRequest,
)
from api.modules.rigs.service import (
    canonicalize_rig_payload,
    diff_rig_versions_json,
    evaluate_shadow_promotion,
    get_or_init_rollout_config,
    maybe_capture_correction_to_qa_queue,
    set_user_consent,
    update_rollout_mode,
)
from rigcore.validators import validate_rig

router = APIRouter(tags=["rigs"])

_require_viewer = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR, OrgRole.VIEWER)
_require_editor = require_role(OrgRole.OWNER, OrgRole.ADMIN, OrgRole.EDITOR)
_require_admin_role = require_role(OrgRole.OWNER, OrgRole.ADMIN)


def _eligibility_to_out(res: Any) -> RigEligibilityOut:
    data = res.to_dict()
    return RigEligibilityOut(
        eligible=bool(data["eligible"]),
        repairable=bool(data["repairable"]),
        status=data["status"],
        effective_class=data["effective_class"],
        class_confidence=data["class_confidence"],
        is_ood=bool(data["is_ood"]),
        readiness_score=data["readiness_score"],
        readiness_grade=data["readiness_grade"],
        pose=data["pose"],
        pose_confidence=data["pose_confidence"],
        reasons=[EligibilityReasonOut(**r) for r in data["reasons"]],
        warnings=[EligibilityReasonOut(**w) for w in data["warnings"]],
    )


def _evaluate_version_eligibility(
    db: Session,
    *,
    org_id: str,
    asset_version_id: str,
    allow_repairable: bool = False,
    allow_non_canonical_pose: bool = False,
) -> RigEligibilityOut:
    settings = get_settings()
    classification = db.scalar(
        select(AssetClassification).where(
            AssetClassification.org_id == org_id,
            AssetClassification.asset_version_id == asset_version_id,
        )
    )
    analysis = db.scalar(
        select(AssetAnalysis)
        .where(
            AssetAnalysis.org_id == org_id,
            AssetAnalysis.asset_version_id == asset_version_id,
        )
        .order_by(AssetAnalysis.updated_at.desc())
        .limit(1)
    )
    landmarks = db.scalar(
        select(AssetLandmarks).where(
            AssetLandmarks.org_id == org_id,
            AssetLandmarks.asset_version_id == asset_version_id,
        )
    )
    res = evaluate_rig_eligibility(
        classification=classification,
        analysis=analysis,
        landmarks=landmarks,
        min_humanoid_conf=settings.rig_eligibility_min_humanoid_conf,
        min_readiness_score=settings.rig_eligibility_min_readiness_score,
        min_repairable_score=settings.rig_eligibility_min_repairable_score,
        allow_repairable=allow_repairable,
        allow_non_canonical_pose=allow_non_canonical_pose,
    )
    return _eligibility_to_out(res)


def _resolve_org_rig(db: Session, *, org_id: str, rig_id: str) -> RigRecord:
    row = db.scalar(
        select(RigRecord).where(
            RigRecord.id == rig_id,
            RigRecord.org_id == org_id,
        )
    )
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rig not found.")
    return row


def _to_rig_out(db: Session, row: RigRecord) -> RigOut:
    rig_data: dict[str, Any] | None = None
    if row.active_version_id is not None:
        ver = db.scalar(
            select(RigVersionRecord).where(
                RigVersionRecord.id == row.active_version_id,
                RigVersionRecord.org_id == row.org_id,
            )
        )
        if ver is not None:
            rig_data = json.loads(ver.canonical_rig_json)

    return RigOut(
        id=row.id,
        org_id=row.org_id,
        asset_id=row.asset_id,
        asset_version_id=row.asset_version_id,
        template=row.template,
        status=row.status,
        active_version_id=row.active_version_id,
        active_version_number=row.active_version_number,
        served_path=row.served_path,
        rollout_mode=row.rollout_mode,
        eligibility=json.loads(row.eligibility_json),
        validation_passed=row.validation_passed,
        validation=json.loads(row.validation_json),
        deformation=json.loads(row.deformation_json),
        export_refs=json.loads(row.export_refs_json),
        rig_data=rig_data,
        created_by=row.created_by,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_consent_out(row: UserConsent) -> ConsentOut:
    return ConsentOut(
        id=row.id,
        org_id=row.org_id,
        user_id=row.user_id,
        scope=row.scope,
        granted=row.granted,
        policy_version=row.policy_version,
        granted_at=row.granted_at,
        revoked_at=row.revoked_at,
        updated_at=row.updated_at,
    )


@router.get("/assets/{asset_id}/rig-eligibility", response_model=RigEligibilityOut)
def get_asset_rig_eligibility(
    asset_id: str,
    version_id: str | None = Query(default=None),
    allow_repairable: bool = Query(default=False),
    allow_non_canonical_pose: bool = Query(default=False),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> RigEligibilityOut:
    """Evaluate auto-rig eligibility + structured decline reasons (P3-28)."""
    _asset, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=version_id,
    )
    return _evaluate_version_eligibility(
        db,
        org_id=principal.org_id,
        asset_version_id=version.id,
        allow_repairable=allow_repairable,
        allow_non_canonical_pose=allow_non_canonical_pose,
    )


@router.post(
    "/assets/{asset_id}/rigs",
    response_model=CreateRigResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_asset_rig(
    asset_id: str,
    payload: CreateRigRequest | None = None,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> CreateRigResponse:
    """Run eligibility gate and enqueue async auto-rig job (PRD Section 8, P3-27, P3-28)."""
    req = payload or CreateRigRequest()
    asset, version = _resolve_org_asset_and_version(
        db,
        org_id=principal.org_id,
        asset_id=asset_id,
        version_id=req.version_id,
    )
    if version.status != AssetStatus.READY.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Asset version is '{version.status}' and cannot be rigged yet.",
        )

    eligibility = _evaluate_version_eligibility(
        db,
        org_id=principal.org_id,
        asset_version_id=version.id,
        allow_repairable=req.allow_repairable,
        allow_non_canonical_pose=req.allow_non_canonical_pose,
    )
    if not eligibility.eligible:
        raise ProblemHTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            title="Asset Ineligible for Auto-Rigging",
            detail="; ".join(r.message for r in eligibility.reasons),
            type_uri="urn:ai3d:problem:rig-ineligible",
            extensions={"eligibility": eligibility.model_dump(mode="json")},
        )

    settings = get_settings()
    rollout = get_or_init_rollout_config(db, settings)

    base_dir = posixpath.dirname(version.storage_key)
    canonical_npz_key = f"{base_dir}/canonical.npz"
    canonical_json_key = f"{base_dir}/canonical.json"

    input_refs = {
        "asset_id": asset.id,
        "asset_version_id": version.id,
        "template": req.template,
        "rollout_mode": rollout.mode,
        "canonical_npz_key": canonical_npz_key,
        "canonical_json_key": canonical_json_key,
    }
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type="auto_rig",
        input_refs=input_refs,
        idempotency_key=idempotency_key,
        pipeline_version="0.1.0",
        model_version=rollout.active_model_version,
        broker=broker,
    )

    if created:
        now = utcnow()
        rig_id = new_id()
        served_path = "model" if rollout.mode == "model" else "classical"
        rig = RigRecord(
            id=rig_id,
            org_id=principal.org_id,
            asset_id=asset.id,
            asset_version_id=version.id,
            template=req.template,
            status="queued",
            active_version_id=None,
            active_version_number=0,
            served_path=served_path,
            rollout_mode=rollout.mode,
            eligibility_json=json.dumps(eligibility.model_dump(mode="json"), sort_keys=True),
            validation_passed=True,
            validation_json="{}",
            deformation_json="{}",
            export_refs_json="{}",
            created_by=principal.user_id,
            created_at=now,
            updated_at=now,
        )
        db.add(rig)
        job.output_refs_json = json.dumps({"rig_id": rig.id})
        task_id = dispatcher.dispatch(
            "gpu_worker.tasks.rigging.auto_rig_asset",
            kwargs={"job_id": job.id, "rig_id": rig.id, **input_refs},
            queue="gpu",
        )
        job.celery_task_id = task_id
        record_audit_event(
            db,
            org_id=principal.org_id,
            actor_user_id=principal.user_id,
            action="rig.auto_rig_requested",
            resource_type="rig",
            resource_id=rig.id,
            metadata={"job_id": job.id, "template": req.template, "rollout_mode": rollout.mode},
        )
        record_usage_event(
            db,
            org_id=principal.org_id,
            metric="rig_requested",
            quantity=1,
            resource_id=rig.id,
            metadata={"asset_id": asset.id, "job_id": job.id},
        )
        db.commit()
        db.refresh(rig)
    else:
        refs = json.loads(job.output_refs_json)
        existing_rig_id = str(refs.get("rig_id", ""))
        rig = _resolve_org_rig(db, org_id=principal.org_id, rig_id=existing_rig_id)

    return CreateRigResponse(
        rig_id=rig.id,
        job_id=job.id,
        status=rig.status,
        template=rig.template,
        rollout_mode=rig.rollout_mode,
        eligibility=eligibility,
    )


@router.get("/consents", response_model=list[ConsentOut])
def list_my_consents(
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> list[ConsentOut]:
    """List opt-in consents for the current user within the active org (P3-29)."""
    rows = list(
        db.scalars(
            select(UserConsent)
            .where(
                UserConsent.org_id == principal.org_id,
                UserConsent.user_id == principal.user_id,
            )
            .order_by(UserConsent.scope.asc())
        ).all()
    )
    return [_to_consent_out(row) for row in rows]


@router.put("/consents", response_model=ConsentOut)
def update_my_consent(
    payload: ConsentUpdateRequest,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> ConsentOut:
    """Grant or revoke opt-in consent (revoking immediately removes pending QA items) (P3-29)."""
    row = set_user_consent(
        db,
        org_id=principal.org_id,
        user_id=principal.user_id,
        scope=payload.scope,
        granted=payload.granted,
        policy_version=payload.policy_version,
        actor_user_id=principal.user_id,
    )
    return _to_consent_out(row)


@router.get("/rigs/qa-queue", response_model=list[RigCorrectionQueueOut])
def list_rig_correction_qa_queue(
    limit: int = Query(default=50, ge=1, le=200),
    principal: CurrentPrincipal = Depends(_require_admin_role),
    db: Session = Depends(get_db),
) -> list[RigCorrectionQueueOut]:
    """Org-scoped QA queue containing ONLY consented, non-revoked user corrections (P3-29)."""
    stmt = (
        select(RigCorrectionQueueItem)
        .join(UserConsent, RigCorrectionQueueItem.consent_id == UserConsent.id)
        .where(
            RigCorrectionQueueItem.org_id == principal.org_id,
            RigCorrectionQueueItem.status != "revoked",
            UserConsent.granted.is_(True),
            UserConsent.revoked_at.is_(None),
        )
        .order_by(RigCorrectionQueueItem.created_at.desc())
        .limit(limit)
    )
    rows = list(db.scalars(stmt).all())
    return [
        RigCorrectionQueueOut(
            id=row.id,
            org_id=row.org_id,
            rig_id=row.rig_id,
            from_version_id=row.from_version_id,
            to_version_id=row.to_version_id,
            user_id=row.user_id,
            consent_id=row.consent_id,
            diff=json.loads(row.diff_json),
            status=row.status,
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.get("/admin/rig-rollout", response_model=RigRolloutStatusOut)
def get_admin_rig_rollout(
    _admin: User = Depends(_require_platform_admin),
    db: Session = Depends(get_db),
) -> RigRolloutStatusOut:
    """Internal admin: inspect global shadow-mode metrics and promotion readiness (P3-27)."""
    config = get_or_init_rollout_config(db, get_settings())
    runs = list(
        db.scalars(
            select(RigShadowRun).order_by(RigShadowRun.created_at.desc()).limit(200)
        ).all()
    )
    summary = evaluate_shadow_promotion(runs)
    mode_val = config.mode if config.mode in {"classical", "shadow", "model"} else "shadow"
    return RigRolloutStatusOut(
        mode=mode_val,  # type: ignore[arg-type]
        active_model_version=config.active_model_version,
        rollback_reason=config.rollback_reason,
        updated_by=config.updated_by,
        updated_at=config.updated_at,
        promotion_summary=ShadowPromotionSummary(**summary),
    )


@router.put("/admin/rig-rollout", response_model=RigRolloutStatusOut)
def update_admin_rig_rollout(
    payload: RigRolloutUpdateRequest,
    admin: User = Depends(_require_platform_admin),
    db: Session = Depends(get_db),
) -> RigRolloutStatusOut:
    """Internal admin: promote model on shadow evidence or execute instant rollback (P3-27)."""
    runs = list(
        db.scalars(
            select(RigShadowRun).order_by(RigShadowRun.created_at.desc()).limit(200)
        ).all()
    )
    summary = evaluate_shadow_promotion(runs)
    if payload.mode == "model" and not payload.force and not bool(summary["can_promote"]):
        raise ProblemHTTPException(
            status_code=status.HTTP_409_CONFLICT,
            title="Shadow Promotion Gate Not Satisfied",
            detail="; ".join(summary["reasons"]),
            type_uri="urn:ai3d:problem:shadow-promotion-blocked",
            extensions={"promotion_summary": summary},
        )

    config = update_rollout_mode(
        db,
        settings=get_settings(),
        mode=payload.mode,
        active_model_version=payload.active_model_version,
        rollback_reason=payload.rollback_reason,
        actor_user_id=admin.id,
    )
    return RigRolloutStatusOut(
        mode=payload.mode,
        active_model_version=config.active_model_version,
        rollback_reason=config.rollback_reason,
        updated_by=config.updated_by,
        updated_at=config.updated_at,
        promotion_summary=ShadowPromotionSummary(**summary),
    )


@router.get("/rigs/{rig_id}", response_model=RigOut)
def get_rig(
    rig_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> RigOut:
    """Fetch an org-scoped rig record with its active canonical JSON snapshot."""
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    return _to_rig_out(db, row)


@router.patch("/rigs/{rig_id}", response_model=RigOut)
def patch_rig(
    rig_id: str,
    payload: UpdateRigRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
) -> RigOut:
    """Update rig joints/hierarchy, validate, version, and capture opt-in correction."""
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)

    try:
        validated_rig, canonical_json, content_sha256 = canonicalize_rig_payload(payload.rig)
    except ValidationError as exc:
        raise ProblemHTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            title="Invalid Rig Payload",
            detail=str(exc),
            type_uri="urn:ai3d:problem:invalid-rig-payload",
        ) from exc

    val_report = validate_rig(validated_rig)
    prev_version_id = row.active_version_id
    prev_json = "{}"
    if prev_version_id is not None:
        prev_ver = db.scalar(
            select(RigVersionRecord).where(
                RigVersionRecord.id == prev_version_id,
                RigVersionRecord.org_id == principal.org_id,
            )
        )
        if prev_ver is not None:
            prev_json = prev_ver.canonical_rig_json

    next_version_number = row.active_version_number + 1
    now = utcnow()
    new_version = RigVersionRecord(
        id=new_id(),
        org_id=principal.org_id,
        rig_id=row.id,
        version_number=next_version_number,
        canonical_rig_json=canonical_json,
        content_sha256=content_sha256,
        source="user_edit",
        note=payload.note,
        reverted_from_version_id=None,
        created_by=principal.user_id,
        created_at=now,
    )
    db.add(new_version)
    db.flush()

    row.active_version_id = new_version.id
    row.active_version_number = next_version_number
    row.validation_passed = val_report.passed
    row.validation_json = json.dumps(val_report.to_dict(), sort_keys=True)
    row.status = "ready" if val_report.passed else "needs_review"
    row.updated_at = now

    if prev_version_id is not None:
        diff_dict = diff_rig_versions_json(prev_json, canonical_json)
        maybe_capture_correction_to_qa_queue(
            db,
            org_id=principal.org_id,
            rig_id=row.id,
            from_version_id=prev_version_id,
            to_version_id=new_version.id,
            user_id=principal.user_id,
            diff_dict=diff_dict,
        )

    record_audit_event(
        db,
        org_id=principal.org_id,
        actor_user_id=principal.user_id,
        action="rig.updated",
        resource_type="rig",
        resource_id=row.id,
        metadata={
            "version_number": next_version_number,
            "validation_passed": val_report.passed,
        },
    )
    db.commit()
    db.refresh(row)
    return _to_rig_out(db, row)


@router.post(
    "/rigs/{rig_id}:reweight",
    response_model=RigJobTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_rig_reweight(
    rig_id: str,
    payload: ReweightRigRequest | None = None,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> RigJobTriggerResponse:
    """Enqueue async skin-weight re-solve after rig edits."""
    req = payload or ReweightRigRequest()
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    input_refs = {
        "rig_id": row.id,
        "asset_version_id": row.asset_version_id,
        "rig_version_id": row.active_version_id,
        "smooth_iterations": req.smooth_iterations,
        "mirror_direction": req.mirror_direction,
    }
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type="rig_reweight",
        input_refs=input_refs,
        idempotency_key=idempotency_key,
        pipeline_version="0.1.0",
        broker=broker,
    )
    if created:
        job.celery_task_id = dispatcher.dispatch(
            "gpu_worker.tasks.rigging.reweight_rig",
            kwargs={"job_id": job.id, **input_refs},
            queue="gpu",
        )
        db.commit()
        db.refresh(job)
    return RigJobTriggerResponse(rig_id=row.id, job_id=job.id, status=job.state)


@router.get("/rigs/{rig_id}/versions", response_model=RigVersionListResponse)
def list_rig_versions(
    rig_id: str,
    cursor: int | None = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> RigVersionListResponse:
    """List rig versions in descending order with keyset cursor pagination."""
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    stmt = select(RigVersionRecord).where(
        RigVersionRecord.rig_id == row.id,
        RigVersionRecord.org_id == principal.org_id,
    )
    if cursor is not None:
        stmt = stmt.where(RigVersionRecord.version_number < cursor)
    version_rows = list(
        db.scalars(
            stmt.order_by(RigVersionRecord.version_number.desc()).limit(limit + 1)
        ).all()
    )
    has_more = len(version_rows) > limit
    page = version_rows[:limit]
    next_cursor = page[-1].version_number if has_more and page else None
    return RigVersionListResponse(
        items=[
            RigVersionOut(
                id=v.id,
                rig_id=v.rig_id,
                version_number=v.version_number,
                content_sha256=v.content_sha256,
                source=v.source,
                note=v.note,
                reverted_from_version_id=v.reverted_from_version_id,
                created_by=v.created_by,
                created_at=v.created_at,
            )
            for v in page
        ],
        next_cursor=next_cursor,
        has_more=has_more,
    )


@router.post("/rigs/{rig_id}:revert", response_model=RigOut)
def revert_rig_version(
    rig_id: str,
    payload: RevertRigRequest,
    principal: CurrentPrincipal = Depends(_require_editor),
    db: Session = Depends(get_db),
) -> RigOut:
    """Revert a rig to an earlier version with byte-identical canonical JSON + SHA-256."""
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    if payload.target_version_id is None and payload.target_version_number is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either target_version_id or target_version_number.",
        )

    stmt = select(RigVersionRecord).where(
        RigVersionRecord.rig_id == row.id,
        RigVersionRecord.org_id == principal.org_id,
    )
    if payload.target_version_id is not None:
        stmt = stmt.where(RigVersionRecord.id == payload.target_version_id)
    else:
        stmt = stmt.where(RigVersionRecord.version_number == payload.target_version_number)

    target = db.scalar(stmt)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rig version not found.")

    computed_sha = hashlib.sha256(target.canonical_rig_json.encode("utf-8")).hexdigest()
    if computed_sha != target.content_sha256:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Stored version integrity checksum mismatch.",
        )

    next_number = row.active_version_number + 1
    now = utcnow()
    reverted = RigVersionRecord(
        id=new_id(),
        org_id=principal.org_id,
        rig_id=row.id,
        version_number=next_number,
        canonical_rig_json=target.canonical_rig_json,
        content_sha256=target.content_sha256,
        source="revert",
        note=payload.note,
        reverted_from_version_id=target.id,
        created_by=principal.user_id,
        created_at=now,
    )
    db.add(reverted)
    db.flush()

    rig_model, _, _ = canonicalize_rig_payload(json.loads(target.canonical_rig_json))
    val_report = validate_rig(rig_model)

    row.active_version_id = reverted.id
    row.active_version_number = next_number
    row.validation_passed = val_report.passed
    row.validation_json = json.dumps(val_report.to_dict(), sort_keys=True)
    row.updated_at = now

    record_audit_event(
        db,
        org_id=principal.org_id,
        actor_user_id=principal.user_id,
        action="rig.reverted",
        resource_type="rig",
        resource_id=row.id,
        metadata={
            "target_version_id": target.id,
            "target_version_number": target.version_number,
            "new_version_number": next_number,
            "content_sha256": target.content_sha256,
        },
    )
    db.commit()
    db.refresh(row)
    return _to_rig_out(db, row)


@router.get("/rigs/{rig_id}/validation", response_model=RigValidationOut)
def get_rig_validation(
    rig_id: str,
    principal: CurrentPrincipal = Depends(_require_viewer),
    db: Session = Depends(get_db),
) -> RigValidationOut:
    """Return latest validator check report for an org-scoped rig."""
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    return RigValidationOut(
        rig_id=row.id,
        version_number=row.active_version_number,
        passed=row.validation_passed,
        validation=json.loads(row.validation_json),
    )


@router.post(
    "/rigs/{rig_id}/deformation-tests",
    response_model=RigJobTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_rig_deformation_tests(
    rig_id: str,
    payload: RigDeformationRequest | None = None,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> RigJobTriggerResponse:
    """Enqueue 12/16-pose deformation test suite on GPU worker."""
    req = payload or RigDeformationRequest()
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    input_refs = {
        "rig_id": row.id,
        "asset_version_id": row.asset_version_id,
        "rig_version_id": row.active_version_id,
        "pose_suite": req.pose_suite,
    }
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type="rig_deformation_test",
        input_refs=input_refs,
        idempotency_key=idempotency_key,
        pipeline_version="0.1.0",
        broker=broker,
    )
    if created:
        job.celery_task_id = dispatcher.dispatch(
            "gpu_worker.tasks.rigging.run_rig_deformation_tests",
            kwargs={"job_id": job.id, **input_refs},
            queue="gpu",
        )
        db.commit()
        db.refresh(job)
    return RigJobTriggerResponse(rig_id=row.id, job_id=job.id, status=job.state)


@router.post(
    "/rigs/{rig_id}:export",
    response_model=RigJobTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_rig_export(
    rig_id: str,
    payload: RigExportRequest | None = None,
    principal: CurrentPrincipal = Depends(_require_editor),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    broker: JobEventBroker = Depends(get_job_event_broker),
    dispatcher: TaskDispatcher = Depends(get_task_dispatcher),
) -> RigJobTriggerResponse:
    """Block invalid rigs and enqueue validated engine export (Blender/Unity/Unreal)."""
    req = payload or RigExportRequest()
    row = _resolve_org_rig(db, org_id=principal.org_id, rig_id=rig_id)
    if not row.validation_passed:
        raise ProblemHTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            title="Rig Validation Blocked Export",
            detail="100% of delivered rigs must pass validators before export.",
            type_uri="urn:ai3d:problem:rig-validation-blocked",
            extensions={"validation": json.loads(row.validation_json)},
        )

    input_refs = {
        "rig_id": row.id,
        "asset_version_id": row.asset_version_id,
        "rig_version_id": row.active_version_id,
        "target": req.target,
    }
    job, created = create_job(
        db,
        org_id=principal.org_id,
        created_by=principal.user_id,
        job_type="rig_export",
        input_refs=input_refs,
        idempotency_key=idempotency_key,
        pipeline_version="0.1.0",
        broker=broker,
    )
    if created:
        job.celery_task_id = dispatcher.dispatch(
            "gpu_worker.tasks.rigging.export_rig_asset",
            kwargs={"job_id": job.id, **input_refs},
            queue="gpu",
        )
        db.commit()
        db.refresh(job)
    return RigJobTriggerResponse(rig_id=row.id, job_id=job.id, status=job.state)

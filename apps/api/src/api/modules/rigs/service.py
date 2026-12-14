"""Domain services for rig canonicalization, shadow promotion, and consent gating (M8)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.config import Settings
from api.db import new_id, utcnow
from api.modules.jobs.audit import record_audit_event
from api.modules.rigs.models import (
    RigCorrectionQueueItem,
    RigRolloutConfig,
    RigShadowRun,
    UserConsent,
)
from rigcore.hierarchy import wrap_angle_deg
from rigcore.schema import Rig

CORRECTION_CAPTURE_SCOPE = "rig_correction_capture"


def canonicalize_rig_payload(payload: dict[str, Any]) -> tuple[Rig, str, str]:
    """Validate payload against rigcore.schema.Rig and return (Rig, canonical_json, sha256)."""
    rig = Rig.model_validate(payload)
    canonical_json = json.dumps(rig.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return rig, canonical_json, digest


def diff_rig_versions_json(from_json: str, to_json: str) -> dict[str, Any]:
    """Compute a deterministic bone-level diff between two canonical Rig JSON snapshots."""
    from_data = json.loads(from_json)
    to_data = json.loads(to_json)
    from_bones = {b["name"]: b for b in from_data.get("bones", [])}
    to_bones = {b["name"]: b for b in to_data.get("bones", [])}

    moved_bones: list[dict[str, Any]] = []
    roll_changed_bones: list[dict[str, Any]] = []
    reparented_bones: list[dict[str, Any]] = []

    for name, b_to in to_bones.items():
        b_from = from_bones.get(name)
        if b_from is None:
            continue
        h_disp = sum(
            (float(a) - float(b)) ** 2 for a, b in zip(b_from["head"], b_to["head"], strict=True)
        ) ** 0.5
        t_disp = sum(
            (float(a) - float(b)) ** 2 for a, b in zip(b_from["tail"], b_to["tail"], strict=True)
        ) ** 0.5
        disp = max(h_disp, t_disp)
        if disp > 1e-5:
            moved_bones.append({"bone_name": name, "displacement": round(disp, 6)})

        raw_roll_delta = float(b_to.get("roll_deg", 0.0)) - float(b_from.get("roll_deg", 0.0))
        roll_delta = wrap_angle_deg(raw_roll_delta)
        if abs(roll_delta) > 1e-4:
            roll_changed_bones.append({"bone_name": name, "delta_deg": round(roll_delta, 4)})

        if b_from.get("parent") != b_to.get("parent"):
            reparented_bones.append(
                {
                    "bone_name": name,
                    "from_parent": b_from.get("parent"),
                    "to_parent": b_to.get("parent"),
                }
            )

    return {
        "moved_bones": moved_bones,
        "roll_changed_bones": roll_changed_bones,
        "reparented_bones": reparented_bones,
    }


def evaluate_shadow_promotion(
    runs: list[RigShadowRun],
    *,
    min_samples: int = 5,
) -> dict[str, Any]:
    """Check PRD M8 evidence gate before promoting model path over classical baseline."""
    n = len(runs)
    if n == 0:
        return {
            "sample_count": 0,
            "min_samples_required": min_samples,
            "classical_validator_pass_rate": 0.0,
            "model_validator_pass_rate": 0.0,
            "classical_mean_deform_error": 0.0,
            "model_mean_deform_error": 0.0,
            "can_promote": False,
            "reasons": [f"Need at least {min_samples} shadow comparison runs (found 0)."],
        }

    cls_val_rate = sum(1 for r in runs if r.classical_validator_passed) / n
    mdl_val_rate = sum(1 for r in runs if r.model_validator_passed) / n
    cls_err = sum(float(r.classical_deform_error) for r in runs) / n
    mdl_err = sum(float(r.model_deform_error) for r in runs) / n

    reasons: list[str] = []
    if n < min_samples:
        reasons.append(f"Shadow sample count {n} is below minimum required {min_samples}.")
    if mdl_val_rate < cls_val_rate:
        reasons.append(
            f"Model validator pass rate ({mdl_val_rate:.3f}) is below "
            f"classical ({cls_val_rate:.3f})."
        )
    if mdl_err >= cls_err:
        reasons.append(
            f"Model mean deformation error ({mdl_err:.5f}) does not beat classical ({cls_err:.5f})."
        )

    return {
        "sample_count": n,
        "min_samples_required": min_samples,
        "classical_validator_pass_rate": cls_val_rate,
        "model_validator_pass_rate": mdl_val_rate,
        "classical_mean_deform_error": cls_err,
        "model_mean_deform_error": mdl_err,
        "can_promote": len(reasons) == 0,
        "reasons": reasons,
    }


def has_active_consent(
    db: Session,
    *,
    org_id: str,
    user_id: str,
    scope: str = CORRECTION_CAPTURE_SCOPE,
) -> UserConsent | None:
    """Return active UserConsent only when granted=True and not revoked."""
    return db.scalar(
        select(UserConsent).where(
            UserConsent.org_id == org_id,
            UserConsent.user_id == user_id,
            UserConsent.scope == scope,
            UserConsent.granted.is_(True),
            UserConsent.revoked_at.is_(None),
        )
    )


def set_user_consent(
    db: Session,
    *,
    org_id: str,
    user_id: str,
    scope: str,
    granted: bool,
    policy_version: str,
    actor_user_id: str,
) -> UserConsent:
    """Create or update opt-in consent and immediately revoke pending QA items on withdrawal."""
    now = utcnow()
    row = db.scalar(
        select(UserConsent).where(
            UserConsent.org_id == org_id,
            UserConsent.user_id == user_id,
            UserConsent.scope == scope,
        )
    )
    if row is None:
        row = UserConsent(
            id=new_id(),
            org_id=org_id,
            user_id=user_id,
            scope=scope,
            granted=granted,
            policy_version=policy_version,
            granted_at=now if granted else None,
            revoked_at=None if granted else now,
            updated_at=now,
        )
        db.add(row)
        db.flush()
    else:
        row.granted = granted
        row.policy_version = policy_version
        row.updated_at = now
        if granted:
            row.granted_at = now
            row.revoked_at = None
        else:
            row.revoked_at = now

    if not granted:
        pending_items = list(
            db.scalars(
                select(RigCorrectionQueueItem).where(
                    RigCorrectionQueueItem.org_id == org_id,
                    RigCorrectionQueueItem.user_id == user_id,
                    RigCorrectionQueueItem.status != "revoked",
                )
            ).all()
        )
        for item in pending_items:
            item.status = "revoked"

    record_audit_event(
        db,
        org_id=org_id,
        actor_user_id=actor_user_id,
        action="consent.updated",
        resource_type="consent",
        resource_id=row.id,
        metadata={"scope": scope, "granted": granted, "policy_version": policy_version},
    )
    db.commit()
    db.refresh(row)
    return row


def maybe_capture_correction_to_qa_queue(
    db: Session,
    *,
    org_id: str,
    rig_id: str,
    from_version_id: str,
    to_version_id: str,
    user_id: str,
    diff_dict: dict[str, Any],
) -> RigCorrectionQueueItem | None:
    """Capture a rig edit into QA queue ONLY if explicit opt-in consent is active (P3-29)."""
    consent = has_active_consent(
        db,
        org_id=org_id,
        user_id=user_id,
        scope=CORRECTION_CAPTURE_SCOPE,
    )
    if consent is None:
        return None

    item = RigCorrectionQueueItem(
        id=new_id(),
        org_id=org_id,
        rig_id=rig_id,
        from_version_id=from_version_id,
        to_version_id=to_version_id,
        user_id=user_id,
        consent_id=consent.id,
        diff_json=json.dumps(diff_dict, sort_keys=True),
        status="pending_qa",
        created_at=utcnow(),
    )
    db.add(item)
    return item


def get_or_init_rollout_config(db: Session, settings: Settings) -> RigRolloutConfig:
    """Fetch global rollout config row or initialize from runtime Settings."""
    row = db.get(RigRolloutConfig, "global")
    if row is not None:
        return row
    mode = (
        settings.rig_rollout_mode
        if settings.rig_rollout_mode in {"classical", "shadow", "model"}
        else "shadow"
    )
    row = RigRolloutConfig(
        id="global",
        mode=mode,
        active_model_version=None,
        rollback_reason=None,
        updated_by=None,
        updated_at=utcnow(),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def update_rollout_mode(
    db: Session,
    *,
    settings: Settings,
    mode: str,
    active_model_version: str | None,
    rollback_reason: str | None,
    actor_user_id: str,
) -> RigRolloutConfig:
    """Switch global rollout mode (promotion or instant rollback <= 15 min) with audit log."""
    config = get_or_init_rollout_config(db, settings)
    prev_mode = config.mode
    config.mode = mode
    if active_model_version is not None:
        config.active_model_version = active_model_version
    config.rollback_reason = rollback_reason
    config.updated_by = actor_user_id
    config.updated_at = utcnow()
    record_audit_event(
        db,
        org_id=None,
        actor_user_id=actor_user_id,
        action="rig_rollout.updated",
        resource_type="rig_rollout_config",
        resource_id="global",
        metadata={
            "previous_mode": prev_mode,
            "new_mode": mode,
            "active_model_version": config.active_model_version,
            "rollback_reason": rollback_reason,
        },
    )
    db.commit()
    db.refresh(config)
    return config

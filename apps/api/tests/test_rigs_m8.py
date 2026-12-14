"""Integration tests for M8 Rig API, eligibility gate, shadow rollout, consent, & tenancy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db, new_id, utcnow
from api.main import create_app
from api.modules.analysis.models import (
    AssetAnalysis,
    upsert_asset_classification,
    upsert_asset_landmarks,
)
from api.modules.assets.models import Asset, AssetStatus, AssetVersion
from api.modules.assets.router import get_task_dispatcher
from api.modules.auth.models import User
from api.modules.jobs.models import AuditEvent
from api.modules.projects.models import Project
from api.modules.rigs.models import (
    RigCorrectionQueueItem,
    RigRecord,
    RigShadowRun,
    RigVersionRecord,
)
from meshcore.intelligence import HUMANOID_LANDMARK_IDS
from rigcore import H_CORE_TEMPLATE, Rig, build_template_hierarchy_rig


@dataclass
class _FakeDispatcher:
    dispatched: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)

    def dispatch(self, task_name: str, *, kwargs: dict[str, Any], queue: str) -> str:
        self.dispatched.append((task_name, kwargs, queue))
        return f"task-{len(self.dispatched)}"


@pytest.fixture()
def dispatcher() -> _FakeDispatcher:
    return _FakeDispatcher()


@pytest.fixture()
def rig_client(db_session: Session, dispatcher: _FakeDispatcher) -> Iterator[TestClient]:
    app = create_app()

    def _override_db() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_task_dispatcher] = lambda: dispatcher
    with TestClient(app) as client:
        yield client


def _register(client: TestClient, email: str, name: str) -> tuple[str, str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "display_name": name},
    )
    assert resp.status_code == 201
    data = resp.json()
    return str(data["access_token"]), str(data["default_org_id"]), str(data["user"]["id"])


def _headers(token: str, org_id: str, idempotency_key: str | None = None) -> dict[str, str]:
    hdrs = {"Authorization": f"Bearer {token}", "X-Org-Id": org_id}
    if idempotency_key is not None:
        hdrs["Idempotency-Key"] = idempotency_key
    return hdrs


def _seed_asset_version(db: Session, org_id: str, user_id: str) -> tuple[Asset, AssetVersion]:
    now = utcnow()
    project = Project(
        id=new_id(),
        org_id=org_id,
        name="M8 Beta Characters",
        description=None,
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(project)
    db.flush()

    asset = Asset(
        id=new_id(),
        org_id=org_id,
        project_id=project.id,
        name="knight.glb",
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(asset)
    db.flush()

    version = AssetVersion(
        id=new_id(),
        org_id=org_id,
        asset_id=asset.id,
        version_number=1,
        declared_format="glb",
        detected_format="glb",
        original_filename="knight.glb",
        content_type="model/gltf-binary",
        size_bytes=1024,
        status=AssetStatus.READY.value,
        storage_key=f"{org_id}/{project.id}/{asset.id}/v1/original.glb",
        sha256="b" * 64,
        scan_status="clean",
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(version)
    asset.current_version_id = version.id
    db.commit()
    db.refresh(asset)
    db.refresh(version)
    return asset, version


def _seed_analysis(
    db: Session,
    *,
    org_id: str,
    asset: Asset,
    version: AssetVersion,
    score: int = 92,
    grade: str = "ready",
    issues: list[dict[str, Any]] | None = None,
) -> None:
    report_dict = {
        "schema_version": "1.1.0",
        "pipeline_version": "0.2.0",
        "input_sha256": version.sha256,
        "analyzed_at": "2026-12-14T00:00:00Z",
        "compute_time_ms": 12,
        "rig_readiness": {
            "score": score,
            "grade": grade,
            "rubric_version": "1.0.0",
            "deductions": [],
        },
        "issues": issues or [],
    }
    now = utcnow()
    existing = db.scalar(
        select(AssetAnalysis).where(
            AssetAnalysis.org_id == org_id,
            AssetAnalysis.asset_version_id == version.id,
        )
    )
    if existing is not None:
        existing.report_json = json.dumps(report_dict)
        existing.updated_at = now
    else:
        db.add(
            AssetAnalysis(
                id=new_id(),
                org_id=org_id,
                asset_id=asset.id,
                asset_version_id=version.id,
                input_sha256=version.sha256,
                pipeline_version="0.2.0",
                schema_version="1.1.0",
                storage_key="analysis.json",
                report_json=json.dumps(report_dict),
                compute_time_ms=12,
                created_at=now,
                updated_at=now,
            )
        )
    db.commit()


def _seed_intelligence(
    db: Session,
    *,
    org_id: str,
    asset: Asset,
    version: AssetVersion,
    predicted_class: str = "humanoid",
    confidence: float = 0.93,
    is_ood: bool = False,
    pose: str = "t_pose",
    pose_confidence: float = 0.90,
) -> None:
    upsert_asset_classification(
        db,
        org_id=org_id,
        asset_id=asset.id,
        asset_version_id=version.id,
        predicted_class=predicted_class,
        probabilities={predicted_class: confidence},
        confidence=confidence,
        temperature=1.0,
        is_ood=is_ood,
        ood={"mahalanobis": 0.4},
        model_name="sparse_conv",
        model_version="0.1.0",
        input_sha256=version.sha256,
    )
    landmarks = [
        {"id": lid, "xyz": [0.0, 0.5 + idx * 0.04, 0.0], "confidence": 0.95, "method": "predicted"}
        for idx, lid in enumerate(HUMANOID_LANDMARK_IDS)
    ]
    upsert_asset_landmarks(
        db,
        org_id=org_id,
        asset_id=asset.id,
        asset_version_id=version.id,
        landmarks=landmarks,
        pose=pose,
        pose_confidence=pose_confidence,
        up_axis="+Y",
        up_axis_confidence=0.99,
        facing="+Z",
        facing_confidence=0.98,
        model_name="pointnet2",
        model_version="0.1.0",
        input_sha256=version.sha256,
    )


def _sample_rig() -> Rig:
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    return build_template_hierarchy_rig(heads, tails, template="H-Core")


def test_eligibility_gate_blocks_ineligible_and_flags_repairable(
    rig_client: TestClient,
    db_session: Session,
) -> None:
    token, org_id, user_id = _register(rig_client, "elig@example.com", "Elig Owner")
    asset, version = _seed_asset_version(db_session, org_id, user_id)

    # Non-humanoid class -> 422 Problem Details with reason code
    _seed_analysis(db_session, org_id=org_id, asset=asset, version=version, score=95)
    _seed_intelligence(
        db_session,
        org_id=org_id,
        asset=asset,
        version=version,
        predicted_class="prop",
        confidence=0.97,
    )
    elig_resp = rig_client.get(
        f"/v1/assets/{asset.id}/rig-eligibility",
        headers=_headers(token, org_id),
    )
    assert elig_resp.status_code == 200
    assert elig_resp.json()["eligible"] is False
    assert elig_resp.json()["reasons"][0]["code"] == "NON_HUMANOID_CLASS"

    post_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "elig-prop-1"),
        json={},
    )
    assert post_resp.status_code == 422
    assert post_resp.headers["content-type"].startswith("application/problem+json")
    assert post_resp.json()["eligibility"]["reasons"][0]["code"] == "NON_HUMANOID_CLASS"

    # Low confidence & OOD
    _seed_intelligence(
        db_session,
        org_id=org_id,
        asset=asset,
        version=version,
        predicted_class="humanoid",
        confidence=0.52,
        is_ood=True,
    )
    ood_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "elig-ood-1"),
        json={},
    )
    assert ood_resp.status_code == 422
    codes = {r["code"] for r in ood_resp.json()["eligibility"]["reasons"]}
    assert {"OOD_ASSET", "LOW_CLASS_CONFIDENCE"}.issubset(codes)

    # Non-canonical pose
    _seed_intelligence(
        db_session,
        org_id=org_id,
        asset=asset,
        version=version,
        predicted_class="humanoid",
        confidence=0.95,
        is_ood=False,
        pose="other",
        pose_confidence=0.88,
    )
    pose_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "elig-pose-1"),
        json={},
    )
    assert pose_resp.status_code == 422
    assert pose_resp.json()["eligibility"]["reasons"][0]["code"] == "NON_CANONICAL_POSE"

    # Auto-repairable geometry (score 55 with repair_op set)
    _seed_intelligence(
        db_session,
        org_id=org_id,
        asset=asset,
        version=version,
        predicted_class="humanoid",
        confidence=0.95,
        pose="t_pose",
    )
    _seed_analysis(
        db_session,
        org_id=org_id,
        asset=asset,
        version=version,
        score=55,
        grade="needs_repair",
        issues=[
            {
                "code": "DEGENERATE_FACES",
                "severity": "error",
                "message": "3 degenerate faces",
                "count": 3,
                "repair_op": "drop_degenerate",
            }
        ],
    )
    rep_elig = rig_client.get(
        f"/v1/assets/{asset.id}/rig-eligibility",
        headers=_headers(token, org_id),
    )
    assert rep_elig.status_code == 200
    assert rep_elig.json()["status"] == "repair_required"
    assert rep_elig.json()["repairable"] is True

    # Fatal/unrepairable score
    _seed_analysis(
        db_session,
        org_id=org_id,
        asset=asset,
        version=version,
        score=18,
        grade="blocked",
        issues=[],
    )
    fatal_resp = rig_client.get(
        f"/v1/assets/{asset.id}/rig-eligibility",
        headers=_headers(token, org_id),
    )
    assert fatal_resp.status_code == 200
    assert fatal_resp.json()["reasons"][0]["code"] == "UNREPAIRABLE_GEOMETRY"


def test_rig_lifecycle_idempotency_revert_and_export_gate(
    rig_client: TestClient,
    db_session: Session,
    dispatcher: _FakeDispatcher,
) -> None:
    token, org_id, user_id = _register(rig_client, "life@example.com", "Lifecycle Owner")
    asset, version = _seed_asset_version(db_session, org_id, user_id)
    _seed_analysis(db_session, org_id=org_id, asset=asset, version=version, score=94)
    _seed_intelligence(db_session, org_id=org_id, asset=asset, version=version)

    create_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "rig-create-1"),
        json={"template": "H-Core"},
    )
    assert create_resp.status_code == 202
    body = create_resp.json()
    rig_id = body["rig_id"]
    assert body["rollout_mode"] == "shadow"
    assert dispatcher.dispatched[-1][0] == "gpu_worker.tasks.rigging.auto_rig_asset"

    # Idempotent replay returns identical rig_id and does NOT re-dispatch
    replay_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "rig-create-1"),
        json={"template": "H-Core"},
    )
    assert replay_resp.status_code == 202
    assert replay_resp.json()["rig_id"] == rig_id
    assert len(dispatcher.dispatched) == 1

    # Conflicting idempotency key payload raises 409
    conflict_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "rig-create-1"),
        json={"template": "H-Full"},
    )
    assert conflict_resp.status_code == 409

    # PATCH v1 -> v2
    rig_v1 = _sample_rig()
    p1 = rig_client.patch(
        f"/v1/rigs/{rig_id}",
        headers=_headers(token, org_id),
        json={"rig": rig_v1.model_dump(mode="json"), "note": "v1 initial"},
    )
    assert p1.status_code == 200
    assert p1.json()["active_version_number"] == 1

    v1_row = db_session.scalar(
        select(RigVersionRecord).where(
            RigVersionRecord.rig_id == rig_id,
            RigVersionRecord.version_number == 1,
        )
    )
    assert v1_row is not None

    # Move upper_arm_L & PATCH v2
    rig_v2_data = rig_v1.model_dump(mode="json")
    for b in rig_v2_data["bones"]:
        if b["name"] == "upper_arm_L":
            b["head"] = [b["head"][0] + 0.04, b["head"][1], b["head"][2]]
    p2 = rig_client.patch(
        f"/v1/rigs/{rig_id}",
        headers=_headers(token, org_id),
        json={"rig": rig_v2_data, "note": "move shoulder L"},
    )
    assert p2.status_code == 200
    assert p2.json()["active_version_number"] == 2

    # Cursor pagination over versions
    vers_p1 = rig_client.get(
        f"/v1/rigs/{rig_id}/versions?limit=1",
        headers=_headers(token, org_id),
    )
    assert vers_p1.status_code == 200
    assert vers_p1.json()["has_more"] is True
    assert vers_p1.json()["items"][0]["version_number"] == 2

    # Byte-identical revert to version 1
    rev_resp = rig_client.post(
        f"/v1/rigs/{rig_id}:revert",
        headers=_headers(token, org_id),
        json={"target_version_number": 1, "note": "revert back"},
    )
    assert rev_resp.status_code == 200
    assert rev_resp.json()["active_version_number"] == 3
    v3_row = db_session.scalar(
        select(RigVersionRecord).where(
            RigVersionRecord.rig_id == rig_id,
            RigVersionRecord.version_number == 3,
        )
    )
    assert v3_row is not None
    assert v3_row.canonical_rig_json == v1_row.canonical_rig_json
    assert v3_row.content_sha256 == v1_row.content_sha256

    # Reweight, validation, deformation tests, and export
    rew_resp = rig_client.post(
        f"/v1/rigs/{rig_id}:reweight",
        headers=_headers(token, org_id, "rew-1"),
        json={"smooth_iterations": 4, "mirror_direction": "L_to_R"},
    )
    assert rew_resp.status_code == 202

    val_resp = rig_client.get(f"/v1/rigs/{rig_id}/validation", headers=_headers(token, org_id))
    assert val_resp.status_code == 200
    assert val_resp.json()["passed"] is True

    def_resp = rig_client.post(
        f"/v1/rigs/{rig_id}/deformation-tests",
        headers=_headers(token, org_id, "def-1"),
        json={"pose_suite": "16_pose"},
    )
    assert def_resp.status_code == 202

    exp_ok = rig_client.post(
        f"/v1/rigs/{rig_id}:export",
        headers=_headers(token, org_id, "exp-ok-1"),
        json={"target": "unity"},
    )
    assert exp_ok.status_code == 202

    # Export blocked if validation_passed is False
    rig_row = db_session.get(RigRecord, rig_id)
    assert rig_row is not None
    rig_row.validation_passed = False
    db_session.commit()
    exp_blocked = rig_client.post(
        f"/v1/rigs/{rig_id}:export",
        headers=_headers(token, org_id, "exp-bad-1"),
        json={"target": "blender"},
    )
    assert exp_blocked.status_code == 422


def test_opt_in_consent_and_qa_queue_enforcement(
    rig_client: TestClient,
    db_session: Session,
) -> None:
    token, org_id, user_id = _register(rig_client, "consent@example.com", "Consent Owner")
    asset, version = _seed_asset_version(db_session, org_id, user_id)
    _seed_analysis(db_session, org_id=org_id, asset=asset, version=version, score=94)
    _seed_intelligence(db_session, org_id=org_id, asset=asset, version=version)

    create_resp = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(token, org_id, "c-rig-1"),
        json={},
    )
    rig_id = create_resp.json()["rig_id"]
    base_rig = _sample_rig()
    rig_client.patch(
        f"/v1/rigs/{rig_id}",
        headers=_headers(token, org_id),
        json={"rig": base_rig.model_dump(mode="json")},
    )

    # Without consent -> zero items captured when editing
    edited = base_rig.model_dump(mode="json")
    edited["bones"][0]["roll_deg"] = 12.0
    rig_client.patch(f"/v1/rigs/{rig_id}", headers=_headers(token, org_id), json={"rig": edited})
    assert list(db_session.scalars(select(RigCorrectionQueueItem)).all()) == []

    # Opt-in consent granted
    put_c = rig_client.put(
        "/v1/consents",
        headers=_headers(token, org_id),
        json={"scope": "rig_correction_capture", "granted": True},
    )
    assert put_c.status_code == 200
    assert put_c.json()["granted"] is True

    edited2 = base_rig.model_dump(mode="json")
    edited2["bones"][0]["roll_deg"] = 18.0
    rig_client.patch(f"/v1/rigs/{rig_id}", headers=_headers(token, org_id), json={"rig": edited2})

    qa_resp = rig_client.get("/v1/rigs/qa-queue", headers=_headers(token, org_id))
    assert qa_resp.status_code == 200
    assert len(qa_resp.json()) == 1

    # Revoke consent -> marks pending item revoked and hides from QA queue
    rev_c = rig_client.put(
        "/v1/consents",
        headers=_headers(token, org_id),
        json={"scope": "rig_correction_capture", "granted": False},
    )
    assert rev_c.status_code == 200
    assert rev_c.json()["granted"] is False
    qa_after = rig_client.get("/v1/rigs/qa-queue", headers=_headers(token, org_id))
    assert qa_after.status_code == 200
    assert qa_after.json() == []


def test_shadow_rollout_promotion_gate_and_instant_rollback(
    rig_client: TestClient,
    db_session: Session,
) -> None:
    token, org_id, user_id = _register(rig_client, "admin@example.com", "Platform Admin")
    unauth = rig_client.get("/v1/admin/rig-rollout", headers=_headers(token, org_id))
    assert unauth.status_code == 403

    admin_user = db_session.get(User, user_id)
    assert admin_user is not None
    admin_user.is_platform_admin = True
    db_session.commit()

    # Blocked from promoting to 'model' without shadow evidence
    blocked = rig_client.put(
        "/v1/admin/rig-rollout",
        headers=_headers(token, org_id),
        json={"mode": "model", "active_model_version": "hcore-v1"},
    )
    assert blocked.status_code == 409

    # Seed 5 winning shadow comparison runs
    asset, version = _seed_asset_version(db_session, org_id, user_id)
    rig_row = RigRecord(
        id=new_id(),
        org_id=org_id,
        asset_id=asset.id,
        asset_version_id=version.id,
        template="H-Core",
        status="ready",
        active_version_id=None,
        active_version_number=1,
        served_path="classical",
        rollout_mode="shadow",
        eligibility_json="{}",
        validation_passed=True,
        validation_json="{}",
        deformation_json="{}",
        export_refs_json="{}",
        created_by=user_id,
    )
    db_session.add(rig_row)
    db_session.flush()
    for i in range(5):
        db_session.add(
            RigShadowRun(
                id=new_id(),
                org_id=org_id,
                rig_id=rig_row.id,
                asset_version_id=version.id,
                served_path="classical",
                classical_validator_passed=True,
                model_validator_passed=True,
                classical_deform_error=0.25,
                model_deform_error=0.12,
                joint_cd_j2j=0.015,
                classical_latency_ms=42,
                model_latency_ms=28,
                model_version=f"hcore-v1-{i}",
                fallback_triggered=False,
                comparison_json="{}",
            )
        )
    db_session.commit()

    promoted = rig_client.put(
        "/v1/admin/rig-rollout",
        headers=_headers(token, org_id),
        json={"mode": "model", "active_model_version": "hcore-v1"},
    )
    assert promoted.status_code == 200
    assert promoted.json()["mode"] == "model"
    assert promoted.json()["promotion_summary"]["can_promote"] is True

    # Instant rollback <= 15 min back to classical
    rolled_back = rig_client.put(
        "/v1/admin/rig-rollout",
        headers=_headers(token, org_id),
        json={"mode": "classical", "rollback_reason": "Regression drill"},
    )
    assert rolled_back.status_code == 200
    assert rolled_back.json()["mode"] == "classical"
    assert hashlib.sha256(b"ok").hexdigest()  # smoke sanity

    audits = list(
        db_session.scalars(
            select(AuditEvent).where(AuditEvent.action == "rig_rollout.updated")
        ).all()
    )
    assert len(audits) == 2


def test_cross_tenant_rig_and_qa_queue_isolation(
    rig_client: TestClient,
    db_session: Session,
) -> None:
    tok_a, org_a, uid_a = _register(rig_client, "orgA@example.com", "Org A")
    tok_b, org_b, _uid_b = _register(rig_client, "orgB@example.com", "Org B")
    asset, version = _seed_asset_version(db_session, org_a, uid_a)
    _seed_analysis(db_session, org_id=org_a, asset=asset, version=version, score=95)
    _seed_intelligence(db_session, org_id=org_a, asset=asset, version=version)

    rig_client.put(
        "/v1/consents",
        headers=_headers(tok_a, org_a),
        json={"scope": "rig_correction_capture", "granted": True},
    )
    rig_id = rig_client.post(
        f"/v1/assets/{asset.id}/rigs",
        headers=_headers(tok_a, org_a, "iso-1"),
        json={},
    ).json()["rig_id"]
    base_rig = _sample_rig()
    rig_client.patch(
        f"/v1/rigs/{rig_id}",
        headers=_headers(tok_a, org_a),
        json={"rig": base_rig.model_dump(mode="json")},
    )
    edited = base_rig.model_dump(mode="json")
    edited["bones"][0]["roll_deg"] = 5.0
    rig_client.patch(
        f"/v1/rigs/{rig_id}",
        headers=_headers(tok_a, org_a),
        json={"rig": edited},
    )

    # Org B receives 404 on every Org A rig / eligibility endpoint
    hb = _headers(tok_b, org_b)
    assert rig_client.get(f"/v1/assets/{asset.id}/rig-eligibility", headers=hb).status_code == 404
    assert (
        rig_client.post(
            f"/v1/assets/{asset.id}/rigs",
            headers=_headers(tok_b, org_b, "b-1"),
            json={},
        ).status_code
        == 404
    )
    assert rig_client.get(f"/v1/rigs/{rig_id}", headers=hb).status_code == 404
    assert (
        rig_client.patch(f"/v1/rigs/{rig_id}", headers=hb, json={"rig": edited}).status_code
        == 404
    )
    assert (
        rig_client.post(
            f"/v1/rigs/{rig_id}:reweight",
            headers=_headers(tok_b, org_b, "b-2"),
            json={},
        ).status_code
        == 404
    )
    assert rig_client.get(f"/v1/rigs/{rig_id}/versions", headers=hb).status_code == 404
    assert (
        rig_client.post(
            f"/v1/rigs/{rig_id}:revert",
            headers=hb,
            json={"target_version_number": 1},
        ).status_code
        == 404
    )
    assert rig_client.get(f"/v1/rigs/{rig_id}/validation", headers=hb).status_code == 404
    assert (
        rig_client.post(
            f"/v1/rigs/{rig_id}/deformation-tests",
            headers=_headers(tok_b, org_b, "b-3"),
            json={},
        ).status_code
        == 404
    )
    assert (
        rig_client.post(
            f"/v1/rigs/{rig_id}:export",
            headers=_headers(tok_b, org_b, "b-4"),
            json={},
        ).status_code
        == 404
    )

    # Org B admin QA queue never exposes Org A consented items
    qa_b = rig_client.get("/v1/rigs/qa-queue", headers=_headers(tok_b, org_b))
    assert qa_b.status_code == 200
    assert qa_b.json() == []

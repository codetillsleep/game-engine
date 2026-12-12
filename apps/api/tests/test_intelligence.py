"""Integration tests for GET /landmarks, GET/PUT /classification, RBAC, and tenancy."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db, new_id, utcnow
from api.main import create_app
from api.modules.analysis.models import upsert_asset_classification, upsert_asset_landmarks
from api.modules.assets.models import Asset, AssetStatus, AssetVersion
from api.modules.assets.router import get_task_dispatcher
from api.modules.auth.models import OrgMembership, OrgRole, User
from api.modules.jobs.models import AuditEvent
from api.modules.projects.models import Project
from meshcore.intelligence import ASSET_CLASSES, HUMANOID_LANDMARK_IDS


@dataclass
class _FakeDispatcher:
    dispatched: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)

    def dispatch(self, task_name: str, *, kwargs: dict[str, Any], queue: str) -> str:
        self.dispatched.append((task_name, kwargs, queue))
        return f"task-{len(self.dispatched)}"


@pytest.fixture()
def intel_client(db_session: Session) -> Iterator[TestClient]:
    app = create_app()
    fake_dispatcher = _FakeDispatcher()

    def _override_db() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_task_dispatcher] = lambda: fake_dispatcher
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


def _headers(token: str, org_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "X-Org-Id": org_id}


def _seed_asset_version(
    db_session: Session, org_id: str, user_id: str
) -> tuple[Asset, AssetVersion]:
    now = utcnow()
    project = Project(
        id=new_id(),
        org_id=org_id,
        name="Rigging Project",
        description=None,
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db_session.add(project)
    db_session.flush()

    asset = Asset(
        id=new_id(),
        org_id=org_id,
        project_id=project.id,
        name="hero.glb",
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db_session.add(asset)
    db_session.flush()

    version = AssetVersion(
        id=new_id(),
        org_id=org_id,
        asset_id=asset.id,
        version_number=1,
        declared_format="glb",
        detected_format="glb",
        original_filename="hero.glb",
        content_type="model/gltf-binary",
        size_bytes=512,
        status=AssetStatus.READY.value,
        storage_key=f"{org_id}/{project.id}/{asset.id}/v1/original.glb",
        sha256="a" * 64,
        scan_status="clean",
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db_session.add(version)
    asset.current_version_id = version.id
    db_session.commit()
    db_session.refresh(asset)
    db_session.refresh(version)
    return asset, version


def test_landmarks_and_classification_endpoints_and_override(
    intel_client: TestClient,
    db_session: Session,
) -> None:
    token, org_id, user_id = _register(intel_client, "intel-owner@example.com", "Intel Owner")
    headers = _headers(token, org_id)
    asset, version = _seed_asset_version(db_session, org_id, user_id)

    # 404 before predictions exist
    assert intel_client.get(f"/v1/assets/{asset.id}/landmarks", headers=headers).status_code == 404
    assert (
        intel_client.get(f"/v1/assets/{asset.id}/classification", headers=headers).status_code
        == 404
    )

    upsert_asset_classification(
        db_session,
        org_id=org_id,
        asset_id=asset.id,
        asset_version_id=version.id,
        predicted_class="humanoid",
        probabilities={c: (0.86 if c == "humanoid" else 0.02) for c in ASSET_CLASSES},
        confidence=0.86,
        temperature=1.15,
        is_ood=False,
        ood={"is_ood": False, "combined_score": -0.4, "threshold": 1.2},
        model_name="mesh_classifier_v0",
        model_version="0.1.0",
        input_sha256="a" * 64,
    )
    upsert_asset_landmarks(
        db_session,
        org_id=org_id,
        asset_id=asset.id,
        asset_version_id=version.id,
        landmarks=[
            {
                "id": lm_id,
                "xyz": [0.0, float(idx) * 0.05, 0.0],
                "confidence": 0.9,
                "method": "landmark_detector_v0:0.1.0",
            }
            for idx, lm_id in enumerate(HUMANOID_LANDMARK_IDS)
        ],
        pose="T_pose",
        pose_confidence=0.92,
        up_axis="+Y",
        up_axis_confidence=0.98,
        facing="+Z",
        facing_confidence=0.95,
        model_name="landmark_detector_v0",
        model_version="0.1.0",
        input_sha256="a" * 64,
    )

    lm_resp = intel_client.get(f"/v1/assets/{asset.id}/landmarks", headers=headers)
    assert lm_resp.status_code == 200
    lm_body = lm_resp.json()
    assert len(lm_body["landmarks"]) == len(HUMANOID_LANDMARK_IDS)
    assert lm_body["pose"]["pose"] == "T_pose"
    assert lm_body["pose"]["up_axis"] == "+Y"
    assert lm_body["pose"]["facing"] == "+Z"

    cls_resp = intel_client.get(f"/v1/assets/{asset.id}/classification", headers=headers)
    assert cls_resp.status_code == 200
    assert cls_resp.json()["effective_class"] == "humanoid"
    assert cls_resp.json()["is_user_override"] is False

    # User override preserves predicted_class and records audit log
    override_resp = intel_client.put(
        f"/v1/assets/{asset.id}/classification",
        headers=headers,
        json={"classification": "stylized_humanoid", "note": "Chibi proportions"},
    )
    assert override_resp.status_code == 200
    ov_body = override_resp.json()
    assert ov_body["effective_class"] == "stylized_humanoid"
    assert ov_body["predicted_class"] == "humanoid"
    assert ov_body["is_user_override"] is True
    assert ov_body["override_note"] == "Chibi proportions"

    audit = db_session.scalar(
        select(AuditEvent).where(
            AuditEvent.org_id == org_id,
            AuditEvent.action == "asset.classification_overridden",
        )
    )
    assert audit is not None

    # Invalid class fails validation cleanly
    bad_resp = intel_client.put(
        f"/v1/assets/{asset.id}/classification",
        headers=headers,
        json={"classification": "invalid_category"},
    )
    assert bad_resp.status_code == 422


def test_intelligence_cross_tenant_isolation_and_rbac(
    intel_client: TestClient,
    db_session: Session,
) -> None:
    token_a, org_a, user_a = _register(intel_client, "intel-a@example.com", "Org A")
    token_b, org_b, _ = _register(intel_client, "intel-b@example.com", "Org B")
    token_viewer, _, _ = _register(intel_client, "intel-viewer@example.com", "Viewer User")

    viewer_user = db_session.scalar(select(User).where(User.email == "intel-viewer@example.com"))
    assert viewer_user is not None
    db_session.add(
        OrgMembership(
            id=new_id(),
            org_id=org_a,
            user_id=viewer_user.id,
            role=OrgRole.VIEWER.value,
            created_at=utcnow(),
        )
    )
    db_session.commit()

    asset, version = _seed_asset_version(db_session, org_a, user_a)
    upsert_asset_classification(
        db_session,
        org_id=org_a,
        asset_id=asset.id,
        asset_version_id=version.id,
        predicted_class="quadruped",
        probabilities={c: (0.9 if c == "quadruped" else 0.01) for c in ASSET_CLASSES},
        confidence=0.9,
        temperature=1.0,
        is_ood=False,
        ood={"is_ood": False},
        model_name="mesh_classifier_v0",
        model_version="0.1.0",
        input_sha256="b" * 64,
    )
    upsert_asset_landmarks(
        db_session,
        org_id=org_a,
        asset_id=asset.id,
        asset_version_id=version.id,
        landmarks=[],
        pose="other",
        pose_confidence=0.7,
        up_axis="+Y",
        up_axis_confidence=0.9,
        facing="+Z",
        facing_confidence=0.9,
        model_name="landmark_detector_v0",
        model_version="0.1.0",
        input_sha256="b" * 64,
    )

    viewer_headers = _headers(token_viewer, org_a)
    assert (
        intel_client.get(f"/v1/assets/{asset.id}/landmarks", headers=viewer_headers).status_code
        == 200
    )
    assert (
        intel_client.get(
            f"/v1/assets/{asset.id}/classification", headers=viewer_headers
        ).status_code
        == 200
    )
    assert (
        intel_client.put(
            f"/v1/assets/{asset.id}/classification",
            headers=viewer_headers,
            json={"classification": "prop"},
        ).status_code
        == 403
    )

    # Cross-tenant Org B requests must all 404.
    b_headers = _headers(token_b, org_b)
    assert (
        intel_client.get(f"/v1/assets/{asset.id}/landmarks", headers=b_headers).status_code == 404
    )
    assert (
        intel_client.get(f"/v1/assets/{asset.id}/classification", headers=b_headers).status_code
        == 404
    )
    assert (
        intel_client.put(
            f"/v1/assets/{asset.id}/classification",
            headers=b_headers,
            json={"classification": "prop"},
        ).status_code
        == 404
    )
    _ = token_a

"""Integration tests for POST :analyze, GET /analysis, caching, RBAC, and tenancy (P2-05)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db import get_db, new_id, utcnow
from api.main import create_app
from api.modules.analysis.models import AssetAnalysis, upsert_asset_analysis
from api.modules.assets.models import Asset, AssetStatus, AssetVersion
from api.modules.assets.router import get_task_dispatcher
from api.modules.auth.models import OrgMembership, OrgRole, User
from api.modules.projects.models import Project
from meshcore.analysis import analyze_mesh
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash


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
def analysis_client(db_session: Session, dispatcher: _FakeDispatcher) -> Iterator[TestClient]:
    app = create_app()

    def _override_db() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_task_dispatcher] = lambda: dispatcher
    with TestClient(app) as client:
        yield client


def _register(client: TestClient, email: str, name: str) -> tuple[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "display_name": name},
    )
    assert resp.status_code == 201
    data = resp.json()
    return str(data["access_token"]), str(data["default_org_id"])


def _headers(token: str, org_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "X-Org-Id": org_id}


def _seed_asset_version(
    db: Session,
    *,
    org_id: str,
    user_id: str,
    status_value: str = AssetStatus.READY.value,
    sha256: str = "a" * 64,
) -> tuple[Asset, AssetVersion]:
    now = utcnow()
    project = Project(
        id=new_id(),
        org_id=org_id,
        name="Analysis Project",
        description="",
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
        name="Cube",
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
        status=status_value,
        declared_format="glb",
        detected_format="glb",
        original_filename="cube.glb",
        content_type="model/gltf-binary",
        size_bytes=512,
        sha256=sha256,
        storage_key=f"{org_id}/{project.id}/{asset.id}/v1/original.glb",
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


def _make_sample_report(sha256: str) -> Any:
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    verts = np.ascontiguousarray(box.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(box.faces, dtype=np.int32)
    meta = CanonicalMeta(source_format="glb", sha256=sha256)
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=np.arange(faces.shape[0], dtype=np.int32),
        vertex_normals=np.ascontiguousarray(box.vertex_normals, dtype=np.float32),
        face_normals=np.ascontiguousarray(box.face_normals, dtype=np.float32),
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=meta,
    )
    meta.sha256 = sha256 or compute_canonical_hash(mesh)
    return analyze_mesh(mesh)


def test_analyze_endpoints_dispatch_idempotency_and_cache(
    analysis_client: TestClient,
    db_session: Session,
    dispatcher: _FakeDispatcher,
) -> None:
    token, org_id = _register(analysis_client, "alice-an@example.com", "Alice")
    user = db_session.scalar(select(User).where(User.email == "alice-an@example.com"))
    assert user is not None

    # Non-ready asset cannot be analyzed yet -> 409
    pending_asset, _ = _seed_asset_version(
        db_session,
        org_id=org_id,
        user_id=user.id,
        status_value=AssetStatus.SCANNING.value,
    )
    r_pending = analysis_client.post(
        f"/v1/assets/{pending_asset.id}:analyze",
        headers=_headers(token, org_id),
    )
    assert r_pending.status_code == 409

    # Ready asset with no cached report -> 404 on GET, 202 async job on POST
    asset, version = _seed_asset_version(db_session, org_id=org_id, user_id=user.id)
    assert (
        analysis_client.get(
            f"/v1/assets/{asset.id}/analysis",
            headers=_headers(token, org_id),
        ).status_code
        == 404
    )

    r1 = analysis_client.post(
        f"/v1/assets/{asset.id}:analyze",
        headers={**_headers(token, org_id), "Idempotency-Key": "an-key-1"},
    )
    assert r1.status_code == 202
    body1 = r1.json()
    assert body1["cached"] is False
    assert body1["status"] == "queued"
    assert len(dispatcher.dispatched) == 1
    assert dispatcher.dispatched[0][0] == "cpu_worker.tasks.analyze_asset"

    # Idempotency replay returns same job_id without double-dispatching
    r2 = analysis_client.post(
        f"/v1/assets/{asset.id}:analyze",
        headers={**_headers(token, org_id), "Idempotency-Key": "an-key-1"},
    )
    assert r2.status_code == 202
    assert r2.json()["job_id"] == body1["job_id"]
    assert len(dispatcher.dispatched) == 1

    # Different inputs with same Idempotency-Key -> 409
    r_conflict = analysis_client.post(
        f"/v1/assets/{asset.id}:analyze",
        json={"force": True},
        headers={**_headers(token, org_id), "Idempotency-Key": "an-key-1"},
    )
    assert r_conflict.status_code == 409

    # Persist analysis report -> GET returns 200 and POST returns cached 200 without dispatch
    report = _make_sample_report(version.sha256 or ("a" * 64))
    upsert_asset_analysis(
        db_session,
        org_id=org_id,
        asset_id=asset.id,
        asset_version_id=version.id,
        storage_key=f"{org_id}/proj/{asset.id}/v1/analysis.json",
        report=report,
    )

    r_get = analysis_client.get(
        f"/v1/assets/{asset.id}/analysis",
        headers=_headers(token, org_id),
    )
    assert r_get.status_code == 200
    assert r_get.json()["report"]["topology"]["genus"] == 0

    r_cached = analysis_client.post(
        f"/v1/assets/{asset.id}:analyze",
        headers=_headers(token, org_id),
    )
    assert r_cached.status_code == 200
    cached_body = r_cached.json()
    assert cached_body["cached"] is True
    assert cached_body["job_id"] is None
    assert cached_body["analysis"]["report"]["geometry"]["volume"] == pytest.approx(1.0)
    assert len(dispatcher.dispatched) == 1

    # force=True bypasses DB cache and dispatches a new analysis job
    r_force = analysis_client.post(
        f"/v1/assets/{asset.id}:analyze",
        json={"force": True},
        headers={**_headers(token, org_id), "Idempotency-Key": "an-key-force"},
    )
    assert r_force.status_code == 202
    assert r_force.json()["cached"] is False
    assert len(dispatcher.dispatched) == 2

    # Ensure AssetAnalysis table stores org_id scoped record cleanly
    rows = list(db_session.scalars(select(AssetAnalysis)).all())
    assert len(rows) == 1
    assert rows[0].org_id == org_id


def test_analysis_cross_tenant_isolation_and_rbac(
    analysis_client: TestClient,
    db_session: Session,
) -> None:
    token_a, org_a = _register(analysis_client, "org-a-an@example.com", "Owner A")
    token_b, org_b = _register(analysis_client, "org-b-an@example.com", "Owner B")
    token_viewer, _ = _register(analysis_client, "viewer-an@example.com", "Viewer A")

    owner_a = db_session.scalar(select(User).where(User.email == "org-a-an@example.com"))
    viewer_user = db_session.scalar(select(User).where(User.email == "viewer-an@example.com"))
    assert owner_a is not None and viewer_user is not None

    # Grant viewer_user VIEWER role in org_a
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

    asset_a, version_a = _seed_asset_version(db_session, org_id=org_a, user_id=owner_a.id)
    upsert_asset_analysis(
        db_session,
        org_id=org_a,
        asset_id=asset_a.id,
        asset_version_id=version_a.id,
        storage_key=f"{org_a}/proj/{asset_a.id}/v1/analysis.json",
        report=_make_sample_report(version_a.sha256 or ("a" * 64)),
    )

    # Cross-tenant Org B is denied with 404 on both GET and POST
    assert (
        analysis_client.get(
            f"/v1/assets/{asset_a.id}/analysis",
            headers=_headers(token_b, org_b),
        ).status_code
        == 404
    )
    assert (
        analysis_client.post(
            f"/v1/assets/{asset_a.id}:analyze",
            headers=_headers(token_b, org_b),
        ).status_code
        == 404
    )

    # Viewer in Org A can read GET /analysis (200) but cannot trigger POST :analyze (403)
    assert (
        analysis_client.get(
            f"/v1/assets/{asset_a.id}/analysis",
            headers=_headers(token_viewer, org_a),
        ).status_code
        == 200
    )
    assert (
        analysis_client.post(
            f"/v1/assets/{asset_a.id}:analyze",
            headers=_headers(token_viewer, org_a),
        ).status_code
        == 403
    )
    # Sanity check owner_a still reads cleanly
    assert (
        analysis_client.get(
            f"/v1/assets/{asset_a.id}/analysis",
            headers=_headers(token_a, org_a),
        ).status_code
        == 200
    )

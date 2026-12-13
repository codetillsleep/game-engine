"""Integration tests for POST /v1/assets/{id}:repair, versioning, idempotency, RBAC, tenancy."""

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
from api.modules.assets.models import Asset, AssetStatus, AssetVersion
from api.modules.assets.router import get_task_dispatcher
from api.modules.auth.models import OrgMembership, OrgRole, User
from api.modules.projects.models import Project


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
def repair_client(db_session: Session, dispatcher: _FakeDispatcher) -> Iterator[TestClient]:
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


def _seed_ready_asset(
    db: Session,
    *,
    org_id: str,
    user_id: str,
    status_value: str = AssetStatus.READY.value,
) -> tuple[Asset, AssetVersion]:
    now = utcnow()
    project = Project(
        id=new_id(),
        org_id=org_id,
        name="Repair Project",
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
        name="Character",
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(asset)
    db.flush()

    v1 = AssetVersion(
        id=new_id(),
        org_id=org_id,
        asset_id=asset.id,
        version_number=1,
        status=status_value,
        declared_format="glb",
        detected_format="glb",
        original_filename="char.glb",
        content_type="model/gltf-binary",
        size_bytes=1024,
        sha256="b" * 64,
        storage_key=f"{org_id}/{project.id}/{asset.id}/v1/original.glb",
        scan_status="clean",
        created_by=user_id,
        created_at=now,
        updated_at=now,
    )
    db.add(v1)
    asset.current_version_id = v1.id
    db.commit()
    db.refresh(asset)
    db.refresh(v1)
    return asset, v1


def test_repair_creates_new_version_idempotent_and_preserves_v1(
    repair_client: TestClient,
    db_session: Session,
    dispatcher: _FakeDispatcher,
) -> None:
    token, org_id = _register(repair_client, "alice-rep@example.com", "Alice")
    user = db_session.scalar(select(User).where(User.email == "alice-rep@example.com"))
    assert user is not None

    pending, _ = _seed_ready_asset(
        db_session,
        org_id=org_id,
        user_id=user.id,
        status_value=AssetStatus.SCANNING.value,
    )
    assert (
        repair_client.post(
            f"/v1/assets/{pending.id}:repair",
            headers=_headers(token, org_id),
        ).status_code
        == 409
    )

    asset, v1 = _seed_ready_asset(db_session, org_id=org_id, user_id=user.id)

    r1 = repair_client.post(
        f"/v1/assets/{asset.id}:repair",
        json={"operations": ["drop_degenerate", "stitch_t_junctions", "fix_winding"]},
        headers={**_headers(token, org_id), "Idempotency-Key": "rep-key-1"},
    )
    assert r1.status_code == 202
    body1 = r1.json()
    assert body1["source_version_id"] == v1.id
    assert body1["target_version_number"] == 2
    assert body1["operations"] == ["drop_degenerate", "stitch_t_junctions", "fix_winding"]
    assert len(dispatcher.dispatched) == 1
    assert dispatcher.dispatched[0][0] == "cpu_worker.tasks.repair_asset"

    # v1 remains untouched
    db_session.refresh(v1)
    assert v1.version_number == 1
    assert v1.status == AssetStatus.READY.value
    assert v1.storage_key.endswith("/v1/original.glb")

    # Idempotency replay does not create v3 or dispatch again
    r2 = repair_client.post(
        f"/v1/assets/{asset.id}:repair",
        json={"operations": ["drop_degenerate", "stitch_t_junctions", "fix_winding"]},
        headers={**_headers(token, org_id), "Idempotency-Key": "rep-key-1"},
    )
    assert r2.status_code == 202
    assert r2.json() == body1
    assert len(dispatcher.dispatched) == 1
    versions = list(
        db_session.scalars(
            select(AssetVersion)
            .where(AssetVersion.asset_id == asset.id)
            .order_by(AssetVersion.version_number.asc())
        ).all()
    )
    assert [v.version_number for v in versions] == [1, 2]
    assert versions[1].status == AssetStatus.REPAIRING.value

    # Conflicting Idempotency-Key returns 409
    r_conflict = repair_client.post(
        f"/v1/assets/{asset.id}:repair",
        json={"operations": ["merge_duplicates"]},
        headers={**_headers(token, org_id), "Idempotency-Key": "rep-key-1"},
    )
    assert r_conflict.status_code == 409


def test_repair_cross_tenant_and_rbac(
    repair_client: TestClient,
    db_session: Session,
) -> None:
    _, org_a = _register(repair_client, "org-a-rep@example.com", "Owner A")
    token_b, org_b = _register(repair_client, "org-b-rep@example.com", "Owner B")
    token_viewer, _ = _register(repair_client, "viewer-rep@example.com", "Viewer")

    owner_a = db_session.scalar(select(User).where(User.email == "org-a-rep@example.com"))
    viewer = db_session.scalar(select(User).where(User.email == "viewer-rep@example.com"))
    assert owner_a is not None and viewer is not None

    db_session.add(
        OrgMembership(
            id=new_id(),
            org_id=org_a,
            user_id=viewer.id,
            role=OrgRole.VIEWER.value,
            created_at=utcnow(),
        )
    )
    db_session.commit()

    asset_a, _ = _seed_ready_asset(db_session, org_id=org_a, user_id=owner_a.id)

    assert (
        repair_client.post(
            f"/v1/assets/{asset_a.id}:repair",
            headers=_headers(token_b, org_b),
        ).status_code
        == 404
    )
    assert (
        repair_client.post(
            f"/v1/assets/{asset_a.id}:repair",
            headers=_headers(token_viewer, org_a),
        ).status_code
        == 403
    )

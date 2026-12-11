"""Tests for P1-07: Project CRUD, Idempotency-Key, soft delete, 30-day restore, pagination."""

from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from api.db import utcnow
from api.modules.projects.models import Project


def _register_and_headers(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={
            "email": "creator@example.com",
            "password": "StrongPassword123!",
            "display_name": "Creator",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    return {
        "Authorization": f"Bearer {body['access_token']}",
        "X-Org-Id": str(body["default_org_id"]),
    }


def test_project_crud_idempotency_and_30_day_restore(
    client: TestClient,
    db_session: Session,
) -> None:
    headers = _register_and_headers(client)

    # Create with Idempotency-Key
    idem_headers = {**headers, "Idempotency-Key": "create-proj-1"}
    first = client.post(
        "/v1/projects",
        json={"name": "Hero Character", "description": "Biped humanoid"},
        headers=idem_headers,
    )
    assert first.status_code == 201
    project_id = first.json()["id"]

    # Replay with same key & payload returns same project
    replay = client.post(
        "/v1/projects",
        json={"name": "Hero Character", "description": "Biped humanoid"},
        headers=idem_headers,
    )
    assert replay.status_code == 201
    assert replay.json()["id"] == project_id

    # Same key with different payload returns 409
    mismatch = client.post(
        "/v1/projects",
        json={"name": "Different Name", "description": "Biped humanoid"},
        headers=idem_headers,
    )
    assert mismatch.status_code == 409

    # Patch project
    patched = client.patch(
        f"/v1/projects/{project_id}",
        json={"description": "Updated humanoid description"},
        headers=headers,
    )
    assert patched.status_code == 200
    assert patched.json()["description"] == "Updated humanoid description"

    # Soft delete hides from active GET/list
    deleted = client.delete(f"/v1/projects/{project_id}", headers=headers)
    assert deleted.status_code == 204
    assert client.get(f"/v1/projects/{project_id}", headers=headers).status_code == 404
    assert client.get("/v1/projects", headers=headers).json()["items"] == []
    assert (
        len(client.get("/v1/projects?include_deleted=true", headers=headers).json()["items"]) == 1
    )

    # Restore within 30 days succeeds
    restored = client.post(f"/v1/projects/{project_id}:restore", headers=headers)
    assert restored.status_code == 200
    assert restored.json()["deleted_at"] is None
    assert client.get(f"/v1/projects/{project_id}", headers=headers).status_code == 200

    # Soft delete again and expire past 30 days -> 410 Gone
    assert client.delete(f"/v1/projects/{project_id}", headers=headers).status_code == 204
    row = db_session.get(Project, project_id)
    assert row is not None
    row.deleted_at = utcnow() - timedelta(days=31)
    db_session.commit()

    expired_restore = client.post(f"/v1/projects/{project_id}:restore", headers=headers)
    assert expired_restore.status_code == 410


def test_project_dashboard_search_sort_and_24_per_page_cursor_pagination(
    client: TestClient,
) -> None:
    headers = _register_and_headers(client)

    for idx in range(30):
        resp = client.post(
            "/v1/projects",
            json={
                "name": f"Rig Asset {idx:02d}",
                "description": "special-search-tag" if idx % 5 == 0 else "regular",
            },
            headers=headers,
        )
        assert resp.status_code == 201

    # Default limit is 24/page
    page1 = client.get("/v1/projects?sort=name_asc", headers=headers)
    assert page1.status_code == 200
    p1 = page1.json()
    assert len(p1["items"]) == 24
    assert p1["has_more"] is True
    assert p1["next_cursor"] is not None

    page2 = client.get(
        "/v1/projects",
        params={"sort": "name_asc", "cursor": p1["next_cursor"]},
        headers=headers,
    )
    assert page2.status_code == 200
    p2 = page2.json()
    assert len(p2["items"]) == 6
    assert p2["has_more"] is False
    assert p2["next_cursor"] is None

    all_ids = [item["id"] for item in p1["items"]] + [item["id"] for item in p2["items"]]
    assert len(set(all_ids)) == 30
    assert [item["name"] for item in p1["items"] + p2["items"]] == [
        f"Rig Asset {i:02d}" for i in range(30)
    ]

    # Search filter
    filtered = client.get(
        "/v1/projects",
        params={"search": "special-search-tag", "sort": "name_desc"},
        headers=headers,
    )
    assert filtered.status_code == 200
    filtered_items = filtered.json()["items"]
    assert len(filtered_items) == 6
    assert filtered_items[0]["name"] == "Rig Asset 25"

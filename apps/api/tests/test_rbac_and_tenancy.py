"""RBAC matrix and cross-tenant authorization tests (PRD Section 2 & P1-06)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.modules.auth.models import OrgRole


def _register(client: TestClient, email: str, name: str) -> tuple[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "password": "TestPassword123!", "display_name": name},
    )
    assert resp.status_code == 201
    body = resp.json()
    return str(body["access_token"]), str(body["default_org_id"])


def _auth_headers(token: str, org_id: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if org_id is not None:
        headers["X-Org-Id"] = org_id
    return headers


@pytest.mark.parametrize(
    ("role", "can_read", "can_write", "can_manage_members"),
    [
        (OrgRole.OWNER, True, True, True),
        (OrgRole.ADMIN, True, True, True),
        (OrgRole.EDITOR, True, True, False),
        (OrgRole.VIEWER, True, False, False),
    ],
)
def test_rbac_matrix_across_roles(
    client: TestClient,
    role: OrgRole,
    can_read: bool,
    can_write: bool,
    can_manage_members: bool,
) -> None:
    owner_token, _ = _register(client, "owner@example.com", "Owner")
    member_token, _ = _register(client, "member@example.com", "Member")
    _register(client, "candidate@example.com", "Candidate")

    org_resp = client.post(
        "/v1/orgs",
        json={"name": "Shared Studio"},
        headers=_auth_headers(owner_token),
    )
    assert org_resp.status_code == 201
    org_id = org_resp.json()["id"]

    # Owner creates a baseline project in the shared org
    proj_resp = client.post(
        "/v1/projects",
        json={"name": "Baseline Project"},
        headers=_auth_headers(owner_token, org_id),
    )
    assert proj_resp.status_code == 201
    project_id = proj_resp.json()["id"]

    # Assign parameterized role to member
    add_resp = client.post(
        f"/v1/orgs/{org_id}/members",
        json={"email": "member@example.com", "role": role.value},
        headers=_auth_headers(owner_token),
    )
    assert add_resp.status_code == 200

    member_headers = _auth_headers(member_token, org_id)

    # Read projects + read members
    assert (client.get("/v1/projects", headers=member_headers).status_code == 200) is can_read
    assert (
        client.get(f"/v1/projects/{project_id}", headers=member_headers).status_code == 200
    ) is can_read
    assert (
        client.get(f"/v1/orgs/{org_id}/members", headers=_auth_headers(member_token)).status_code
        == 200
    ) is can_read

    # Create + update project
    create_status = client.post(
        "/v1/projects",
        json={"name": "Member Project"},
        headers=member_headers,
    ).status_code
    assert (create_status == 201) is can_write
    if not can_write:
        assert create_status == 403

    patch_status = client.patch(
        f"/v1/projects/{project_id}",
        json={"name": "Updated Name"},
        headers=member_headers,
    ).status_code
    assert (patch_status == 200) is can_write
    if not can_write:
        assert patch_status == 403

    # Delete + restore project
    del_status = client.delete(f"/v1/projects/{project_id}", headers=member_headers).status_code
    assert (del_status == 204) is can_write
    if can_write:
        assert (
            client.post(f"/v1/projects/{project_id}:restore", headers=member_headers).status_code
            == 200
        )
    else:
        assert del_status == 403
        assert (
            client.post(f"/v1/projects/{project_id}:restore", headers=member_headers).status_code
            == 403
        )

    # Manage org members (Editor role assignment)
    manage_status = client.post(
        f"/v1/orgs/{org_id}/members",
        json={"email": "candidate@example.com", "role": OrgRole.VIEWER.value},
        headers=_auth_headers(member_token),
    ).status_code
    assert (manage_status == 200) is can_manage_members
    if not can_manage_members:
        assert manage_status == 403


def test_admin_cannot_grant_owner_role(client: TestClient) -> None:
    owner_token, _ = _register(client, "o@example.com", "Owner")
    admin_token, _ = _register(client, "a@example.com", "Admin")
    _register(client, "u@example.com", "User")

    org_id = client.post(
        "/v1/orgs",
        json={"name": "Studio"},
        headers=_auth_headers(owner_token),
    ).json()["id"]

    client.post(
        f"/v1/orgs/{org_id}/members",
        json={"email": "a@example.com", "role": OrgRole.ADMIN.value},
        headers=_auth_headers(owner_token),
    )

    resp = client.post(
        f"/v1/orgs/{org_id}/members",
        json={"email": "u@example.com", "role": OrgRole.OWNER.value},
        headers=_auth_headers(admin_token),
    )
    assert resp.status_code == 403


def test_cross_tenant_isolation_across_all_endpoints(client: TestClient) -> None:
    token_a, org_a = _register(client, "tenant-a@example.com", "Tenant A")
    token_b, org_b = _register(client, "tenant-b@example.com", "Tenant B")

    # Tenant A creates a project in Org A
    proj_a = client.post(
        "/v1/projects",
        json={"name": "Secret Rig A", "description": "confidential"},
        headers=_auth_headers(token_a, org_a),
    )
    assert proj_a.status_code == 201
    proj_a_id = proj_a.json()["id"]

    # Tenant B cannot impersonate Org A via X-Org-Id
    for method, path, body in [
        ("GET", "/v1/projects", None),
        ("POST", "/v1/projects", {"name": "Injected"}),
        ("GET", f"/v1/projects/{proj_a_id}", None),
        ("PATCH", f"/v1/projects/{proj_a_id}", {"name": "Hijacked"}),
        ("DELETE", f"/v1/projects/{proj_a_id}", None),
        ("POST", f"/v1/projects/{proj_a_id}:restore", None),
    ]:
        resp = client.request(
            method,
            path,
            json=body,
            headers=_auth_headers(token_b, org_a),
        )
        assert resp.status_code == 403

    # Tenant B cannot access Tenant A's project_id even under Org B
    assert (
        client.get(f"/v1/projects/{proj_a_id}", headers=_auth_headers(token_b, org_b)).status_code
        == 404
    )
    assert (
        client.patch(
            f"/v1/projects/{proj_a_id}",
            json={"name": "Hijacked"},
            headers=_auth_headers(token_b, org_b),
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/v1/projects/{proj_a_id}", headers=_auth_headers(token_b, org_b)
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/v1/projects/{proj_a_id}:restore", headers=_auth_headers(token_b, org_b)
        ).status_code
        == 404
    )

    # Tenant B cannot read or modify Org A's memberships
    assert (
        client.get(f"/v1/orgs/{org_a}/members", headers=_auth_headers(token_b)).status_code == 403
    )
    assert (
        client.post(
            f"/v1/orgs/{org_a}/members",
            json={"email": "tenant-b@example.com", "role": OrgRole.ADMIN.value},
            headers=_auth_headers(token_b),
        ).status_code
        == 403
    )

    # Tenant B's own project list contains zero Org A projects
    list_b = client.get("/v1/projects", headers=_auth_headers(token_b, org_b))
    assert list_b.status_code == 200
    assert list_b.json()["items"] == []

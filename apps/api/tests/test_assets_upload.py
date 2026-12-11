"""Tests for P1-08 (resumable multipart), P1-11 (quarantine), and P1-12 (versions/download)."""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from api.db import get_db
from api.main import create_app
from api.modules.assets.models import AssetStatus, AssetVersion
from api.modules.assets.router import get_task_dispatcher
from api.modules.assets.storage import CompletedPart, UploadedPart, get_storage_client
from api.modules.auth.models import OrgRole
from cpu_worker.security.clamav import ScanResult
from cpu_worker.tasks.ingest import run_ingest_checks

EICAR_BYTES = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"


@dataclass
class InMemoryStorageClient:
    """In-memory S3-compatible multipart storage mock for upload & download tests."""

    multiparts: dict[str, dict[int, bytes]] = field(default_factory=dict)
    objects: dict[str, bytes] = field(default_factory=dict)
    _counter: int = 0

    def create_multipart_upload(self, *, key: str, content_type: str) -> str:
        _ = (key, content_type)
        self._counter += 1
        upload_id = f"upload-{self._counter}"
        self.multiparts[upload_id] = {}
        return upload_id

    def presign_upload_part(
        self,
        *,
        key: str,
        upload_id: str,
        part_number: int,
        expires_in: int,
    ) -> str:
        return (
            f"https://minio.local/ai3d-assets/{key}"
            f"?uploadId={upload_id}&partNumber={part_number}&X-Amz-Expires={expires_in}"
        )

    def put_part(self, upload_id: str, part_number: int, data: bytes) -> str:
        self.multiparts[upload_id][part_number] = data
        return f"etag-{part_number}"

    def list_uploaded_parts(self, *, key: str, upload_id: str) -> list[UploadedPart]:
        _ = key
        parts = self.multiparts.get(upload_id, {})
        return [
            UploadedPart(part_number=num, etag=f"etag-{num}", size=len(payload))
            for num, payload in sorted(parts.items())
        ]

    def complete_multipart_upload(
        self,
        *,
        key: str,
        upload_id: str,
        parts: list[CompletedPart],
    ) -> None:
        part_map = self.multiparts[upload_id]
        assembled = b"".join(
            part_map[p.part_number] for p in sorted(parts, key=lambda x: x.part_number)
        )
        self.objects[key] = assembled

    def move_object(self, src_key: str, dst_key: str) -> None:
        self.objects[dst_key] = self.objects.pop(src_key)

    def presign_download(self, *, key: str, expires_in: int, filename: str) -> str:
        return (
            f"https://minio.local/ai3d-assets/{key}?X-Amz-Expires={expires_in}&filename={filename}"
        )


@dataclass
class FakeTaskDispatcher:
    """Captures dispatched Celery tasks without requiring live Redis."""

    dispatched: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)

    def dispatch(self, task_name: str, *, kwargs: dict[str, Any], queue: str) -> str:
        self.dispatched.append((task_name, kwargs, queue))
        return f"task-{len(self.dispatched)}"


class FakeEicarScanner:
    """Deterministic scanner mirroring ClamAV EICAR detection."""

    def scan_bytes(self, data: bytes) -> ScanResult:
        if b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE" in data:
            return ScanResult(
                clean=False,
                signature="Eicar-Test-Signature",
                raw_response="stream: Eicar-Test-Signature FOUND",
            )
        return ScanResult(clean=True, signature=None, raw_response="stream: OK")


@pytest.fixture()
def storage() -> InMemoryStorageClient:
    return InMemoryStorageClient()


@pytest.fixture()
def dispatcher() -> FakeTaskDispatcher:
    return FakeTaskDispatcher()


@pytest.fixture()
def upload_client(
    db_session: Session,
    storage: InMemoryStorageClient,
    dispatcher: FakeTaskDispatcher,
) -> Iterator[TestClient]:
    app = create_app()

    def _override_db() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_storage_client] = lambda: storage
    app.dependency_overrides[get_task_dispatcher] = lambda: dispatcher

    with TestClient(app) as test_client:
        yield test_client


def _register(client: TestClient, email: str, name: str) -> tuple[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "display_name": name},
    )
    assert resp.status_code == 201
    data = resp.json()
    return str(data["access_token"]), str(data["default_org_id"])


def _headers(token: str, org_id: str | None = None) -> dict[str, str]:
    h = {"Authorization": f"Bearer {token}"}
    if org_id is not None:
        h["X-Org-Id"] = org_id
    return h


def _create_project(client: TestClient, token: str, org_id: str) -> str:
    resp = client.post(
        "/v1/projects",
        json={"name": "Upload Test Project"},
        headers=_headers(token, org_id),
    )
    assert resp.status_code == 201
    return str(resp.json()["id"])


def _make_glb_bytes(pad_size: int = 0) -> bytes:
    json_bytes = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    if pad_size > 0:
        # Add padded BIN chunk so multi-part size can be exercised cleanly
        bin_len = pad_size + ((-pad_size) % 4)
        total_len = 12 + 8 + len(json_bytes) + 8 + bin_len
        return (
            struct.pack("<III", 0x46546C67, 2, total_len)
            + struct.pack("<II", len(json_bytes), 0x4E4F534A)
            + json_bytes
            + struct.pack("<II", bin_len, 0x004E4942)
            + (b"\x00" * bin_len)
        )
    total_len = 12 + 8 + len(json_bytes)
    return (
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
    )


def test_resumable_multipart_upload_ingest_and_signed_download(
    upload_client: TestClient,
    db_session: Session,
    storage: InMemoryStorageClient,
    dispatcher: FakeTaskDispatcher,
) -> None:
    token, org_id = _register(upload_client, "uploader@example.com", "Uploader")
    project_id = _create_project(upload_client, token, org_id)

    # Default upload_part_size_bytes is 10 MiB; declare 12 MiB so 2 parts are planned.
    declared_size = 12 * 1024 * 1024
    idem_headers = {**_headers(token, org_id), "Idempotency-Key": "upload-key-1"}
    init_resp = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "hero_character.glb", "size_bytes": declared_size},
        headers=idem_headers,
    )
    assert init_resp.status_code == 201
    init_data = init_resp.json()
    assert init_data["total_parts"] == 2
    assert len(init_data["parts"]) == 2
    assert init_data["storage_key"].startswith(f"{org_id}/{project_id}/")
    assert init_data["storage_key"].endswith("/v1/original.glb")

    # Idempotency-Key replay returns identical payload; mismatch returns 409
    replay = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "hero_character.glb", "size_bytes": declared_size},
        headers=idem_headers,
    )
    assert replay.status_code == 201
    assert replay.json()["version_id"] == init_data["version_id"]

    mismatch = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "other.glb", "size_bytes": declared_size},
        headers=idem_headers,
    )
    assert mismatch.status_code == 409

    asset_id = init_data["asset_id"]
    version_id = init_data["version_id"]
    upload_id = init_data["upload_id"]

    # Simulate partial upload (part 1 succeeds, network drops before part 2)
    glb_bytes = _make_glb_bytes(pad_size=1024)
    mid = len(glb_bytes) // 2
    etag1 = storage.put_part(upload_id, 1, glb_bytes[:mid])

    resume_resp = upload_client.post(
        f"/v1/assets/{asset_id}:resumeUpload",
        json={"version_id": version_id},
        headers=_headers(token, org_id),
    )
    assert resume_resp.status_code == 200
    resume_data = resume_resp.json()
    assert [p["part_number"] for p in resume_data["uploaded_parts"]] == [1]
    assert [p["part_number"] for p in resume_data["missing_parts"]] == [2]

    # Resume and upload missing part 2, then complete
    etag2 = storage.put_part(upload_id, 2, glb_bytes[mid:])
    complete_resp = upload_client.post(
        f"/v1/assets/{asset_id}:completeUpload",
        json={
            "version_id": version_id,
            "parts": [
                {"part_number": 1, "etag": etag1},
                {"part_number": 2, "etag": etag2},
            ],
        },
        headers=_headers(token, org_id),
    )
    assert complete_resp.status_code == 202
    assert complete_resp.json()["status"] == "scanning"
    assert len(dispatcher.dispatched) == 1
    task_name, task_kwargs, queue = dispatcher.dispatched[0]
    assert task_name == "cpu_worker.tasks.ingest_uploaded_asset"
    assert queue == "cpu"

    # Download blocked while scanning
    assert (
        upload_client.get(
            f"/v1/assets/{asset_id}/download", headers=_headers(token, org_id)
        ).status_code
        == 409
    )

    # Simulate worker finishing ingest
    ingest_res = run_ingest_checks(
        data=storage.objects[task_kwargs["storage_key"]],
        declared_format=task_kwargs["declared_format"],
        storage_key=task_kwargs["storage_key"],
        quarantine_key=task_kwargs["quarantine_key"],
        scanner=FakeEicarScanner(),
        move_to_quarantine=storage.move_object,
    )
    assert ingest_res.status == "ready"
    ver = db_session.get(AssetVersion, version_id)
    assert ver is not None
    ver.status = AssetStatus.READY.value
    ver.scan_status = ingest_res.scan_status
    ver.detected_format = ingest_res.detected_format
    ver.sha256 = ingest_res.sha256
    db_session.commit()

    # Asset listing, versions, and signed download (<= 15 min)
    list_resp = upload_client.get(
        f"/v1/projects/{project_id}/assets",
        headers=_headers(token, org_id),
    )
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    versions_resp = upload_client.get(
        f"/v1/assets/{asset_id}/versions",
        headers=_headers(token, org_id),
    )
    assert versions_resp.status_code == 200
    assert versions_resp.json()[0]["sha256"] == ingest_res.sha256

    dl_resp = upload_client.get(
        f"/v1/assets/{asset_id}/download",
        headers=_headers(token, org_id),
    )
    assert dl_resp.status_code == 200
    dl_data = dl_resp.json()
    assert dl_data["expires_in"] <= 900
    assert "X-Amz-Expires=900" in dl_data["url"]

    # Reject > 15 min signed download TTL
    assert (
        upload_client.get(
            f"/v1/assets/{asset_id}/download?expires_in=901",
            headers=_headers(token, org_id),
        ).status_code
        == 422
    )


def test_upload_limits_extension_allowlist_and_eicar_quarantine(
    upload_client: TestClient,
    db_session: Session,
    storage: InMemoryStorageClient,
    dispatcher: FakeTaskDispatcher,
) -> None:
    token, org_id = _register(upload_client, "sec@example.com", "Security")
    project_id = _create_project(upload_client, token, org_id)

    # > 500 MB rejected with 413
    too_big = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "huge.glb", "size_bytes": 500 * 1024 * 1024 + 1},
        headers=_headers(token, org_id),
    )
    assert too_big.status_code == 413

    # Disallowed extension rejected with 400
    bad_ext = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "payload.exe", "size_bytes": 1024},
        headers=_headers(token, org_id),
    )
    assert bad_ext.status_code == 400

    # EICAR upload quarantined -> download blocked with 403
    init_eicar = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "infected.glb", "size_bytes": len(EICAR_BYTES)},
        headers=_headers(token, org_id),
    )
    assert init_eicar.status_code == 201
    info = init_eicar.json()
    etag = storage.put_part(info["upload_id"], 1, EICAR_BYTES)
    assert (
        upload_client.post(
            f"/v1/assets/{info['asset_id']}:completeUpload",
            json={"version_id": info["version_id"], "parts": [{"part_number": 1, "etag": etag}]},
            headers=_headers(token, org_id),
        ).status_code
        == 202
    )

    _, kwargs, _ = dispatcher.dispatched[-1]
    ingest_res = run_ingest_checks(
        data=storage.objects[kwargs["storage_key"]],
        declared_format=kwargs["declared_format"],
        storage_key=kwargs["storage_key"],
        quarantine_key=kwargs["quarantine_key"],
        scanner=FakeEicarScanner(),
        move_to_quarantine=storage.move_object,
    )
    assert ingest_res.status == "quarantined"
    assert kwargs["quarantine_key"] in storage.objects
    assert kwargs["storage_key"] not in storage.objects

    ver = db_session.get(AssetVersion, info["version_id"])
    assert ver is not None
    ver.status = AssetStatus.QUARANTINED.value
    ver.scan_status = ingest_res.scan_status
    ver.scan_signature = ingest_res.scan_signature
    ver.storage_key = ingest_res.storage_key
    db_session.commit()

    assert (
        upload_client.get(
            f"/v1/assets/{info['asset_id']}/download",
            headers=_headers(token, org_id),
        ).status_code
        == 403
    )


def test_asset_endpoints_enforce_rbac_and_cross_tenant_isolation(
    upload_client: TestClient,
    storage: InMemoryStorageClient,
) -> None:
    owner_token, _ = _register(upload_client, "own@example.com", "Owner")
    viewer_token, _ = _register(upload_client, "view@example.com", "Viewer")
    other_token, other_org = _register(upload_client, "other@example.com", "Other")

    org_id = upload_client.post(
        "/v1/orgs",
        json={"name": "Shared"},
        headers=_headers(owner_token),
    ).json()["id"]
    upload_client.post(
        f"/v1/orgs/{org_id}/members",
        json={"email": "view@example.com", "role": OrgRole.VIEWER.value},
        headers=_headers(owner_token),
    )

    project_id = _create_project(upload_client, owner_token, org_id)
    init_resp = upload_client.post(
        f"/v1/projects/{project_id}/assets:initUpload",
        json={"filename": "mesh.glb", "size_bytes": 128},
        headers=_headers(owner_token, org_id),
    )
    assert init_resp.status_code == 201
    asset_id = init_resp.json()["asset_id"]
    version_id = init_resp.json()["version_id"]
    storage.put_part(init_resp.json()["upload_id"], 1, _make_glb_bytes())

    # Viewer can read but cannot mutate uploads
    assert (
        upload_client.get(
            f"/v1/projects/{project_id}/assets",
            headers=_headers(viewer_token, org_id),
        ).status_code
        == 200
    )
    assert (
        upload_client.get(
            f"/v1/assets/{asset_id}", headers=_headers(viewer_token, org_id)
        ).status_code
        == 200
    )
    assert (
        upload_client.post(
            f"/v1/projects/{project_id}/assets:initUpload",
            json={"filename": "nope.glb", "size_bytes": 128},
            headers=_headers(viewer_token, org_id),
        ).status_code
        == 403
    )
    assert (
        upload_client.post(
            f"/v1/assets/{asset_id}:resumeUpload",
            json={"version_id": version_id},
            headers=_headers(viewer_token, org_id),
        ).status_code
        == 403
    )
    assert (
        upload_client.post(
            f"/v1/assets/{asset_id}:completeUpload",
            json={"version_id": version_id, "parts": [{"part_number": 1, "etag": "e1"}]},
            headers=_headers(viewer_token, org_id),
        ).status_code
        == 403
    )

    # Cross-tenant user gets 403 via X-Org-Id impersonation and 404 under their own org
    assert (
        upload_client.get(
            f"/v1/assets/{asset_id}", headers=_headers(other_token, org_id)
        ).status_code
        == 403
    )
    for method, path, body in [
        (
            "POST",
            f"/v1/projects/{project_id}/assets:initUpload",
            {"filename": "x.glb", "size_bytes": 10},
        ),
        ("POST", f"/v1/assets/{asset_id}:resumeUpload", {"version_id": version_id}),
        (
            "POST",
            f"/v1/assets/{asset_id}:completeUpload",
            {"version_id": version_id, "parts": [{"part_number": 1, "etag": "e1"}]},
        ),
        ("GET", f"/v1/projects/{project_id}/assets", None),
        ("GET", f"/v1/assets/{asset_id}", None),
        ("GET", f"/v1/assets/{asset_id}/versions", None),
        ("GET", f"/v1/assets/{asset_id}/download", None),
    ]:
        resp = upload_client.request(
            method, path, json=body, headers=_headers(other_token, other_org)
        )
        assert resp.status_code == 404

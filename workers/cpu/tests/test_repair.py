"""Tests for non-destructive CPU worker mesh repair creating new asset versions (P2-07)."""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field
from typing import Any

from botocore.exceptions import ClientError
from PIL import Image

from cpu_worker.tasks.canonicalize import canonicalize_asset_bytes
from cpu_worker.tasks.repair import run_repair_s3
from meshcore.analysis import AnalysisReport
from meshcore.serializers import deserialize_canonical_bytes


@dataclass
class _FakeBody:
    data: bytes

    def read(self) -> bytes:
        return self.data


@dataclass
class _FakeS3:
    objects: dict[str, bytes] = field(default_factory=dict)

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        _ = Bucket
        if Key not in self.objects:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "Not found"}},
                "GetObject",
            )
        return {"Body": _FakeBody(self.objects[Key])}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
    ) -> dict[str, Any]:
        _ = (Bucket, ContentType)
        self.objects[Key] = Body
        return {"ETag": "fake"}


def test_run_repair_s3_creates_new_version_and_preserves_original() -> None:
    # Open cube with loose floating triangle and coincident vertex
    obj_bytes = (
        b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        b"v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
        b"v 5 0 0\nv 5.1 0 0\nv 5 0.1 0\n"
        b"f 1 3 2\nf 1 4 3\n"
        b"f 1 2 6\nf 1 6 5\n"
        b"f 2 3 7\nf 2 7 6\n"
        b"f 3 4 8\nf 3 8 7\n"
        b"f 4 1 5\nf 4 5 8\n"
        b"f 9 10 11\n"
    )
    v1_out = canonicalize_asset_bytes(obj_bytes, source_format="obj", source_units="meters")

    v1_orig_key = "org/proj/asset/v1/original.obj"
    v1_npz_key = "org/proj/asset/v1/canonical.npz"
    v1_json_key = "org/proj/asset/v1/canonical.json"

    s3 = _FakeS3(
        objects={
            v1_orig_key: obj_bytes,
            v1_npz_key: v1_out.canonical_npz,
            v1_json_key: v1_out.canonical_json,
        }
    )

    result = run_repair_s3(
        s3,
        bucket="ai3d-assets",
        asset_id="asset-1",
        source_version_id="ver-1",
        target_version_id="ver-2",
        source_canonical_npz_key=v1_npz_key,
        source_canonical_json_key=v1_json_key,
        target_prefix="org/proj/asset/v2",
    )

    # Original v1 keys stay byte-identical
    assert s3.objects[v1_orig_key] == obj_bytes
    assert s3.objects[v1_npz_key] == v1_out.canonical_npz
    assert s3.objects[v1_json_key] == v1_out.canonical_json

    # New v2 artifacts exist and pass validation
    assert result["canonical_npz_key"] == "org/proj/asset/v2/canonical.npz"
    assert result["after_sha256"] != result["before_sha256"]
    repaired_mesh = deserialize_canonical_bytes(
        s3.objects["org/proj/asset/v2/canonical.npz"],
        s3.objects["org/proj/asset/v2/canonical.json"],
    )
    assert repaired_mesh.meta.sha256 == result["after_sha256"]
    assert struct.unpack("<I", s3.objects["org/proj/asset/v2/preview.glb"][:4])[0] == 0x46546C67

    with Image.open(io.BytesIO(s3.objects["org/proj/asset/v2/thumbnail.webp"])) as img:
        assert img.format == "WEBP"
        assert img.size == (512, 512)

    analysis = AnalysisReport.from_json(s3.objects["org/proj/asset/v2/analysis.json"].decode())
    assert analysis.topology.is_watertight is True
    assert analysis.topology.connected_components == 1
    assert analysis.rig_readiness.score >= 85

    changelog = json.loads(s3.objects["org/proj/asset/v2/repair_changelog.json"].decode())
    assert changelog["after_score"] >= changelog["before_score"]
    assert any(c["applied"] for c in changelog["changes"])

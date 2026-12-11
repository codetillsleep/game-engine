"""Tests for CPU worker canonicalization pipeline (P1-17)."""

from __future__ import annotations

import io
import struct

from PIL import Image

from cpu_worker.tasks.canonicalize import canonicalize_asset_bytes
from meshcore.serializers import deserialize_canonical_bytes


def test_canonicalize_asset_bytes_produces_all_artifacts() -> None:
    obj_bytes = b"v 0 0 0\nv 100 0 0\nv 0 100 0\nf 1 2 3\n"
    out = canonicalize_asset_bytes(
        obj_bytes,
        source_format="obj",
        source_units="cm",
        source_up="+Y",
    )

    mesh = deserialize_canonical_bytes(out.canonical_npz, out.canonical_json)
    assert mesh.meta.sha256 == out.meta.sha256
    assert abs(mesh.meta.bbox_max[0] - 1.0) < 1e-5
    assert struct.unpack("<I", out.preview_glb[:4])[0] == 0x46546C67

    with Image.open(io.BytesIO(out.thumbnail_webp)) as img:
        assert img.format == "WEBP"
        assert img.size == (512, 512)

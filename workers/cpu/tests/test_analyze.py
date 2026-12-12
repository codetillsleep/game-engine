"""Tests for auto-analysis during canonicalization and S3-cached analysis task (P2-05)."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

from botocore.exceptions import ClientError

import cpu_worker.tasks.analyze as analyze_module
from cpu_worker.tasks.analyze import analyze_canonical_bytes, run_cached_analysis_s3
from cpu_worker.tasks.canonicalize import canonicalize_asset_bytes
from meshcore.analysis import ANALYSIS_PIPELINE_VERSION, ANALYSIS_SCHEMA_VERSION, AnalysisReport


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


def test_canonicalize_auto_generates_analysis_report() -> None:
    obj_bytes = (
        b"v 0 0 0\n"
        b"v 1 0 0\n"
        b"v 1 1 0\n"
        b"v 0 1 0\n"
        b"v 0 0 1\n"
        b"v 1 0 1\n"
        b"v 1 1 1\n"
        b"v 0 1 1\n"
        b"f 1 3 2\nf 1 4 3\n"
        b"f 5 6 7\nf 5 7 8\n"
        b"f 1 2 6\nf 1 6 5\n"
        b"f 2 3 7\nf 2 7 6\n"
        b"f 3 4 8\nf 3 8 7\n"
        b"f 4 1 5\nf 4 5 8\n"
    )
    out = canonicalize_asset_bytes(obj_bytes, source_format="obj", source_units="meters")
    report = AnalysisReport.from_json(out.analysis_json.decode("utf-8"))

    assert report.schema_version == ANALYSIS_SCHEMA_VERSION
    assert report.pipeline_version == ANALYSIS_PIPELINE_VERSION
    assert report.input_sha256 == out.meta.sha256
    assert report.topology.vertex_count == 8
    assert report.topology.face_count == 12
    assert report.topology.is_watertight is True
    assert report.topology.genus == 0


def test_run_cached_analysis_hits_cache_and_respects_force(monkeypatch: Any) -> None:
    obj_bytes = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    out = canonicalize_asset_bytes(obj_bytes, source_format="obj", source_units="meters")

    s3 = _FakeS3(
        objects={
            "org/proj/asset/v1/canonical.npz": out.canonical_npz,
            "org/proj/asset/v1/canonical.json": out.canonical_json,
        }
    )

    call_count = 0
    real_analyze = analyze_canonical_bytes

    def _counting_analyze(
        canonical_npz: bytes,
        canonical_json: bytes,
        *,
        pipeline_version: str = ANALYSIS_PIPELINE_VERSION,
    ) -> AnalysisReport:
        nonlocal call_count
        call_count += 1
        return real_analyze(canonical_npz, canonical_json, pipeline_version=pipeline_version)

    monkeypatch.setattr(analyze_module, "analyze_canonical_bytes", _counting_analyze)

    # First run: cache miss -> computes and uploads analysis.json
    res1 = run_cached_analysis_s3(
        s3,
        bucket="ai3d-assets",
        asset_id="asset-1",
        version_id="ver-1",
        canonical_npz_key="org/proj/asset/v1/canonical.npz",
        canonical_json_key="org/proj/asset/v1/canonical.json",
        analysis_key="org/proj/asset/v1/analysis.json",
        input_sha256=out.meta.sha256,
    )
    assert res1["cached"] is False
    assert call_count == 1
    assert "org/proj/asset/v1/analysis.json" in s3.objects

    # Second run with same sha256 + pipeline_version: cache hit -> zero recomputation
    res2 = run_cached_analysis_s3(
        s3,
        bucket="ai3d-assets",
        asset_id="asset-1",
        version_id="ver-1",
        canonical_npz_key="org/proj/asset/v1/canonical.npz",
        canonical_json_key="org/proj/asset/v1/canonical.json",
        analysis_key="org/proj/asset/v1/analysis.json",
        input_sha256=out.meta.sha256,
    )
    assert res2["cached"] is True
    assert call_count == 1

    # Third run with force=True: bypasses cache and recomputes
    res3 = run_cached_analysis_s3(
        s3,
        bucket="ai3d-assets",
        asset_id="asset-1",
        version_id="ver-1",
        canonical_npz_key="org/proj/asset/v1/canonical.npz",
        canonical_json_key="org/proj/asset/v1/canonical.json",
        analysis_key="org/proj/asset/v1/analysis.json",
        input_sha256=out.meta.sha256,
        force=True,
    )
    assert res3["cached"] is False
    assert call_count == 2
    assert isinstance(io.BytesIO(s3.objects["org/proj/asset/v1/analysis.json"]).read(), bytes)

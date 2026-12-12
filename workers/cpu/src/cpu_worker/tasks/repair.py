"""Automated reversible mesh repair tasks creating new immutable asset versions (P2-07)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

import boto3
from opentelemetry import trace

from cpu_worker.celery_app import celery_app
from cpu_worker.observability import extract_trace_context
from meshcore.canonical import CanonicalMeta
from meshcore.repair import RepairOpName, repair_mesh
from meshcore.serializers import (
    deserialize_canonical_bytes,
    export_preview_glb,
    render_thumbnail_webp,
    serialize_canonical_bytes,
)


class RepairObjectStore(Protocol):
    """Minimal S3-compatible protocol for reading source canonicals and writing new version."""

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        """Fetch an object dict containing a readable Body stream."""

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
    ) -> Any:
        """Store object bytes at Key."""


@dataclass(frozen=True)
class RepairArtifacts:
    """Generated repaired version artifacts and audit changelog (source untouched)."""

    canonical_npz: bytes
    canonical_json: bytes
    preview_glb: bytes
    thumbnail_webp: bytes
    analysis_json: bytes
    changelog_json: bytes
    before_sha256: str
    after_sha256: str
    meta: CanonicalMeta


def repair_canonical_bytes(
    canonical_npz: bytes,
    canonical_json: bytes,
    *,
    operations: list[RepairOpName] | tuple[RepairOpName, ...] | None = None,
    max_hole_edges: int = 16,
    min_component_face_ratio: float = 0.05,
) -> RepairArtifacts:
    """Repair deserialized CanonicalMesh without altering source data and render artifacts."""
    mesh = deserialize_canonical_bytes(canonical_npz, canonical_json)
    result = repair_mesh(
        mesh,
        operations=operations,
        max_hole_edges=max_hole_edges,
        min_component_face_ratio=min_component_face_ratio,
    )
    out_npz, out_json = serialize_canonical_bytes(result.mesh)
    preview_glb = export_preview_glb(result.mesh)
    thumbnail_webp = render_thumbnail_webp(result.mesh, size=512)
    analysis_json = result.after_report.to_json().encode("utf-8")
    changelog_json = json.dumps(result.changelog_dict(), indent=2, sort_keys=True).encode("utf-8")

    return RepairArtifacts(
        canonical_npz=out_npz,
        canonical_json=out_json,
        preview_glb=preview_glb,
        thumbnail_webp=thumbnail_webp,
        analysis_json=analysis_json,
        changelog_json=changelog_json,
        before_sha256=result.before_sha256,
        after_sha256=result.after_sha256,
        meta=result.mesh.meta,
    )


def run_repair_s3(
    s3: RepairObjectStore,
    *,
    bucket: str,
    asset_id: str,
    source_version_id: str,
    target_version_id: str,
    source_canonical_npz_key: str,
    source_canonical_json_key: str,
    target_prefix: str,
    operations: list[RepairOpName] | tuple[RepairOpName, ...] | None = None,
    max_hole_edges: int = 16,
    min_component_face_ratio: float = 0.05,
) -> dict[str, Any]:
    """Read source canonical artifacts, run repair, and store a new version under target_prefix."""
    src_npz = s3.get_object(Bucket=bucket, Key=source_canonical_npz_key)["Body"].read()
    src_json = s3.get_object(Bucket=bucket, Key=source_canonical_json_key)["Body"].read()

    artifacts = repair_canonical_bytes(
        src_npz,
        src_json,
        operations=operations,
        max_hole_edges=max_hole_edges,
        min_component_face_ratio=min_component_face_ratio,
    )

    clean_prefix = target_prefix.rstrip("/")
    npz_key = f"{clean_prefix}/canonical.npz"
    json_key = f"{clean_prefix}/canonical.json"
    preview_key = f"{clean_prefix}/preview.glb"
    thumb_key = f"{clean_prefix}/thumbnail.webp"
    analysis_key = f"{clean_prefix}/analysis.json"
    changelog_key = f"{clean_prefix}/repair_changelog.json"

    s3.put_object(Bucket=bucket, Key=npz_key, Body=artifacts.canonical_npz)
    s3.put_object(
        Bucket=bucket,
        Key=json_key,
        Body=artifacts.canonical_json,
        ContentType="application/json",
    )
    s3.put_object(
        Bucket=bucket,
        Key=preview_key,
        Body=artifacts.preview_glb,
        ContentType="model/gltf-binary",
    )
    s3.put_object(
        Bucket=bucket,
        Key=thumb_key,
        Body=artifacts.thumbnail_webp,
        ContentType="image/webp",
    )
    s3.put_object(
        Bucket=bucket,
        Key=analysis_key,
        Body=artifacts.analysis_json,
        ContentType="application/json",
    )
    s3.put_object(
        Bucket=bucket,
        Key=changelog_key,
        Body=artifacts.changelog_json,
        ContentType="application/json",
    )

    return {
        "asset_id": asset_id,
        "source_version_id": source_version_id,
        "target_version_id": target_version_id,
        "before_sha256": artifacts.before_sha256,
        "after_sha256": artifacts.after_sha256,
        "canonical_npz_key": npz_key,
        "canonical_json_key": json_key,
        "preview_glb_key": preview_key,
        "thumbnail_webp_key": thumb_key,
        "analysis_json_key": analysis_key,
        "changelog_json_key": changelog_key,
    }


@celery_app.task(name="cpu_worker.tasks.repair_asset", bind=True)
def repair_asset(
    self: Any,
    *,
    asset_id: str,
    source_version_id: str,
    target_version_id: str,
    source_canonical_npz_key: str,
    source_canonical_json_key: str,
    target_prefix: str,
    operations: list[RepairOpName] | None = None,
    max_hole_edges: int = 16,
    min_component_face_ratio: float = 0.05,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Celery task: non-destructive mesh repair writing a new immutable asset version."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("cpu_worker.repair_asset", context=ctx):
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin_change_me"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )
        bucket = os.getenv("S3_BUCKET", "ai3d-assets")
        result = run_repair_s3(
            s3,
            bucket=bucket,
            asset_id=asset_id,
            source_version_id=source_version_id,
            target_version_id=target_version_id,
            source_canonical_npz_key=source_canonical_npz_key,
            source_canonical_json_key=source_canonical_json_key,
            target_prefix=target_prefix,
            operations=operations,
            max_hole_edges=max_hole_edges,
            min_component_face_ratio=min_component_face_ratio,
        )
        if job_id is not None:
            result["job_id"] = job_id
        return result

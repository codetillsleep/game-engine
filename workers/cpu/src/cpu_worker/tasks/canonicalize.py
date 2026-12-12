"""Canonicalization task producing canonical.npz, canonical.json, preview.glb, thumbnail.webp."""

from __future__ import annotations

import os
import posixpath
from dataclasses import dataclass
from typing import Any

import boto3
from opentelemetry import trace

from cpu_worker.celery_app import celery_app
from cpu_worker.observability import extract_trace_context
from meshcore.analysis import analyze_mesh
from meshcore.canonical import CanonicalMeta
from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from meshcore.serializers import (
    export_preview_glb,
    render_thumbnail_webp,
    serialize_canonical_bytes,
)


@dataclass(frozen=True)
class CanonicalizeOutput:
    """Generated canonical artifacts and metadata (original file kept untouched)."""

    canonical_npz: bytes
    canonical_json: bytes
    preview_glb: bytes
    thumbnail_webp: bytes
    analysis_json: bytes
    meta: CanonicalMeta


def canonicalize_asset_bytes(
    data: bytes,
    *,
    source_format: str,
    source_units: str = "meters",
    source_up: str | None = None,
) -> CanonicalizeOutput:
    """Parse, normalize to CanonicalMesh, and generate preview.glb + 512px WebP thumbnail."""
    fmt = SupportedFormat(source_format.strip().lower())
    mesh = parse_mesh_bytes(
        data,
        source_format=fmt,
        source_units=source_units,
        source_up=source_up,
    )
    canonical_npz, canonical_json = serialize_canonical_bytes(mesh)
    preview_glb = export_preview_glb(mesh)
    thumbnail_webp = render_thumbnail_webp(mesh, size=512)
    analysis_report = analyze_mesh(mesh)
    analysis_json = analysis_report.to_json().encode("utf-8")
    return CanonicalizeOutput(
        canonical_npz=canonical_npz,
        canonical_json=canonical_json,
        preview_glb=preview_glb,
        thumbnail_webp=thumbnail_webp,
        analysis_json=analysis_json,
        meta=mesh.meta,
    )


@celery_app.task(name="cpu_worker.tasks.canonicalize_asset", bind=True)
def canonicalize_asset(
    self: Any,
    *,
    asset_id: str,
    version_id: str,
    storage_key: str,
    source_format: str,
    source_units: str = "meters",
    source_up: str | None = None,
) -> dict[str, Any]:
    """Celery task: canonicalize stored original asset and upload artifacts."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("cpu_worker.canonicalize_asset", context=ctx):
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin_change_me"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )
        bucket = os.getenv("S3_BUCKET", "ai3d-assets")
        raw_bytes = s3.get_object(Bucket=bucket, Key=storage_key)["Body"].read()

        out = canonicalize_asset_bytes(
            raw_bytes,
            source_format=source_format,
            source_units=source_units,
            source_up=source_up,
        )
        base_dir = posixpath.dirname(storage_key)
        npz_key = f"{base_dir}/canonical.npz"
        json_key = f"{base_dir}/canonical.json"
        preview_key = f"{base_dir}/preview.glb"
        thumb_key = f"{base_dir}/thumbnail.webp"
        analysis_key = f"{base_dir}/analysis.json"

        s3.put_object(Bucket=bucket, Key=npz_key, Body=out.canonical_npz)
        s3.put_object(
            Bucket=bucket,
            Key=json_key,
            Body=out.canonical_json,
            ContentType="application/json",
        )
        s3.put_object(
            Bucket=bucket,
            Key=preview_key,
            Body=out.preview_glb,
            ContentType="model/gltf-binary",
        )
        s3.put_object(
            Bucket=bucket,
            Key=thumb_key,
            Body=out.thumbnail_webp,
            ContentType="image/webp",
        )
        s3.put_object(
            Bucket=bucket,
            Key=analysis_key,
            Body=out.analysis_json,
            ContentType="application/json",
        )

        return {
            "asset_id": asset_id,
            "version_id": version_id,
            "sha256": out.meta.sha256,
            "canonical_npz_key": npz_key,
            "canonical_json_key": json_key,
            "preview_glb_key": preview_key,
            "thumbnail_webp_key": thumb_key,
            "analysis_json_key": analysis_key,
        }

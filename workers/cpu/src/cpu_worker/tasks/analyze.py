"""Geometry & topology analysis tasks cached by input hash + pipeline version (P2-05)."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import boto3
from botocore.exceptions import ClientError
from opentelemetry import trace

from cpu_worker.celery_app import celery_app
from cpu_worker.observability import extract_trace_context
from meshcore.analysis import (
    ANALYSIS_PIPELINE_VERSION,
    ANALYSIS_SCHEMA_VERSION,
    AnalysisReport,
    analyze_mesh,
)
from meshcore.serializers import deserialize_canonical_bytes


class ObjectStore(Protocol):
    """Minimal S3-compatible protocol for analysis caching."""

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


def analyze_canonical_bytes(
    canonical_npz: bytes,
    canonical_json: bytes,
    *,
    pipeline_version: str = ANALYSIS_PIPELINE_VERSION,
) -> AnalysisReport:
    """Deserialize CanonicalMesh artifacts and run the versioned analysis pipeline."""
    mesh = deserialize_canonical_bytes(canonical_npz, canonical_json)
    return analyze_mesh(mesh, pipeline_version=pipeline_version)


def _summarize_report(report: AnalysisReport) -> dict[str, Any]:
    """Return compact summary metrics for task/job output_refs."""
    return {
        "vertex_count": report.topology.vertex_count,
        "face_count": report.topology.face_count,
        "edge_count": report.topology.edge_count,
        "connected_components": report.topology.connected_components,
        "is_manifold": report.topology.is_manifold,
        "is_watertight": report.topology.is_watertight,
        "genus": report.topology.genus,
        "symmetry_score": report.geometry.symmetry_score,
        "surface_area": report.geometry.surface_area,
    }


def _try_load_cached_report(
    s3: ObjectStore,
    *,
    bucket: str,
    analysis_key: str,
    input_sha256: str,
    pipeline_version: str,
) -> AnalysisReport | None:
    """Return cached AnalysisReport if present and matching input hash + pipeline version."""
    try:
        raw_bytes = s3.get_object(Bucket=bucket, Key=analysis_key)["Body"].read()
    except (ClientError, KeyError, FileNotFoundError):
        return None

    try:
        decoded = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else str(raw_bytes)
        report = AnalysisReport.from_json(decoded)
    except (UnicodeDecodeError, ValueError, KeyError, json.JSONDecodeError):
        return None

    if (
        report.input_sha256 == input_sha256
        and report.pipeline_version == pipeline_version
        and report.schema_version == ANALYSIS_SCHEMA_VERSION
    ):
        return report
    return None


def run_cached_analysis_s3(
    s3: ObjectStore,
    *,
    bucket: str,
    asset_id: str,
    version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    analysis_key: str,
    input_sha256: str,
    pipeline_version: str = ANALYSIS_PIPELINE_VERSION,
    force: bool = False,
) -> dict[str, Any]:
    """Execute or return cached AnalysisReport stored at analysis_key in S3."""
    if not force:
        cached_report = _try_load_cached_report(
            s3,
            bucket=bucket,
            analysis_key=analysis_key,
            input_sha256=input_sha256,
            pipeline_version=pipeline_version,
        )
        if cached_report is not None:
            return {
                "asset_id": asset_id,
                "version_id": version_id,
                "analysis_key": analysis_key,
                "input_sha256": cached_report.input_sha256,
                "pipeline_version": cached_report.pipeline_version,
                "schema_version": cached_report.schema_version,
                "cached": True,
                "compute_time_ms": cached_report.compute_time_ms,
                "summary": _summarize_report(cached_report),
            }

    canonical_npz = s3.get_object(Bucket=bucket, Key=canonical_npz_key)["Body"].read()
    canonical_json = s3.get_object(Bucket=bucket, Key=canonical_json_key)["Body"].read()
    report = analyze_canonical_bytes(
        canonical_npz,
        canonical_json,
        pipeline_version=pipeline_version,
    )
    s3.put_object(
        Bucket=bucket,
        Key=analysis_key,
        Body=report.to_json().encode("utf-8"),
        ContentType="application/json",
    )
    return {
        "asset_id": asset_id,
        "version_id": version_id,
        "analysis_key": analysis_key,
        "input_sha256": report.input_sha256,
        "pipeline_version": report.pipeline_version,
        "schema_version": report.schema_version,
        "cached": False,
        "compute_time_ms": report.compute_time_ms,
        "summary": _summarize_report(report),
    }


@celery_app.task(name="cpu_worker.tasks.analyze_asset", bind=True)
def analyze_asset(
    self: Any,
    *,
    asset_id: str,
    version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    analysis_key: str,
    input_sha256: str,
    pipeline_version: str = ANALYSIS_PIPELINE_VERSION,
    force: bool = False,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Celery task: run cached geometry & topology analysis on canonical artifacts (P2-05)."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("cpu_worker.analyze_asset", context=ctx):
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin_change_me"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )
        bucket = os.getenv("S3_BUCKET", "ai3d-assets")
        result = run_cached_analysis_s3(
            s3,
            bucket=bucket,
            asset_id=asset_id,
            version_id=version_id,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
            analysis_key=analysis_key,
            input_sha256=input_sha256,
            pipeline_version=pipeline_version,
            force=force,
        )
        if job_id is not None:
            result["job_id"] = job_id
        return result

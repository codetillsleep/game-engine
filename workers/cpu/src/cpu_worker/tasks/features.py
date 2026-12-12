"""Online ML feature extraction tasks cached in S3 under Section 5.7 keys (P2-14, P2-15)."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import boto3
from botocore.exceptions import ClientError
from opentelemetry import trace

from cpu_worker.celery_app import celery_app
from cpu_worker.observability import extract_trace_context
from meshcore.features import (
    FEATURE_PIPELINE_VERSION,
    FEATURE_SCHEMA_VERSION,
    FeatureBundle,
    FeatureMetadata,
    FeatureObject,
    VoxelMode,
    build_feature_bundle,
    deserialize_feature_bytes,
    feature_storage_keys,
    parse_feature_metadata_bytes,
    serialize_feature_bytes,
)
from meshcore.serializers import deserialize_canonical_bytes


class ObjectStore(Protocol):
    """Minimal S3-compatible protocol for feature caching."""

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


def extract_features_online(
    canonical_npz: bytes,
    canonical_json: bytes,
    *,
    seed: int = 0,
    num_points: int = 2048,
    knn_k: int = 8,
    voxel_resolution: int = 64,
    voxel_mode: VoxelMode = "occupancy",
    voxel_truncation: int = 3,
) -> FeatureBundle:
    """Deserialize CanonicalMesh and extract deterministic meshcore features."""
    mesh = deserialize_canonical_bytes(canonical_npz, canonical_json)
    return build_feature_bundle(
        mesh,
        seed=seed,
        num_points=num_points,
        knn_k=knn_k,
        voxel_resolution=voxel_resolution,
        voxel_mode=voxel_mode,
        voxel_truncation=voxel_truncation,
    )


def _matches_expected_params(
    name: str,
    meta: FeatureMetadata,
    *,
    input_sha256: str,
    seed: int,
    num_points: int,
    knn_k: int,
    voxel_resolution: int,
    voxel_mode: VoxelMode,
    voxel_truncation: int,
) -> bool:
    if (
        meta.input_sha256 != input_sha256
        or meta.schema_version != FEATURE_SCHEMA_VERSION
        or meta.pipeline_version != FEATURE_PIPELINE_VERSION
        or meta.seed != seed
    ):
        return False

    if name == "point_cloud":
        return meta.params.get("num_points") == num_points
    if name == "mesh_graph":
        return meta.params.get("knn_k") == knn_k
    if name == "voxel_grid":
        return (
            meta.params.get("resolution") == voxel_resolution
            and meta.params.get("mode") == voxel_mode
            and meta.params.get("truncation_voxels") == voxel_truncation
        )
    return False


def _try_load_cached_features(
    s3: ObjectStore,
    *,
    bucket: str,
    org_id: str,
    project_id: str,
    asset_id: str,
    version_id: str,
    input_sha256: str,
    seed: int,
    num_points: int,
    knn_k: int,
    voxel_resolution: int,
    voxel_mode: VoxelMode,
    voxel_truncation: int,
) -> dict[str, tuple[str, str]] | None:
    keys_by_name: dict[str, tuple[str, str]] = {}
    for name in ("point_cloud", "mesh_graph", "voxel_grid"):
        npz_key, meta_key = feature_storage_keys(
            org_id,
            project_id,
            asset_id,
            version_id,
            name,
            metadata_format="json",
        )
        try:
            meta_bytes = s3.get_object(Bucket=bucket, Key=meta_key)["Body"].read()
            npz_bytes = s3.get_object(Bucket=bucket, Key=npz_key)["Body"].read()
            meta = parse_feature_metadata_bytes(meta_bytes, metadata_format="json")
            if not _matches_expected_params(
                name,
                meta,
                input_sha256=input_sha256,
                seed=seed,
                num_points=num_points,
                knn_k=knn_k,
                voxel_resolution=voxel_resolution,
                voxel_mode=voxel_mode,
                voxel_truncation=voxel_truncation,
            ):
                return None
            deserialize_feature_bytes(npz_bytes, meta_bytes, metadata_format="json")
        except (ClientError, KeyError, FileNotFoundError, ValueError, json.JSONDecodeError):
            return None
        keys_by_name[name] = (npz_key, meta_key)
    return keys_by_name


def run_feature_extraction_s3(
    s3: ObjectStore,
    *,
    bucket: str,
    org_id: str,
    project_id: str,
    asset_id: str,
    version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    input_sha256: str,
    seed: int = 0,
    num_points: int = 2048,
    knn_k: int = 8,
    voxel_resolution: int = 64,
    voxel_mode: VoxelMode = "occupancy",
    voxel_truncation: int = 3,
    force: bool = False,
) -> dict[str, Any]:
    """Extract and store online ML features under Section 5.7 S3 feature keys."""
    if not force:
        cached_keys = _try_load_cached_features(
            s3,
            bucket=bucket,
            org_id=org_id,
            project_id=project_id,
            asset_id=asset_id,
            version_id=version_id,
            input_sha256=input_sha256,
            seed=seed,
            num_points=num_points,
            knn_k=knn_k,
            voxel_resolution=voxel_resolution,
            voxel_mode=voxel_mode,
            voxel_truncation=voxel_truncation,
        )
        if cached_keys is not None:
            return {
                "asset_id": asset_id,
                "version_id": version_id,
                "input_sha256": input_sha256,
                "schema_version": FEATURE_SCHEMA_VERSION,
                "pipeline_version": FEATURE_PIPELINE_VERSION,
                "seed": seed,
                "cached": True,
                "feature_keys": {
                    k: {"npz_key": v[0], "meta_key": v[1]} for k, v in cached_keys.items()
                },
            }

    canonical_npz = s3.get_object(Bucket=bucket, Key=canonical_npz_key)["Body"].read()
    canonical_json = s3.get_object(Bucket=bucket, Key=canonical_json_key)["Body"].read()
    bundle = extract_features_online(
        canonical_npz,
        canonical_json,
        seed=seed,
        num_points=num_points,
        knn_k=knn_k,
        voxel_resolution=voxel_resolution,
        voxel_mode=voxel_mode,
        voxel_truncation=voxel_truncation,
    )

    artifacts: dict[str, FeatureObject] = {
        "point_cloud": bundle.point_cloud,
        "mesh_graph": bundle.mesh_graph,
        "voxel_grid": bundle.voxel_grid,
    }
    feature_keys: dict[str, dict[str, str]] = {}
    for name, feat in artifacts.items():
        npz_bytes, meta_bytes = serialize_feature_bytes(feat, metadata_format="json")
        npz_key, meta_key = feature_storage_keys(
            org_id,
            project_id,
            asset_id,
            version_id,
            name,
            metadata_format="json",
        )
        s3.put_object(
            Bucket=bucket,
            Key=npz_key,
            Body=npz_bytes,
            ContentType="application/octet-stream",
        )
        s3.put_object(
            Bucket=bucket,
            Key=meta_key,
            Body=meta_bytes,
            ContentType="application/json",
        )
        feature_keys[name] = {"npz_key": npz_key, "meta_key": meta_key}

    return {
        "asset_id": asset_id,
        "version_id": version_id,
        "input_sha256": bundle.point_cloud.input_sha256,
        "schema_version": FEATURE_SCHEMA_VERSION,
        "pipeline_version": FEATURE_PIPELINE_VERSION,
        "seed": seed,
        "cached": False,
        "feature_keys": feature_keys,
    }


@celery_app.task(name="cpu_worker.tasks.extract_features", bind=True)
def extract_features(
    self: Any,
    *,
    org_id: str,
    project_id: str,
    asset_id: str,
    version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    input_sha256: str,
    seed: int = 0,
    num_points: int = 2048,
    knn_k: int = 8,
    voxel_resolution: int = 64,
    voxel_mode: VoxelMode = "occupancy",
    voxel_truncation: int = 3,
    force: bool = False,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Celery task: extract deterministic ML features on canonical artifacts (P2-14, P2-15)."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("cpu_worker.extract_features", context=ctx):
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin_change_me"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )
        bucket = os.getenv("S3_BUCKET", "ai3d-assets")
        result = run_feature_extraction_s3(
            s3,
            bucket=bucket,
            org_id=org_id,
            project_id=project_id,
            asset_id=asset_id,
            version_id=version_id,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
            input_sha256=input_sha256,
            seed=seed,
            num_points=num_points,
            knn_k=knn_k,
            voxel_resolution=voxel_resolution,
            voxel_mode=voxel_mode,
            voxel_truncation=voxel_truncation,
            force=force,
        )
        if job_id is not None:
            result["job_id"] = job_id
        return result

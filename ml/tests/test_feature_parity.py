"""Offline vs online meshcore feature parity and caching tests (P2-14, P2-15)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from botocore.exceptions import ClientError
from ml.dataset.features import extract_features_offline

from cpu_worker.tasks.canonicalize import canonicalize_asset_bytes  # type: ignore[import-untyped]
from cpu_worker.tasks.features import run_feature_extraction_s3  # type: ignore[import-untyped]
from meshcore.features import (
    MeshGraphFeature,
    PointCloudFeature,
    VoxelGridFeature,
    build_feature_metadata,
    deserialize_feature_bytes,
    load_feature,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO_ROOT / "tests" / "golden_meshes"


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


def test_offline_vs_online_feature_parity_within_1e6(tmp_path: Path) -> None:
    golden_files = ("humanoid_proxy.glb", "sphere_r1.glb", "torus_g1.glb")
    for filename in golden_files:
        raw_bytes = (GOLDEN_DIR / filename).read_bytes()
        canon = canonicalize_asset_bytes(raw_bytes, source_format="glb")

        # Offline pipeline writes CanonicalMesh + YAML-annotated features to disk.
        case_dir = tmp_path / filename.removesuffix(".glb")
        case_dir.mkdir(parents=True, exist_ok=True)
        canon_npz_path = case_dir / "canonical.npz"
        canon_json_path = case_dir / "canonical.json"
        canon_npz_path.write_bytes(canon.canonical_npz)
        canon_json_path.write_bytes(canon.canonical_json)

        offline_paths = extract_features_offline(
            canon_npz_path,
            canon_json_path,
            case_dir / "features",
            metadata_format="yaml",
            seed=123,
            num_points=2048,
            knn_k=8,
            voxel_resolution=64,
            voxel_mode="sdf",
        )

        # Online worker reads CanonicalMesh from S3 and stores NPZ + JSON features under 5.7 keys.
        s3 = _FakeS3()
        c_npz_key = "org_a/proj_b/asset_c/v1/canonical.npz"
        c_json_key = "org_a/proj_b/asset_c/v1/canonical.json"
        s3.put_object(Bucket="ai3d-assets", Key=c_npz_key, Body=canon.canonical_npz)
        s3.put_object(Bucket="ai3d-assets", Key=c_json_key, Body=canon.canonical_json)

        online_res = run_feature_extraction_s3(
            s3,
            bucket="ai3d-assets",
            org_id="org_a",
            project_id="proj_b",
            asset_id="asset_c",
            version_id="v1",
            canonical_npz_key=c_npz_key,
            canonical_json_key=c_json_key,
            input_sha256=canon.meta.sha256,
            seed=123,
            num_points=2048,
            knn_k=8,
            voxel_resolution=64,
            voxel_mode="sdf",
        )
        assert online_res["cached"] is False

        for name in ("point_cloud", "mesh_graph", "voxel_grid"):
            off_npz, off_meta = offline_paths[name]
            off_feat = load_feature(off_npz, off_meta, metadata_format="yaml")

            on_keys = online_res["feature_keys"][name]
            on_feat = deserialize_feature_bytes(
                s3.objects[on_keys["npz_key"]],
                s3.objects[on_keys["meta_key"]],
                metadata_format="json",
            )

            assert (
                build_feature_metadata(off_feat).arrays_sha256
                == build_feature_metadata(on_feat).arrays_sha256
            )

            if isinstance(off_feat, PointCloudFeature) and isinstance(on_feat, PointCloudFeature):
                assert np.allclose(off_feat.xyz, on_feat.xyz, atol=1e-6, rtol=0.0)
                assert np.allclose(off_feat.normals, on_feat.normals, atol=1e-6, rtol=0.0)
                assert np.allclose(off_feat.curvature, on_feat.curvature, atol=1e-6, rtol=0.0)
                assert np.allclose(off_feat.barycentric, on_feat.barycentric, atol=1e-6, rtol=0.0)
                assert np.array_equal(off_feat.face_ids, on_feat.face_ids)
                assert np.allclose(
                    off_feat.inverse_transform, on_feat.inverse_transform, atol=1e-6, rtol=0.0
                )
            elif isinstance(off_feat, MeshGraphFeature) and isinstance(on_feat, MeshGraphFeature):
                assert np.allclose(
                    off_feat.node_features, on_feat.node_features, atol=1e-6, rtol=0.0
                )
                assert np.allclose(
                    off_feat.edge_features, on_feat.edge_features, atol=1e-6, rtol=0.0
                )
                assert np.array_equal(off_feat.edge_index, on_feat.edge_index)
                assert np.array_equal(off_feat.edge_kind, on_feat.edge_kind)
                assert np.allclose(
                    off_feat.inverse_transform, on_feat.inverse_transform, atol=1e-6, rtol=0.0
                )
            elif isinstance(off_feat, VoxelGridFeature) and isinstance(on_feat, VoxelGridFeature):
                assert np.array_equal(off_feat.coords, on_feat.coords)
                assert np.allclose(off_feat.values, on_feat.values, atol=1e-6, rtol=0.0)
                assert off_feat.resolution == on_feat.resolution
                assert off_feat.mode == on_feat.mode
                assert off_feat.is_signed == on_feat.is_signed
                assert np.allclose(
                    off_feat.inverse_transform, on_feat.inverse_transform, atol=1e-6, rtol=0.0
                )
            else:
                raise AssertionError(
                    f"Mismatched feature types: {type(off_feat)} vs {type(on_feat)}"
                )


def test_online_s3_feature_cache_and_force_recompute() -> None:
    raw_bytes = (GOLDEN_DIR / "cube_unit.glb").read_bytes()
    canon = canonicalize_asset_bytes(raw_bytes, source_format="glb")

    s3 = _FakeS3()
    c_npz_key = "org_1/proj_1/asset_1/v1/canonical.npz"
    c_json_key = "org_1/proj_1/asset_1/v1/canonical.json"
    s3.put_object(Bucket="ai3d-assets", Key=c_npz_key, Body=canon.canonical_npz)
    s3.put_object(Bucket="ai3d-assets", Key=c_json_key, Body=canon.canonical_json)

    first = run_feature_extraction_s3(
        s3,
        bucket="ai3d-assets",
        org_id="org_1",
        project_id="proj_1",
        asset_id="asset_1",
        version_id="v1",
        canonical_npz_key=c_npz_key,
        canonical_json_key=c_json_key,
        input_sha256=canon.meta.sha256,
        seed=42,
    )
    assert first["cached"] is False

    second = run_feature_extraction_s3(
        s3,
        bucket="ai3d-assets",
        org_id="org_1",
        project_id="proj_1",
        asset_id="asset_1",
        version_id="v1",
        canonical_npz_key=c_npz_key,
        canonical_json_key=c_json_key,
        input_sha256=canon.meta.sha256,
        seed=42,
    )
    assert second["cached"] is True

    forced = run_feature_extraction_s3(
        s3,
        bucket="ai3d-assets",
        org_id="org_1",
        project_id="proj_1",
        asset_id="asset_1",
        version_id="v1",
        canonical_npz_key=c_npz_key,
        canonical_json_key=c_json_key,
        input_sha256=canon.meta.sha256,
        seed=42,
        force=True,
    )
    assert forced["cached"] is False

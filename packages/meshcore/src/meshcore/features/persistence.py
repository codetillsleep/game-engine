"""Deterministic NPZ + JSON/YAML metadata persistence for meshcore features (P2-15)."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import yaml
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh
from meshcore.features.mesh_graph import MeshGraphFeature, build_mesh_graph
from meshcore.features.point_cloud import PointCloudFeature, build_point_cloud
from meshcore.features.transforms import FEATURE_SCHEMA_VERSION
from meshcore.features.voxel_grid import VoxelGridFeature, VoxelMode, build_voxel_grid

MetadataFormat = Literal["json", "yaml"]
FeatureTypeName = Literal["point_cloud", "mesh_graph", "voxel_grid"]
FeatureObject = PointCloudFeature | MeshGraphFeature | VoxelGridFeature


@dataclass(frozen=True)
class FeatureMetadata:
    """Sidecar metadata describing serialized feature arrays and integrity hash."""

    feature_type: FeatureTypeName
    schema_version: str
    pipeline_version: str
    input_sha256: str
    seed: int
    params: dict[str, Any]
    array_shapes: dict[str, list[int]]
    array_dtypes: dict[str, str]
    arrays_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to a JSON/YAML-safe dictionary."""
        return {
            "feature_type": self.feature_type,
            "schema_version": self.schema_version,
            "pipeline_version": self.pipeline_version,
            "input_sha256": self.input_sha256,
            "seed": self.seed,
            "params": self.params,
            "array_shapes": self.array_shapes,
            "array_dtypes": self.array_dtypes,
            "arrays_sha256": self.arrays_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureMetadata:
        """Reconstruct and validate FeatureMetadata from parsed JSON/YAML dict."""
        feature_type_raw = str(data["feature_type"])
        if feature_type_raw not in ("point_cloud", "mesh_graph", "voxel_grid"):
            raise ValueError(f"Unsupported feature_type: {feature_type_raw!r}")
        feature_type = cast(FeatureTypeName, feature_type_raw)

        raw_shapes = data["array_shapes"]
        raw_dtypes = data["array_dtypes"]
        raw_params = data.get("params", {})
        if (
            not isinstance(raw_shapes, Mapping)
            or not isinstance(raw_dtypes, Mapping)
            or not isinstance(raw_params, Mapping)
        ):
            raise ValueError("Invalid metadata structure for shapes, dtypes, or params.")

        return cls(
            feature_type=feature_type,
            schema_version=str(data["schema_version"]),
            pipeline_version=str(data["pipeline_version"]),
            input_sha256=str(data["input_sha256"]),
            seed=int(data["seed"]),
            params=dict(raw_params),
            array_shapes={str(k): [int(d) for d in v] for k, v in raw_shapes.items()},
            array_dtypes={str(k): str(v) for k, v in raw_dtypes.items()},
            arrays_sha256=str(data["arrays_sha256"]),
        )


@dataclass(frozen=True)
class FeatureBundle:
    """Complete set of ML feature representations extracted from a CanonicalMesh."""

    point_cloud: PointCloudFeature
    mesh_graph: MeshGraphFeature
    voxel_grid: VoxelGridFeature


def build_feature_bundle(
    mesh: CanonicalMesh,
    *,
    seed: int = 0,
    num_points: int = 2048,
    knn_k: int = 8,
    voxel_resolution: int = 64,
    voxel_mode: VoxelMode = "occupancy",
    voxel_truncation: int = 3,
    voxel_padding: float = 0.05,
    voxel_fill_interior: bool = True,
) -> FeatureBundle:
    """Build point cloud, mesh graph, and voxel grid deterministically with one call."""
    return FeatureBundle(
        point_cloud=build_point_cloud(mesh, num_points=num_points, seed=seed),
        mesh_graph=build_mesh_graph(mesh, knn_k=knn_k, seed=seed),
        voxel_grid=build_voxel_grid(
            mesh,
            resolution=voxel_resolution,
            mode=voxel_mode,
            truncation_voxels=voxel_truncation,
            padding=voxel_padding,
            fill_interior=voxel_fill_interior,
            seed=seed,
        ),
    )


def compute_arrays_sha256(arrays: Mapping[str, NDArray[Any]]) -> str:
    """Compute a deterministic SHA-256 hash over array names, shapes, dtypes, and bytes."""
    hasher = hashlib.sha256()
    for name in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[name])
        header = f"{name}:{arr.dtype.str}:{tuple(arr.shape)}:".encode()
        hasher.update(header)
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def _extract_feature_parts(
    feature: FeatureObject,
) -> tuple[FeatureTypeName, dict[str, NDArray[Any]], dict[str, Any]]:
    if isinstance(feature, PointCloudFeature):
        arrays: dict[str, NDArray[Any]] = {
            "xyz": np.ascontiguousarray(feature.xyz, dtype=np.float32),
            "normals": np.ascontiguousarray(feature.normals, dtype=np.float32),
            "curvature": np.ascontiguousarray(feature.curvature, dtype=np.float32),
            "face_ids": np.ascontiguousarray(feature.face_ids, dtype=np.int32),
            "barycentric": np.ascontiguousarray(feature.barycentric, dtype=np.float32),
            "forward_transform": np.ascontiguousarray(feature.forward_transform, dtype=np.float64),
            "inverse_transform": np.ascontiguousarray(feature.inverse_transform, dtype=np.float64),
        }
        params: dict[str, Any] = {"num_points": int(feature.xyz.shape[0])}
        return "point_cloud", arrays, params

    if isinstance(feature, MeshGraphFeature):
        arrays = {
            "node_features": np.ascontiguousarray(feature.node_features, dtype=np.float32),
            "edge_index": np.ascontiguousarray(feature.edge_index, dtype=np.int32),
            "edge_features": np.ascontiguousarray(feature.edge_features, dtype=np.float32),
            "edge_kind": np.ascontiguousarray(feature.edge_kind, dtype=np.uint8),
            "forward_transform": np.ascontiguousarray(feature.forward_transform, dtype=np.float64),
            "inverse_transform": np.ascontiguousarray(feature.inverse_transform, dtype=np.float64),
        }
        params = {
            "knn_k": int(feature.knn_k),
            "vertex_count": int(feature.node_features.shape[0]),
            "edge_count": int(feature.edge_index.shape[1]),
        }
        return "mesh_graph", arrays, params

    if isinstance(feature, VoxelGridFeature):
        arrays = {
            "coords": np.ascontiguousarray(feature.coords, dtype=np.int32),
            "values": np.ascontiguousarray(feature.values, dtype=np.float32),
            "forward_transform": np.ascontiguousarray(feature.forward_transform, dtype=np.float64),
            "inverse_transform": np.ascontiguousarray(feature.inverse_transform, dtype=np.float64),
        }
        params = {
            "resolution": int(feature.resolution),
            "mode": str(feature.mode),
            "truncation_voxels": int(feature.truncation_voxels),
            "voxel_size_meters": float(feature.voxel_size_meters),
            "is_signed": bool(feature.is_signed),
        }
        return "voxel_grid", arrays, params

    raise TypeError(f"Unsupported feature object: {type(feature)!r}")


def build_feature_metadata(feature: FeatureObject) -> FeatureMetadata:
    """Build verified FeatureMetadata for any feature dataclass."""
    feature_type, arrays, params = _extract_feature_parts(feature)
    return FeatureMetadata(
        feature_type=feature_type,
        schema_version=feature.schema_version,
        pipeline_version=feature.pipeline_version,
        input_sha256=feature.input_sha256,
        seed=feature.seed,
        params=params,
        array_shapes={k: [int(d) for d in v.shape] for k, v in arrays.items()},
        array_dtypes={k: str(v.dtype) for k, v in arrays.items()},
        arrays_sha256=compute_arrays_sha256(arrays),
    )


def serialize_feature_bytes(
    feature: FeatureObject,
    *,
    metadata_format: MetadataFormat = "json",
) -> tuple[bytes, bytes]:
    """Serialize feature arrays to NPZ and metadata to JSON or YAML bytes."""
    if metadata_format not in ("json", "yaml"):
        raise ValueError(f"metadata_format must be 'json' or 'yaml', got {metadata_format!r}.")

    _, arrays, _ = _extract_feature_parts(feature)
    metadata = build_feature_metadata(feature)

    npz_buf = io.BytesIO()
    savez_fn: Any = np.savez_compressed
    savez_fn(npz_buf, **arrays)

    meta_dict = metadata.to_dict()
    if metadata_format == "json":
        meta_bytes = json.dumps(meta_dict, sort_keys=True, indent=2).encode("utf-8")
    else:
        meta_bytes = str(yaml.safe_dump(meta_dict, sort_keys=True)).encode("utf-8")
    return npz_buf.getvalue(), meta_bytes


def parse_feature_metadata_bytes(
    meta_bytes: bytes,
    *,
    metadata_format: MetadataFormat | None = None,
) -> FeatureMetadata:
    """Decode and validate FeatureMetadata from JSON or YAML bytes."""
    decoded = meta_bytes.decode("utf-8")
    if metadata_format == "json" or (metadata_format is None and decoded.lstrip().startswith("{")):
        raw = json.loads(decoded)
    elif metadata_format in ("yaml", None):
        raw = yaml.safe_load(decoded)
    else:
        raise ValueError(f"Unsupported metadata_format: {metadata_format!r}")

    if not isinstance(raw, Mapping):
        raise ValueError("Feature metadata must decode to a mapping.")
    return FeatureMetadata.from_dict(raw)


def deserialize_feature_bytes(
    npz_bytes: bytes,
    meta_bytes: bytes,
    *,
    metadata_format: MetadataFormat | None = None,
) -> FeatureObject:
    """Deserialize and checksum-verify a feature artifact from NPZ + JSON/YAML bytes."""
    metadata = parse_feature_metadata_bytes(meta_bytes, metadata_format=metadata_format)
    if metadata.schema_version != FEATURE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported feature schema_version: {metadata.schema_version}")

    loaded: dict[str, NDArray[Any]] = {}
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as archive:
        for key in sorted(metadata.array_shapes.keys()):
            if key not in archive:
                raise ValueError(f"Missing expected array {key!r} in feature NPZ.")
            arr = np.asarray(archive[key])
            expected_shape = metadata.array_shapes[key]
            if [int(d) for d in arr.shape] != expected_shape:
                raise ValueError(
                    f"Shape mismatch for array {key!r}: expected {expected_shape}, got {arr.shape}."
                )
            loaded[key] = arr

    actual_sha = compute_arrays_sha256(loaded)
    if actual_sha != metadata.arrays_sha256:
        raise ValueError("Feature arrays SHA-256 checksum mismatch.")

    if metadata.feature_type == "point_cloud":
        return PointCloudFeature(
            xyz=loaded["xyz"].astype(np.float32),
            normals=loaded["normals"].astype(np.float32),
            curvature=loaded["curvature"].astype(np.float32),
            face_ids=loaded["face_ids"].astype(np.int32),
            barycentric=loaded["barycentric"].astype(np.float32),
            forward_transform=loaded["forward_transform"].astype(np.float64),
            inverse_transform=loaded["inverse_transform"].astype(np.float64),
            seed=metadata.seed,
            input_sha256=metadata.input_sha256,
            schema_version=metadata.schema_version,
            pipeline_version=metadata.pipeline_version,
        )

    if metadata.feature_type == "mesh_graph":
        return MeshGraphFeature(
            node_features=loaded["node_features"].astype(np.float32),
            edge_index=loaded["edge_index"].astype(np.int32),
            edge_features=loaded["edge_features"].astype(np.float32),
            edge_kind=loaded["edge_kind"].astype(np.uint8),
            forward_transform=loaded["forward_transform"].astype(np.float64),
            inverse_transform=loaded["inverse_transform"].astype(np.float64),
            knn_k=int(metadata.params["knn_k"]),
            seed=metadata.seed,
            input_sha256=metadata.input_sha256,
            schema_version=metadata.schema_version,
            pipeline_version=metadata.pipeline_version,
        )

    mode_raw = str(metadata.params["mode"])
    if mode_raw not in ("occupancy", "sdf"):
        raise ValueError(f"Unsupported voxel mode in metadata: {mode_raw!r}")
    return VoxelGridFeature(
        coords=loaded["coords"].astype(np.int32),
        values=loaded["values"].astype(np.float32),
        resolution=int(metadata.params["resolution"]),
        mode=cast(VoxelMode, mode_raw),
        truncation_voxels=int(metadata.params["truncation_voxels"]),
        voxel_size_meters=float(metadata.params["voxel_size_meters"]),
        is_signed=bool(metadata.params["is_signed"]),
        forward_transform=loaded["forward_transform"].astype(np.float64),
        inverse_transform=loaded["inverse_transform"].astype(np.float64),
        seed=metadata.seed,
        input_sha256=metadata.input_sha256,
        schema_version=metadata.schema_version,
        pipeline_version=metadata.pipeline_version,
    )


def save_feature(
    feature: FeatureObject,
    output_dir: Path,
    *,
    stem: str | None = None,
    metadata_format: MetadataFormat = "json",
) -> tuple[Path, Path]:
    """Save <stem>.npz and <stem>.(json|yaml) into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_type, _, _ = _extract_feature_parts(feature)
    name = stem or feature_type
    npz_bytes, meta_bytes = serialize_feature_bytes(feature, metadata_format=metadata_format)
    npz_path = output_dir / f"{name}.npz"
    meta_path = output_dir / f"{name}.{metadata_format}"
    npz_path.write_bytes(npz_bytes)
    meta_path.write_bytes(meta_bytes)
    return npz_path, meta_path


def load_feature(
    npz_path: Path,
    meta_path: Path,
    *,
    metadata_format: MetadataFormat | None = None,
) -> FeatureObject:
    """Load and verify a feature from disk."""
    inferred_fmt = metadata_format
    if inferred_fmt is None:
        suffix = meta_path.suffix.lower()
        if suffix == ".json":
            inferred_fmt = "json"
        elif suffix in (".yaml", ".yml"):
            inferred_fmt = "yaml"
    return deserialize_feature_bytes(
        npz_path.read_bytes(),
        meta_path.read_bytes(),
        metadata_format=inferred_fmt,
    )


def feature_storage_keys(
    org_id: str,
    project_id: str,
    asset_id: str,
    version_id: str,
    feature_name: str,
    *,
    metadata_format: MetadataFormat = "json",
) -> tuple[str, str]:
    """Return PRD Section 5.7 S3 keys for a feature artifact and its metadata sidecar."""
    prefix = f"{org_id}/{project_id}/{asset_id}/{version_id}/features/{feature_name}"
    return f"{prefix}.npz", f"{prefix}.{metadata_format}"

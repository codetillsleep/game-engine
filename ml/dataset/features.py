"""Offline ML feature extraction using shared meshcore builders (P2-14, P2-15)."""

from __future__ import annotations

from pathlib import Path

from meshcore.features import (
    MetadataFormat,
    VoxelMode,
    build_feature_bundle,
    save_feature,
)
from meshcore.serializers import deserialize_canonical_bytes


def extract_features_offline(
    canonical_npz_path: Path,
    canonical_json_path: Path,
    output_dir: Path,
    *,
    metadata_format: MetadataFormat = "yaml",
    seed: int = 0,
    num_points: int = 2048,
    knn_k: int = 8,
    voxel_resolution: int = 64,
    voxel_mode: VoxelMode = "occupancy",
    voxel_truncation: int = 3,
) -> dict[str, tuple[Path, Path]]:
    """Build point cloud, mesh graph, and voxel features from canonical files and save."""
    mesh = deserialize_canonical_bytes(
        canonical_npz_path.read_bytes(),
        canonical_json_path.read_bytes(),
    )
    bundle = build_feature_bundle(
        mesh,
        seed=seed,
        num_points=num_points,
        knn_k=knn_k,
        voxel_resolution=voxel_resolution,
        voxel_mode=voxel_mode,
        voxel_truncation=voxel_truncation,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "point_cloud": save_feature(
            bundle.point_cloud,
            output_dir,
            stem="point_cloud",
            metadata_format=metadata_format,
        ),
        "mesh_graph": save_feature(
            bundle.mesh_graph,
            output_dir,
            stem="mesh_graph",
            metadata_format=metadata_format,
        ),
        "voxel_grid": save_feature(
            bundle.voxel_grid,
            output_dir,
            stem="voxel_grid",
            metadata_format=metadata_format,
        ),
    }

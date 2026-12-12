"""Deterministic model input feature builders (point cloud, mesh graph, voxel).

Shared identically by offline ML training and online inference to prevent skew (P2-14, P2-15).
"""

from meshcore.features.mesh_graph import MeshGraphFeature, build_mesh_graph
from meshcore.features.persistence import (
    FeatureBundle,
    FeatureMetadata,
    FeatureObject,
    FeatureTypeName,
    MetadataFormat,
    build_feature_bundle,
    build_feature_metadata,
    compute_arrays_sha256,
    deserialize_feature_bytes,
    feature_storage_keys,
    load_feature,
    parse_feature_metadata_bytes,
    save_feature,
    serialize_feature_bytes,
)
from meshcore.features.point_cloud import (
    ALLOWED_POINT_COUNTS,
    PointCloudFeature,
    build_point_cloud,
)
from meshcore.features.transforms import (
    FEATURE_PIPELINE_VERSION,
    FEATURE_SCHEMA_VERSION,
    NormalizationTransform,
    apply_affine_points,
    compose_voxel_transforms,
    compute_unit_bbox_transform,
)
from meshcore.features.voxel_grid import (
    MAX_VOXEL_RESOLUTION,
    MIN_VOXEL_RESOLUTION,
    VoxelGridFeature,
    VoxelMode,
    build_voxel_grid,
)

__all__ = [
    "ALLOWED_POINT_COUNTS",
    "FEATURE_PIPELINE_VERSION",
    "FEATURE_SCHEMA_VERSION",
    "MAX_VOXEL_RESOLUTION",
    "MIN_VOXEL_RESOLUTION",
    "FeatureBundle",
    "FeatureMetadata",
    "FeatureObject",
    "FeatureTypeName",
    "MeshGraphFeature",
    "MetadataFormat",
    "NormalizationTransform",
    "PointCloudFeature",
    "VoxelGridFeature",
    "VoxelMode",
    "apply_affine_points",
    "build_feature_bundle",
    "build_feature_metadata",
    "build_mesh_graph",
    "build_point_cloud",
    "build_voxel_grid",
    "compose_voxel_transforms",
    "compute_arrays_sha256",
    "compute_unit_bbox_transform",
    "deserialize_feature_bytes",
    "feature_storage_keys",
    "load_feature",
    "parse_feature_metadata_bytes",
    "save_feature",
    "serialize_feature_bytes",
]

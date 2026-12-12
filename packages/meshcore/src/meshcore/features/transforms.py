"""Deterministic coordinate normalization and inverse transforms for ML features (P2-14)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FEATURE_SCHEMA_VERSION = "0.1.0"
FEATURE_PIPELINE_VERSION = "0.1.0"


@dataclass(frozen=True)
class NormalizationTransform:
    """Affine coordinate normalization with exact analytical inverse."""

    forward_transform: NDArray[np.float64]
    inverse_transform: NDArray[np.float64]
    center: NDArray[np.float64]
    scale: float


def compute_unit_bbox_transform(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    *,
    padding: float = 0.0,
) -> NormalizationTransform:
    """Center mesh bbox at origin and uniformly scale max half-extent to 1/(1+padding)."""
    if padding < 0.0:
        raise ValueError("padding must be non-negative.")

    verts64 = np.asarray(vertices, dtype=np.float64)
    if verts64.ndim != 2 or verts64.shape[1] != 3:
        raise ValueError("vertices must have shape [N, 3].")

    if verts64.shape[0] == 0:
        center = np.zeros((3,), dtype=np.float64)
        half_extent = max(1.0 * (1.0 + padding), 1e-8)
    else:
        vmin = np.min(verts64, axis=0)
        vmax = np.max(verts64, axis=0)
        center = 0.5 * (vmin + vmax)
        max_dim = float(np.max(vmax - vmin))
        half_extent = max(0.5 * max_dim, 1e-8) * (1.0 + padding)

    inv_scale = 1.0 / half_extent
    forward = np.eye(4, dtype=np.float64)
    forward[0, 0] = inv_scale
    forward[1, 1] = inv_scale
    forward[2, 2] = inv_scale
    forward[:3, 3] = -center * inv_scale

    inverse = np.eye(4, dtype=np.float64)
    inverse[0, 0] = half_extent
    inverse[1, 1] = half_extent
    inverse[2, 2] = half_extent
    inverse[:3, 3] = center

    return NormalizationTransform(
        forward_transform=forward,
        inverse_transform=inverse,
        center=np.asarray(center, dtype=np.float64),
        scale=half_extent,
    )


def apply_affine_points(
    points: NDArray[np.floating[Any]],
    matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply a [4, 4] affine matrix to [N, 3] 3D points in float64."""
    pts64 = np.asarray(points, dtype=np.float64)
    if pts64.ndim != 2 or pts64.shape[1] != 3:
        raise ValueError("points must have shape [N, 3].")
    if matrix.shape != (4, 4):
        raise ValueError("matrix must have shape [4, 4].")
    if pts64.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    rot_scale = matrix[:3, :3]
    translation = matrix[:3, 3]
    return np.asarray(pts64 @ rot_scale.T + translation[None, :], dtype=np.float64)


def compose_voxel_transforms(
    bbox_tf: NormalizationTransform,
    resolution: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Return (world_to_voxel [4,4], voxel_to_world [4,4], voxel_size_meters).

    Maps normalized [-1, 1]^3 into voxel-center index space [0, resolution - 1]^3:
        idx = (q + 1) * 0.5 * resolution - 0.5
        q   = ((idx + 0.5) / resolution) * 2 - 1
    """
    if resolution <= 0:
        raise ValueError("resolution must be positive.")

    half_r = 0.5 * float(resolution)
    norm_to_vox = np.eye(4, dtype=np.float64)
    norm_to_vox[0, 0] = half_r
    norm_to_vox[1, 1] = half_r
    norm_to_vox[2, 2] = half_r
    norm_to_vox[:3, 3] = half_r - 0.5

    inv_half_r = 2.0 / float(resolution)
    vox_to_norm = np.eye(4, dtype=np.float64)
    vox_to_norm[0, 0] = inv_half_r
    vox_to_norm[1, 1] = inv_half_r
    vox_to_norm[2, 2] = inv_half_r
    vox_to_norm[:3, 3] = (0.5 * inv_half_r) - 1.0

    world_to_voxel = np.asarray(norm_to_vox @ bbox_tf.forward_transform, dtype=np.float64)
    voxel_to_world = np.asarray(bbox_tf.inverse_transform @ vox_to_norm, dtype=np.float64)
    voxel_size_meters = (2.0 * bbox_tf.scale) / float(resolution)
    return world_to_voxel, voxel_to_world, voxel_size_meters

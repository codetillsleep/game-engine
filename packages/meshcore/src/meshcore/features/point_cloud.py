"""Deterministic seeded point-cloud feature builder (P2-14)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from meshcore.analysis.curvature import compute_vertex_curvatures
from meshcore.canonical import CanonicalMesh, compute_canonical_hash
from meshcore.features.transforms import (
    FEATURE_PIPELINE_VERSION,
    FEATURE_SCHEMA_VERSION,
    apply_affine_points,
    compute_unit_bbox_transform,
)

ALLOWED_POINT_COUNTS: frozenset[int] = frozenset({2048, 4096, 8192, 16384})
_CURVATURE_CLIP = 1e4


@dataclass(frozen=True)
class PointCloudFeature:
    """Seeded surface point cloud sampled deterministically from CanonicalMesh."""

    xyz: NDArray[np.float32]
    normals: NDArray[np.float32]
    curvature: NDArray[np.float32]
    face_ids: NDArray[np.int32]
    barycentric: NDArray[np.float32]
    forward_transform: NDArray[np.float64]
    inverse_transform: NDArray[np.float64]
    seed: int
    input_sha256: str
    schema_version: str = FEATURE_SCHEMA_VERSION
    pipeline_version: str = FEATURE_PIPELINE_VERSION


def _sanitize_curvatures(values: NDArray[np.float64]) -> NDArray[np.float64]:
    clean = np.where(np.isfinite(values), values, 0.0)
    return np.asarray(np.clip(clean, -_CURVATURE_CLIP, _CURVATURE_CLIP), dtype=np.float64)


def build_point_cloud(
    mesh: CanonicalMesh,
    *,
    num_points: int = 2048,
    seed: int = 0,
) -> PointCloudFeature:
    """Sample a deterministic area-weighted surface point cloud in normalized coordinates."""
    if num_points not in ALLOWED_POINT_COUNTS:
        allowed = sorted(ALLOWED_POINT_COUNTS)
        raise ValueError(f"num_points must be one of {allowed}, got {num_points}.")
    if mesh.faces.shape[0] == 0 or mesh.vertices.shape[0] == 0:
        raise ValueError("Cannot build point cloud from an empty mesh.")

    bbox_tf = compute_unit_bbox_transform(mesh.vertices)
    verts_norm = apply_affine_points(mesh.vertices, bbox_tf.forward_transform)
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces

    curv_fields = compute_vertex_curvatures(mesh)
    v_normals64 = curv_fields.unit_vertex_normals
    # Fall back to stored vertex normals if angle-weighted normals are zero.
    stored_vn = mesh.vertex_normals.astype(np.float64)
    vn_norms = np.linalg.norm(v_normals64, axis=1)
    stored_norms = np.linalg.norm(stored_vn, axis=1)
    safe_v_normals = np.where(
        vn_norms[:, None] > 1e-12,
        v_normals64,
        np.where(
            stored_norms[:, None] > 1e-12,
            stored_vn / np.maximum(stored_norms, 1e-12)[:, None],
            np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        ),
    )

    v_mean_curv = _sanitize_curvatures(curv_fields.mean_curvature)
    v_gauss_curv = _sanitize_curvatures(curv_fields.gaussian_curvature)
    v_curv = np.column_stack([v_mean_curv, v_gauss_curv])

    # Triangle areas in canonical world meters for unbiased surface area sampling.
    tri_v0 = verts64[faces[:, 0]]
    tri_v1 = verts64[faces[:, 1]]
    tri_v2 = verts64[faces[:, 2]]
    face_cross = np.cross(tri_v1 - tri_v0, tri_v2 - tri_v0)
    face_cross_norm = np.linalg.norm(face_cross, axis=1)
    areas = 0.5 * face_cross_norm
    total_area = float(np.sum(areas))
    n_faces = int(faces.shape[0])
    if total_area > 1e-18:
        probs = areas / total_area
    else:
        probs = np.full((n_faces,), 1.0 / float(n_faces), dtype=np.float64)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    rng = np.random.default_rng(seed)
    u_face = rng.random(num_points)
    face_ids = np.clip(np.searchsorted(cdf, u_face, side="right"), 0, n_faces - 1).astype(np.int32)

    s1 = np.sqrt(rng.random(num_points))
    r2 = rng.random(num_points)
    b0 = 1.0 - s1
    b1 = s1 * (1.0 - r2)
    b2 = s1 * r2
    bary = np.column_stack([b0, b1, b2])

    f_idx = faces[face_ids]
    i0, i1, i2 = f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]

    xyz_norm = (
        verts_norm[i0] * b0[:, None] + verts_norm[i1] * b1[:, None] + verts_norm[i2] * b2[:, None]
    )

    # Compute reliable unit face normals as fallback when interpolated vertex normal degenerates.
    safe_fc = np.where(
        face_cross_norm[:, None] > 1e-12,
        face_cross / np.maximum(face_cross_norm, 1e-12)[:, None],
        mesh.face_normals.astype(np.float64),
    )
    interp_n = (
        safe_v_normals[i0] * b0[:, None]
        + safe_v_normals[i1] * b1[:, None]
        + safe_v_normals[i2] * b2[:, None]
    )
    interp_len = np.linalg.norm(interp_n, axis=1)
    fallback_n = safe_fc[face_ids]
    fallback_len = np.linalg.norm(fallback_n, axis=1)
    fallback_unit = np.where(
        fallback_len[:, None] > 1e-12,
        fallback_n / np.maximum(fallback_len, 1e-12)[:, None],
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
    )
    normals = np.where(
        interp_len[:, None] > 1e-8,
        interp_n / np.maximum(interp_len, 1e-8)[:, None],
        fallback_unit,
    )

    curv = v_curv[i0] * b0[:, None] + v_curv[i1] * b1[:, None] + v_curv[i2] * b2[:, None]

    input_sha256 = mesh.meta.sha256 or compute_canonical_hash(mesh)
    return PointCloudFeature(
        xyz=xyz_norm.astype(np.float32),
        normals=normals.astype(np.float32),
        curvature=curv.astype(np.float32),
        face_ids=face_ids,
        barycentric=bary.astype(np.float32),
        forward_transform=bbox_tf.forward_transform,
        inverse_transform=bbox_tf.inverse_transform,
        seed=int(seed),
        input_sha256=input_sha256,
    )

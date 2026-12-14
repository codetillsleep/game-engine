"""Unit/axis normalization, polygon triangulation, and normal computation (P1-15)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import (
    SCHEMA_VERSION,
    CanonicalMesh,
    CanonicalMeta,
    MaterialInfo,
    SkeletonSkinInfo,
    compute_canonical_hash,
)

UNIT_TO_METERS: dict[str, float] = {
    "meters": 1.0,
    "meter": 1.0,
    "m": 1.0,
    "cm": 0.01,
    "centimeters": 0.01,
    "mm": 0.001,
    "millimeters": 0.001,
    "in": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "feet": 0.3048,
}

_UP_ROTATIONS: dict[str, NDArray[np.float64]] = {
    "+Y": np.eye(3, dtype=np.float64),
    "+Z": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    "-Y": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "-Z": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
}


def build_canonical_transform(
    *,
    source_units: str = "meters",
    source_up: str = "+Y",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build (to_canonical_4x4, transform_to_source_4x4) targeting right-handed +Y up meters."""
    unit_key = source_units.strip().lower()
    if unit_key not in UNIT_TO_METERS:
        raise ValueError(f"Unsupported source units: {source_units}")
    up_key = source_up.strip().upper()
    if up_key not in _UP_ROTATIONS:
        raise ValueError(f"Unsupported source up axis: {source_up}")

    scale = UNIT_TO_METERS[unit_key]
    rot = _UP_ROTATIONS[up_key]
    to_canonical = np.eye(4, dtype=np.float64)
    to_canonical[:3, :3] = scale * rot
    transform_to_source = np.asarray(np.linalg.inv(to_canonical), dtype=np.float64)
    return to_canonical, transform_to_source


def triangulate_polygons(
    polygons: list[list[int]],
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Fan-triangulate arbitrary polygons while preserving original face_to_polygon indices."""
    tri_list: list[tuple[int, int, int]] = []
    poly_map: list[int] = []
    for poly_idx, poly in enumerate(polygons):
        if len(poly) < 3:
            continue
        v0 = poly[0]
        for i in range(1, len(poly) - 1):
            tri_list.append((v0, poly[i], poly[i + 1]))
            poly_map.append(poly_idx)
    if not tri_list:
        raise ValueError("Mesh contains no valid polygons with >= 3 vertices.")
    return (
        np.asarray(tri_list, dtype=np.int32),
        np.asarray(poly_map, dtype=np.int32),
    )


def compute_normals(
    vertices: NDArray[np.float32],
    faces: NDArray[np.int32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute area-weighted vertex normals and CCW face normals safely in float64."""
    verts64 = vertices.astype(np.float64)
    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)

    face_norms = np.linalg.norm(cross, axis=1, keepdims=True)
    safe_face_norms = np.where(face_norms > 1e-12, face_norms, 1.0)
    face_normals64 = np.where(
        face_norms > 1e-12,
        cross / safe_face_norms,
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
    )

    vertex_acc = np.zeros_like(verts64, dtype=np.float64)
    np.add.at(vertex_acc, faces[:, 0], cross)
    np.add.at(vertex_acc, faces[:, 1], cross)
    np.add.at(vertex_acc, faces[:, 2], cross)

    vert_norms = np.linalg.norm(vertex_acc, axis=1, keepdims=True)
    safe_vert_norms = np.where(vert_norms > 1e-12, vert_norms, 1.0)
    vertex_normals64 = np.where(
        vert_norms > 1e-12,
        vertex_acc / safe_vert_norms,
        np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
    )

    return vertex_normals64.astype(np.float32), face_normals64.astype(np.float32)


def build_canonical_mesh(
    *,
    vertices: NDArray[np.float64] | NDArray[np.float32],
    faces: NDArray[np.int32],
    face_to_polygon: NDArray[np.int32] | None = None,
    source_format: str,
    source_units: str = "meters",
    source_up: str = "+Y",
    uv: NDArray[np.float32] | None = None,
    loop_to_vertex: NDArray[np.int32] | None = None,
    vertex_colors: NDArray[np.uint8] | None = None,
    materials: list[MaterialInfo] | None = None,
    skeleton: SkeletonSkinInfo | None = None,
    warnings: list[str] | None = None,
) -> CanonicalMesh:
    """Apply unit/axis normalization, compute normals/stats, and hash CanonicalMesh."""
    verts_in = np.asarray(vertices, dtype=np.float64)
    if verts_in.ndim != 2 or verts_in.shape[1] != 3 or verts_in.shape[0] == 0:
        raise ValueError("Input vertices must be non-empty [N, 3].")
    if not np.all(np.isfinite(verts_in)):
        raise ValueError("Input vertices contain NaN or Inf values.")

    to_canonical, transform_to_source = build_canonical_transform(
        source_units=source_units,
        source_up=source_up,
    )
    ones = np.ones((verts_in.shape[0], 1), dtype=np.float64)
    hom = np.hstack([verts_in, ones])
    canonical_verts = (hom @ to_canonical.T)[:, :3].astype(np.float32)

    faces_i32 = np.asarray(faces, dtype=np.int32)
    f2p = (
        np.asarray(face_to_polygon, dtype=np.int32)
        if face_to_polygon is not None
        else np.arange(faces_i32.shape[0], dtype=np.int32)
    )
    vertex_normals, face_normals = compute_normals(canonical_verts, faces_i32)

    bmin = canonical_verts.min(axis=0)
    bmax = canonical_verts.max(axis=0)
    normalized_skeleton = skeleton
    if skeleton is not None:
        canonical_rest = np.matmul(
            to_canonical[None, :, :],
            skeleton.rest_matrices.astype(np.float64),
        ).astype(np.float32)
        normalized_skeleton = SkeletonSkinInfo(
            bone_names=list(skeleton.bone_names),
            bone_parents=skeleton.bone_parents.copy(),
            rest_matrices=canonical_rest,
            skin_idx=skeleton.skin_idx.copy(),
            skin_w=skeleton.skin_w.copy(),
            animation_names=list(skeleton.animation_names),
        )
    anim_names = (
        list(normalized_skeleton.animation_names)
        if normalized_skeleton is not None
        else []
    )
    meta = CanonicalMeta(
        schema_version=SCHEMA_VERSION,
        source_format=source_format,
        units="meters",
        source_units=source_units,
        source_up=source_up,
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        topology_stats={
            "vertex_count": int(canonical_verts.shape[0]),
            "face_count": int(faces_i32.shape[0]),
            "polygon_count": int(np.max(f2p)) + 1 if f2p.size > 0 else 0,
            "material_count": len(materials or []),
        },
        warnings=list(warnings or []),
        has_skeleton=normalized_skeleton is not None,
        has_animation=len(anim_names) > 0,
        animation_names=anim_names,
    )

    mesh = CanonicalMesh(
        vertices=canonical_verts,
        faces=faces_i32,
        face_to_polygon=f2p,
        vertex_normals=vertex_normals,
        face_normals=face_normals,
        transform_to_source=transform_to_source,
        meta=meta,
        uv=uv,
        loop_to_vertex=loop_to_vertex,
        vertex_colors=vertex_colors,
        materials=list(materials or []),
        skeleton=normalized_skeleton,
    )
    mesh.meta.sha256 = compute_canonical_hash(mesh)
    return mesh

"""Triangle-budget QEM decimation with symmetric Hausdorff verification (P2-09)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import fast_simplification
import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh, compute_canonical_hash
from meshcore.repair.ops import _rebuild_canonical_mesh


@dataclass(frozen=True)
class DecimateResult:
    """Result of decimating a CanonicalMesh to a target triangle budget."""

    mesh: CanonicalMesh
    before_faces: int
    after_faces: int
    target_faces: int
    hausdorff_distance: float
    hausdorff_ratio: float
    bbox_diagonal: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_faces": self.before_faces,
            "after_faces": self.after_faces,
            "target_faces": self.target_faces,
            "hausdorff_distance": self.hausdorff_distance,
            "hausdorff_ratio": self.hausdorff_ratio,
            "bbox_diagonal": self.bbox_diagonal,
            "within_budget": self.within_budget,
        }


def _sample_surface_and_vertices(
    mesh: CanonicalMesh,
    *,
    samples: int,
    seed: int,
) -> NDArray[np.float64]:
    """Deterministically sample surface points plus mesh vertices in float64."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces
    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(
        np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64),
        axis=1,
    )
    total_area = float(np.sum(areas))
    if total_area <= 1e-18:
        return verts64

    rng = np.random.default_rng(seed)
    probs = areas / total_area
    face_idx = rng.choice(faces.shape[0], size=samples, replace=True, p=probs)
    u = rng.random(samples)
    v = rng.random(samples)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w = 1.0 - u - v

    f_sel = faces[face_idx]
    surface_pts = (
        w[:, None] * verts64[f_sel[:, 0]]
        + u[:, None] * verts64[f_sel[:, 1]]
        + v[:, None] * verts64[f_sel[:, 2]]
    )
    if verts64.shape[0] <= samples:
        return np.asarray(np.vstack([verts64, surface_pts]), dtype=np.float64)
    return np.asarray(surface_pts, dtype=np.float64)


def _point_to_triangles_min_sq_dists(
    pts: NDArray[np.float64],
    tri_a: NDArray[np.float64],
    tri_b: NDArray[np.float64],
    tri_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute exact squared distance from each point in pts [P,3] to triangles (A,B,C) [F,3]."""
    ab = tri_b - tri_a
    ac = tri_c - tri_a
    d1 = np.einsum("ijk,jk->ij", pts[:, None, :] - tri_a[None, :, :], ab)
    d2 = np.einsum("ijk,jk->ij", pts[:, None, :] - tri_a[None, :, :], ac)
    d3 = np.einsum("ijk,jk->ij", pts[:, None, :] - tri_b[None, :, :], ab)
    d4 = np.einsum("ijk,jk->ij", pts[:, None, :] - tri_b[None, :, :], ac)
    d5 = np.einsum("ijk,jk->ij", pts[:, None, :] - tri_c[None, :, :], ab)
    d6 = np.einsum("ijk,jk->ij", pts[:, None, :] - tri_c[None, :, :], ac)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom_bc = (d3 - d4) + (d6 - d5)
    w_bc = np.clip((d3 - d4) / np.where(np.abs(denom_bc) > 1e-18, denom_bc, 1.0), 0.0, 1.0)

    denom_ab = d1 - d3
    v_ab = np.clip(d1 / np.where(np.abs(denom_ab) > 1e-18, denom_ab, 1.0), 0.0, 1.0)

    denom_ac = d2 - d6
    w_ac = np.clip(d2 / np.where(np.abs(denom_ac) > 1e-18, denom_ac, 1.0), 0.0, 1.0)

    denom_face = va + vb + vc
    safe_face = np.where(np.abs(denom_face) > 1e-18, denom_face, 1.0)
    v_face = vb / safe_face
    w_face = vc / safe_face

    cond_a = (d1 <= 0.0) & (d2 <= 0.0)
    cond_b = (d3 >= 0.0) & (d4 <= d3)
    cond_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    cond_c = (d6 >= 0.0) & (d5 <= d6)
    cond_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    cond_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)

    # Compute barycentric coordinates (u, v, w) on closest feature of each triangle.
    v = np.where(
        cond_a | cond_c | cond_ac,
        0.0,
        np.where(
            cond_b,
            1.0,
            np.where(
                cond_ab,
                v_ab,
                np.where(cond_bc, 1.0 - w_bc, v_face),
            ),
        ),
    )
    w = np.where(
        cond_a | cond_b | cond_ab,
        0.0,
        np.where(
            cond_c,
            1.0,
            np.where(
                cond_ac,
                w_ac,
                np.where(cond_bc, w_bc, w_face),
            ),
        ),
    )
    closest = tri_a[None, :, :] + v[:, :, None] * ab[None, :, :] + w[:, :, None] * ac[None, :, :]
    diff = pts[:, None, :] - closest
    return np.asarray(np.min(np.sum(diff * diff, axis=2), axis=1), dtype=np.float64)


def _directed_max_surface_distance(
    src_pts: NDArray[np.float64],
    dst_mesh: CanonicalMesh,
) -> float:
    """Compute max_x dist(x, triangles(dst_mesh)) with exact triangle-inequality pruning."""
    verts64 = dst_mesh.vertices.astype(np.float64)
    faces = dst_mesh.faces
    tri_a = verts64[faces[:, 0]]
    tri_b = verts64[faces[:, 1]]
    tri_c = verts64[faces[:, 2]]

    n_pts = int(src_pts.shape[0])
    n_tris = int(faces.shape[0])
    if n_pts == 0 or n_tris == 0:
        return 0.0

    centroids = (tri_a + tri_b + tri_c) / 3.0
    radii = np.maximum(
        np.linalg.norm(tri_a - centroids, axis=1),
        np.maximum(
            np.linalg.norm(tri_b - centroids, axis=1),
            np.linalg.norm(tri_c - centroids, axis=1),
        ),
    )

    pts_chunk = 64
    max_dist_sq = 0.0
    for p_start in range(0, n_pts, pts_chunk):
        p_end = min(p_start + pts_chunk, n_pts)
        p_slice = src_pts[p_start:p_end]

        diff_c = p_slice[:, None, :] - centroids[None, :, :]
        dist_c = np.sqrt(np.sum(diff_c * diff_c, axis=2))
        upper = np.min(dist_c, axis=1)
        cand_mask = np.any((dist_c - radii[None, :]) <= (upper[:, None] + 1e-12), axis=0)
        cand_idx = np.flatnonzero(cand_mask)

        chunk_min = np.full((p_slice.shape[0],), np.inf, dtype=np.float64)
        for c_start in range(0, cand_idx.shape[0], 512):
            sel = cand_idx[c_start : c_start + 512]
            sq = _point_to_triangles_min_sq_dists(
                p_slice,
                tri_a[sel],
                tri_b[sel],
                tri_c[sel],
            )
            chunk_min = np.minimum(chunk_min, sq)

        chunk_max = float(np.max(chunk_min))
        if chunk_max > max_dist_sq:
            max_dist_sq = chunk_max

    return float(np.sqrt(max(max_dist_sq, 0.0)))


def compute_symmetric_hausdorff(
    mesh_a: CanonicalMesh,
    mesh_b: CanonicalMesh,
    *,
    samples: int = 1024,
) -> float:
    """Compute deterministic symmetric surface Hausdorff distance in meters (float64)."""
    pts_a = _sample_surface_and_vertices(mesh_a, samples=samples, seed=0)
    pts_b = _sample_surface_and_vertices(mesh_b, samples=samples, seed=1)
    d_ab = _directed_max_surface_distance(pts_a, mesh_b)
    d_ba = _directed_max_surface_distance(pts_b, mesh_a)
    return max(d_ab, d_ba)


def decimate_to_budget(
    mesh: CanonicalMesh,
    *,
    target_faces: int,
    max_hausdorff_ratio: float = 0.01,
    aggression: int = 5,
    hausdorff_samples: int = 1024,
) -> DecimateResult:
    """Decimate mesh to target_faces via Garland-Heckbert QEM and verify Hausdorff ratio."""
    if target_faces < 4:
        raise ValueError("target_faces must be >= 4.")

    before_faces = int(mesh.faces.shape[0])
    verts64 = mesh.vertices.astype(np.float64)
    bbox_diag = float(np.linalg.norm(np.max(verts64, axis=0) - np.min(verts64, axis=0)))

    if before_faces <= target_faces:
        copied = _rebuild_canonical_mesh(
            mesh,
            verts64,
            mesh.faces.copy(),
            preserve_topology_attrs=True,
        )
        return DecimateResult(
            mesh=copied,
            before_faces=before_faces,
            after_faces=before_faces,
            target_faces=target_faces,
            hausdorff_distance=0.0,
            hausdorff_ratio=0.0,
            bbox_diagonal=bbox_diag,
            within_budget=True,
        )

    simp_verts, simp_faces = fast_simplification.simplify(
        points=np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        triangles=np.ascontiguousarray(mesh.faces, dtype=np.int32),
        target_count=int(target_faces),
        agg=int(aggression),
    )
    out_verts64 = np.asarray(simp_verts, dtype=np.float64)
    out_faces32 = np.ascontiguousarray(simp_faces, dtype=np.int32)
    rebuilt = _rebuild_canonical_mesh(
        mesh,
        out_verts64,
        out_faces32,
        preserve_topology_attrs=False,
        extra_warning=f"Decimated from {before_faces} to {out_faces32.shape[0]} faces.",
    )
    if not rebuilt.meta.sha256:
        rebuilt.meta.sha256 = compute_canonical_hash(rebuilt)

    hausdorff = compute_symmetric_hausdorff(mesh, rebuilt, samples=hausdorff_samples)
    ratio = hausdorff / max(bbox_diag, 1e-12)
    return DecimateResult(
        mesh=rebuilt,
        before_faces=before_faces,
        after_faces=int(rebuilt.faces.shape[0]),
        target_faces=target_faces,
        hausdorff_distance=hausdorff,
        hausdorff_ratio=ratio,
        bbox_diagonal=bbox_diag,
        within_budget=ratio < max_hausdorff_ratio,
    )

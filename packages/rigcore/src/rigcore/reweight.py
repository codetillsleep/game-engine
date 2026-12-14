"""Fast cached-feature weight re-solve (<30s @50k tris) and weight mirror tools (P3-23, P3-24)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from rigcore.baseline.weights import _point_to_segment_distances
from rigcore.schema import Rig, SparseSkinWeights
from rigcore.templates.humanoid import canonical_mirror_name


@dataclass(frozen=True)
class CachedMeshWeightFeatures:
    """Precomputed vertex coordinates, bbox diag, and graph adjacency for fast re-weighting."""

    vertices: NDArray[np.float64]
    faces: NDArray[np.int32]
    bbox_diag: float
    edge_src: NDArray[np.int32]
    edge_dst: NDArray[np.int32]
    safe_deg: NDArray[np.float64]
    has_nbr: NDArray[np.bool_]


def build_cached_mesh_features(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
) -> CachedMeshWeightFeatures:
    """Cache mesh adjacency and geometry features once so repeated rig edits re-solve fast."""
    verts64 = np.ascontiguousarray(vertices, dtype=np.float64)
    faces32 = np.ascontiguousarray(faces, dtype=np.int32)
    if verts64.ndim != 2 or verts64.shape[1] != 3 or verts64.shape[0] == 0:
        raise ValueError("vertices must have shape [N, 3] with N >= 1.")

    n_verts = int(verts64.shape[0])
    vmin = np.min(verts64, axis=0)
    vmax = np.max(verts64, axis=0)
    diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))

    if faces32.ndim == 2 and faces32.shape[0] > 0:
        e01 = faces32[:, [0, 1]]
        e12 = faces32[:, [1, 2]]
        e20 = faces32[:, [2, 0]]
        directed = np.vstack([e01, e01[:, ::-1], e12, e12[:, ::-1], e20, e20[:, ::-1]])
        unique_edges = np.unique(directed, axis=0)
        valid = (
            (unique_edges[:, 0] != unique_edges[:, 1])
            & (unique_edges[:, 0] >= 0)
            & (unique_edges[:, 0] < n_verts)
            & (unique_edges[:, 1] >= 0)
            & (unique_edges[:, 1] < n_verts)
        )
        edges = unique_edges[valid]
    else:
        edges = np.zeros((0, 2), dtype=np.int32)

    if edges.shape[0] > 0:
        src = edges[:, 0].astype(np.int32)
        dst = edges[:, 1].astype(np.int32)
        deg = np.bincount(dst, minlength=n_verts).astype(np.float64)
        has_nbr = deg > 0.0
        safe_deg = np.maximum(deg, 1.0)[:, None]
    else:
        src = np.zeros((0,), dtype=np.int32)
        dst = np.zeros((0,), dtype=np.int32)
        has_nbr = np.zeros((n_verts,), dtype=np.bool_)
        safe_deg = np.ones((n_verts, 1), dtype=np.float64)

    return CachedMeshWeightFeatures(
        vertices=verts64,
        faces=faces32,
        bbox_diag=diag,
        edge_src=src,
        edge_dst=dst,
        safe_deg=safe_deg,
        has_nbr=has_nbr,
    )


def resolve_weights_from_cached_features(
    cached: CachedMeshWeightFeatures,
    rig: Rig,
    *,
    max_influences: int = 4,
    smooth_iters: int = 3,
    falloff_power: float = 4.0,
) -> SparseSkinWeights:
    """Fast re-solve of <=max_influences normalized skin weights using cached topology."""
    if not 1 <= max_influences <= 8:
        raise ValueError("max_influences must be within [1, 8].")

    n_verts = int(cached.vertices.shape[0])
    n_bones = len(rig.bones)
    heads = np.asarray([b.head for b in rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in rig.bones], dtype=np.float64)

    eps = cached.bbox_diag * 0.02
    dists = _point_to_segment_distances(cached.vertices, heads, tails, chunk_size=8192)
    raw = np.power(dists + eps, -falloff_power)

    k_init = min(8, n_bones)
    top_idx = np.argpartition(-raw, kth=k_init - 1, axis=1)[:, :k_init]
    dense = np.zeros((n_verts, n_bones), dtype=np.float64)
    rows = np.arange(n_verts)[:, None]
    dense[rows, top_idx] = raw[rows, top_idx]
    dense /= np.maximum(np.sum(dense, axis=1, keepdims=True), 1e-12)

    if smooth_iters > 0 and cached.edge_src.shape[0] > 0:
        for _ in range(smooth_iters):
            nbr_sum = np.zeros_like(dense)
            np.add.at(nbr_sum, cached.edge_dst, dense[cached.edge_src])
            nbr_mean = nbr_sum / cached.safe_deg
            blended = np.where(cached.has_nbr[:, None], 0.55 * dense + 0.45 * nbr_mean, dense)
            dense = blended / np.maximum(np.sum(blended, axis=1, keepdims=True), 1e-12)

    k_out = min(max_influences, n_bones)
    best_cols = np.argpartition(-dense, kth=k_out - 1, axis=1)[:, :k_out]
    best_w = dense[rows, best_cols]
    order = np.argsort(-best_w, axis=1)
    sorted_idx = best_cols[rows, order]
    sorted_w = best_w[rows, order]
    sorted_w /= np.maximum(np.sum(sorted_w, axis=1, keepdims=True), 1e-12)

    raw_sparse = SparseSkinWeights(
        indices=np.ascontiguousarray(sorted_idx, dtype=np.int32),
        weights=np.ascontiguousarray(sorted_w, dtype=np.float32),
    )
    return raw_sparse.prepare_export_weights(
        max_influences=max_influences,
        prune_threshold=0.01,
    )


def mirror_skin_weights(
    skin_weights: SparseSkinWeights,
    vertices: NDArray[np.float32] | NDArray[np.float64],
    rig: Rig,
    *,
    direction: Literal["L_to_R", "R_to_L"] = "L_to_R",
) -> SparseSkinWeights:
    """Mirror skin weights across X=0 between _L and _R vertices with bone pairs swapped."""
    verts64 = np.asarray(vertices, dtype=np.float64)
    n_bones = len(rig.bones)
    skin_weights.validate(n_bones)

    name_to_id = {b.name: idx for idx, b in enumerate(rig.bones)}
    mirror_bone = np.arange(n_bones, dtype=np.int32)
    for idx, b in enumerate(rig.bones):
        m_name = canonical_mirror_name(b.name)
        if m_name in name_to_id:
            mirror_bone[idx] = name_to_id[m_name]

    center_x = 0.0
    if "hips" in name_to_id:
        center_x = float(rig.bones[name_to_id["hips"]].head[0])
    rel_x = verts64[:, 0] - center_x

    src_mask = rel_x > 1e-4 if direction == "L_to_R" else rel_x < -1e-4
    dst_mask = rel_x < -1e-4 if direction == "L_to_R" else rel_x > 1e-4
    src_indices = np.flatnonzero(src_mask)
    dst_indices = np.flatnonzero(dst_mask)

    out_idx = skin_weights.indices.copy()
    out_w = skin_weights.weights.copy()
    if src_indices.size == 0 or dst_indices.size == 0:
        return SparseSkinWeights(indices=out_idx, weights=out_w)

    src_pts = verts64[src_indices]
    dst_mirrored = verts64[dst_indices].copy()
    dst_mirrored[:, 0] = 2.0 * center_x - dst_mirrored[:, 0]

    # Spatial hash cell lookup for O(N) mirror vertex correspondence, with chunked fallback.
    span = verts64.max(axis=0) - verts64.min(axis=0)
    diag = float(max(np.linalg.norm(span), 1e-3))
    cell = max(diag / 40.0, 1e-4)

    src_cells = np.floor(src_pts / cell).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for local_i, c in enumerate(src_cells):
        buckets.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(local_i)

    dst_cells = np.floor(dst_mirrored / cell).astype(np.int64)
    matched_src = np.empty((dst_indices.shape[0],), dtype=np.int64)
    unmatched: list[int] = []

    for d_i, c in enumerate(dst_cells):
        cx, cy, cz = int(c[0]), int(c[1]), int(c[2])
        cands: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = buckets.get((cx + dx, cy + dy, cz + dz))
                    if bucket:
                        cands.extend(bucket)
        if cands:
            cand_arr = np.asarray(cands, dtype=np.int64)
            dists_sq = np.sum((src_pts[cand_arr] - dst_mirrored[d_i : d_i + 1]) ** 2, axis=1)
            matched_src[d_i] = src_indices[cand_arr[int(np.argmin(dists_sq))]]
        else:
            unmatched.append(d_i)

    if unmatched:
        u_arr = np.asarray(unmatched, dtype=np.int64)
        for s0 in range(0, u_arr.shape[0], 512):
            chunk = u_arr[s0 : s0 + 512]
            diff = dst_mirrored[chunk, None, :] - src_pts[None, :, :]
            best = np.argmin(np.sum(diff * diff, axis=2), axis=1)
            matched_src[chunk] = src_indices[best]

    out_idx[dst_indices] = mirror_bone[skin_weights.indices[matched_src]]
    out_w[dst_indices] = skin_weights.weights[matched_src]

    # Renormalize cleanly for safety
    sums = np.maximum(np.sum(out_w.astype(np.float64), axis=1, keepdims=True), 1e-12)
    norm_w = (out_w.astype(np.float64) / sums).astype(np.float32)
    res = SparseSkinWeights(
        indices=np.ascontiguousarray(out_idx, dtype=np.int32),
        weights=np.ascontiguousarray(norm_w, dtype=np.float32),
    )
    res.validate(n_bones)
    return res

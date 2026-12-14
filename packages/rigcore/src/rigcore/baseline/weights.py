"""Classical NumPy heat-diffusion + capsule-distance fallback skinning solver (P3-03)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rigcore.schema import Rig, SparseSkinWeights
from rigcore.skin_refine import laplacian_smooth_weights


def _point_to_segment_distances(
    verts: NDArray[np.float64],
    heads: NDArray[np.float64],
    tails: NDArray[np.float64],
    chunk_size: int = 4096,
) -> NDArray[np.float64]:
    """Compute exact Euclidean distance [N, J] from each vertex to each bone segment."""
    n_verts = verts.shape[0]
    n_bones = heads.shape[0]
    seg_vec = tails - heads
    seg_len_sq = np.maximum(np.sum(seg_vec * seg_vec, axis=1), 1e-12)

    dists = np.empty((n_verts, n_bones), dtype=np.float64)
    for start in range(0, n_verts, chunk_size):
        end = min(start + chunk_size, n_verts)
        v_chunk = verts[start:end, None, :]
        rel = v_chunk - heads[None, :, :]
        t = np.clip(np.sum(rel * seg_vec[None, :, :], axis=2) / seg_len_sq[None, :], 0.0, 1.0)
        closest = heads[None, :, :] + t[:, :, None] * seg_vec[None, :, :]
        diff = v_chunk - closest
        dists[start:end] = np.sqrt(np.sum(diff * diff, axis=2))
    return dists


def compute_classical_skin_weights(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    rig: Rig,
    *,
    max_influences: int = 4,
    smooth_iters: int = 4,
    falloff_power: float = 4.0,
) -> SparseSkinWeights:
    """Compute smooth vertex skin weights using capsule distances and Laplacian diffusion."""
    if not 1 <= max_influences <= 8:
        raise ValueError("max_influences must be within [1, 8].")
    verts64 = np.asarray(vertices, dtype=np.float64)
    faces32 = np.asarray(faces, dtype=np.int32)
    if verts64.ndim != 2 or verts64.shape[1] != 3 or verts64.shape[0] == 0:
        raise ValueError("vertices must have shape [N, 3] with N >= 1.")

    n_verts = int(verts64.shape[0])
    n_bones = len(rig.bones)
    heads = np.asarray([b.head for b in rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in rig.bones], dtype=np.float64)

    vmin = np.min(verts64, axis=0)
    vmax = np.max(verts64, axis=0)
    diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))
    eps = diag * 0.02

    dists = _point_to_segment_distances(verts64, heads, tails)
    raw_weights = np.power(dists + eps, -falloff_power)

    # Sparsify initial candidate bones to top 8 per vertex before diffusing along mesh surface.
    k_init = min(8, n_bones)
    top_k_idx = np.argpartition(-raw_weights, kth=k_init - 1, axis=1)[:, :k_init]
    dense = np.zeros((n_verts, n_bones), dtype=np.float64)
    row_arange = np.arange(n_verts)[:, None]
    dense[row_arange, top_k_idx] = raw_weights[row_arange, top_k_idx]
    row_sums = np.maximum(np.sum(dense, axis=1, keepdims=True), 1e-12)
    dense /= row_sums

    if smooth_iters > 0 and faces32.ndim == 2 and faces32.shape[0] > 0:
        dense = laplacian_smooth_weights(
            dense,
            faces32,
            vertices=verts64,
            iterations=smooth_iters,
            alpha=0.45,
        )
    else:
        dense = laplacian_smooth_weights(
            dense,
            faces32,
            vertices=verts64,
            iterations=0,
        )

    k_out = min(max_influences, n_bones)
    best_cols = np.argpartition(-dense, kth=k_out - 1, axis=1)[:, :k_out]
    best_w = dense[row_arange, best_cols]

    # Sort each vertex's influences descending cleanly.
    order = np.argsort(-best_w, axis=1)
    sorted_idx = best_cols[row_arange, order]
    sorted_w = best_w[row_arange, order]
    sums = np.maximum(np.sum(sorted_w, axis=1, keepdims=True), 1e-12)
    norm_w = sorted_w / sums

    result = SparseSkinWeights(
        indices=np.ascontiguousarray(sorted_idx, dtype=np.int32),
        weights=np.ascontiguousarray(norm_w, dtype=np.float32),
    )
    result.validate(n_bones)
    return result

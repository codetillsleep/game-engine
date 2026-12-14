"""Skin weight refinement: simplex projection, Laplacian smoothing, and top-K pruning (P3-14)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from rigcore.schema import SparseSkinWeights


def project_onto_simplex(weights: NDArray[np.float64] | NDArray[np.float32]) -> NDArray[np.float64]:
    """Euclidean projection of each row onto the probability simplex {w >= 0, sum(w) = 1}."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError("weights must be a non-empty 2D array [V, J].")

    n_cols = int(w.shape[1])
    u = np.sort(w, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, n_cols + 1, dtype=np.float64)[None, :]
    cond = (u - cssv / ind) > 0.0
    # Index of last True entry per row (at least column 0 is True unless degenerate NaN/inf).
    rho_idx = np.maximum(np.sum(cond, axis=1) - 1, 0)
    theta = cssv[np.arange(w.shape[0]), rho_idx] / (rho_idx.astype(np.float64) + 1.0)
    proj = np.maximum(w - theta[:, None], 0.0)
    row_sums = np.sum(proj, axis=1, keepdims=True)
    # Uniform fallback if an entire row was non-finite.
    fallback = np.full_like(proj, 1.0 / float(n_cols))
    return np.where(row_sums > 1e-12, proj / np.maximum(row_sums, 1e-12), fallback)


def unify_coincident_weights(
    weights: NDArray[np.float64] | NDArray[np.float32],
    vertices: NDArray[np.float32] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Average weights across coincident vertices (UV seams / split normals) identically."""
    dense = project_onto_simplex(weights)
    v64 = np.asarray(vertices, dtype=np.float64)
    if v64.shape[0] != dense.shape[0] or v64.shape[0] <= 1:
        return dense

    coords = np.round(v64 * 1e4).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    n_unique = int(counts.shape[0])
    if n_unique == int(dense.shape[0]):
        return dense

    summed = np.zeros((n_unique, dense.shape[1]), dtype=np.float64)
    np.add.at(summed, inv, dense)
    averaged = project_onto_simplex(summed / np.maximum(counts, 1)[:, None].astype(np.float64))
    return averaged[inv]


def laplacian_smooth_weights(
    weights: NDArray[np.float64] | NDArray[np.float32],
    faces: NDArray[np.int32] | NDArray[np.int64],
    *,
    vertices: NDArray[np.float32] | NDArray[np.float64] | None = None,
    iterations: int = 2,
    alpha: float = 0.30,
) -> NDArray[np.float64]:
    """Smooth dense vertex weights along triangle mesh edges while keeping rows normalized."""
    dense = project_onto_simplex(weights)
    v64 = np.asarray(vertices, dtype=np.float64) if vertices is not None else None
    inv: NDArray[np.int64] | None = None
    work_dense = dense
    work_n = int(dense.shape[0])
    work_faces = np.asarray(faces, dtype=np.int32)

    if v64 is not None and v64.shape[0] == dense.shape[0] and v64.shape[0] > 1:
        coords = np.round(v64 * 1e4).astype(np.int64)
        _, inv_arr, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
        n_unique = int(counts.shape[0])
        if n_unique < int(dense.shape[0]):
            inv = inv_arr
            summed = np.zeros((n_unique, dense.shape[1]), dtype=np.float64)
            np.add.at(summed, inv, dense)
            work_dense = project_onto_simplex(
                summed / np.maximum(counts, 1)[:, None].astype(np.float64)
            )
            work_n = n_unique
            if work_faces.ndim == 2 and work_faces.shape[0] > 0:
                work_faces = inv[work_faces].astype(np.int32)

    if iterations <= 0 or work_faces.ndim != 2 or work_faces.shape[0] == 0 or alpha <= 0.0:
        return work_dense[inv] if inv is not None else work_dense

    e01 = work_faces[:, [0, 1]]
    e12 = work_faces[:, [1, 2]]
    e20 = work_faces[:, [2, 0]]
    directed = np.vstack([e01, e01[:, ::-1], e12, e12[:, ::-1], e20, e20[:, ::-1]])
    unique_edges = np.unique(directed, axis=0)
    valid = (
        (unique_edges[:, 0] != unique_edges[:, 1])
        & (unique_edges[:, 0] >= 0)
        & (unique_edges[:, 0] < work_n)
        & (unique_edges[:, 1] >= 0)
        & (unique_edges[:, 1] < work_n)
    )
    edges = unique_edges[valid]
    if edges.shape[0] == 0:
        return work_dense[inv] if inv is not None else work_dense

    src_v = edges[:, 0]
    dst_v = edges[:, 1]
    deg = np.bincount(dst_v, minlength=work_n).astype(np.float64)
    has_nbr = deg > 0.0
    safe_deg = np.maximum(deg, 1.0)[:, None]
    blend = min(max(float(alpha), 0.0), 1.0)

    curr = work_dense
    for _ in range(iterations):
        nbr_sum = np.zeros_like(curr)
        np.add.at(nbr_sum, dst_v, curr[src_v])
        nbr_mean = nbr_sum / safe_deg
        updated = np.where(has_nbr[:, None], (1.0 - blend) * curr + blend * nbr_mean, curr)
        curr = project_onto_simplex(updated)
    return curr[inv] if inv is not None else curr


def prune_top_k_weights(
    weights: NDArray[np.float64] | NDArray[np.float32],
    *,
    max_influences: int = 4,
    min_weight: float = 0.01,
) -> SparseSkinWeights:
    """Keep top-K bone weights per vertex, zero entries < min_weight, and renormalize."""
    if not 1 <= max_influences <= 8:
        raise ValueError("max_influences must be within [1, 8].")
    dense = project_onto_simplex(weights)
    n_verts, n_bones = int(dense.shape[0]), int(dense.shape[1])
    k_out = min(max_influences, n_bones)

    row_arange = np.arange(n_verts)[:, None]
    best_cols = np.argpartition(-dense, kth=k_out - 1, axis=1)[:, :k_out]
    best_w = dense[row_arange, best_cols]

    order = np.argsort(-best_w, axis=1)
    sorted_idx = best_cols[row_arange, order]
    sorted_w = best_w[row_arange, order]

    # Prune negligible influences while always keeping the top-1 bone strictly positive.
    keep_mask = sorted_w >= float(min_weight)
    keep_mask[:, 0] = True
    pruned_w = np.where(keep_mask, sorted_w, 0.0)
    sums = np.maximum(np.sum(pruned_w, axis=1, keepdims=True), 1e-12)
    norm_w = pruned_w / sums

    sparse = SparseSkinWeights(
        indices=np.ascontiguousarray(sorted_idx, dtype=np.int32),
        weights=np.ascontiguousarray(norm_w, dtype=np.float32),
    )
    sparse.validate(n_bones)
    return sparse


def refine_skin_weights(
    dense_weights: NDArray[np.float64] | NDArray[np.float32],
    faces: NDArray[np.int32] | NDArray[np.int64],
    *,
    vertices: NDArray[np.float32] | NDArray[np.float64] | None = None,
    max_influences: int = 4,
    min_weight: float = 0.01,
    smooth_iters: int = 2,
    smooth_alpha: float = 0.30,
) -> SparseSkinWeights:
    """Apply simplex projection, Laplacian surface smoothing, and top-K pruning."""
    smoothed = laplacian_smooth_weights(
        dense_weights,
        faces,
        vertices=vertices,
        iterations=smooth_iters,
        alpha=smooth_alpha,
    )
    return prune_top_k_weights(
        smoothed,
        max_influences=max_influences,
        min_weight=min_weight,
    )

"""Geodesic voxel binding baseline separating close limbs by voxel connectivity (P3-16)."""

from __future__ import annotations

import heapq
import math

import numpy as np
from numpy.typing import NDArray

from rigcore.schema import Rig, SparseSkinWeights
from rigcore.skin_refine import refine_skin_weights

_NEIGHBORS_26: tuple[tuple[int, int, int, float], ...] = tuple(
    (dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz))
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
)


def _sample_surface_points(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
    voxel_size: float,
) -> NDArray[np.float64]:
    """Densify triangle interiors adaptively so every occupied voxel on the shell is covered."""
    parts: list[NDArray[np.float64]] = [verts]
    if faces.ndim != 2 or faces.shape[0] == 0:
        return verts

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    edge0 = np.linalg.norm(v1 - v0, axis=1)
    edge1 = np.linalg.norm(v2 - v1, axis=1)
    edge2 = np.linalg.norm(v0 - v2, axis=1)
    max_edge = np.maximum(np.maximum(edge0, edge1), edge2)
    max_subdiv = int(np.clip(math.ceil(float(np.max(max_edge)) / max(voxel_size, 1e-4)), 2, 10))

    bary: list[tuple[float, float, float]] = []
    for i in range(max_subdiv + 1):
        for j in range(max_subdiv + 1 - i):
            k = max_subdiv - i - j
            bary.append(
                (
                    float(i) / float(max_subdiv),
                    float(j) / float(max_subdiv),
                    float(k) / float(max_subdiv),
                )
            )
    bary_arr = np.asarray(bary, dtype=np.float64)  # [S, 3]
    sampled = (
        bary_arr[None, :, 0:1] * v0[:, None, :]
        + bary_arr[None, :, 1:2] * v1[:, None, :]
        + bary_arr[None, :, 2:3] * v2[:, None, :]
    )
    parts.append(sampled.reshape(-1, 3))
    return np.vstack(parts)


def compute_geodesic_voxel_weights(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    rig: Rig,
    *,
    resolution: int = 96,
    max_influences: int = 4,
    falloff_power: float = 3.5,
    smooth_iters: int = 2,
) -> SparseSkinWeights:
    """Compute geodesic voxel skin weights blocking cross-air leakage between adjacent limbs."""
    verts64 = np.asarray(vertices, dtype=np.float64)
    faces32 = np.asarray(faces, dtype=np.int32)
    if verts64.ndim != 2 or verts64.shape[1] != 3 or verts64.shape[0] == 0:
        raise ValueError("vertices must have shape [N, 3] with N >= 1.")

    n_verts = int(verts64.shape[0])
    n_bones = len(rig.bones)
    vmin = np.min(verts64, axis=0)
    vmax = np.max(verts64, axis=0)
    span = vmax - vmin
    diag = float(max(np.linalg.norm(span), 1e-3))
    max_extent = float(max(np.max(span), 1e-3))
    voxel_size = max_extent / float(max(resolution, 16))
    origin = vmin - 1.5 * voxel_size

    surface_pts = _sample_surface_points(verts64, faces32, voxel_size)
    surf_coords = np.floor((surface_pts - origin[None, :]) / voxel_size).astype(np.int64)
    unique_coords = np.unique(surf_coords, axis=0)

    coord_to_vid: dict[tuple[int, int, int], int] = {
        (int(c[0]), int(c[1]), int(c[2])): idx for idx, c in enumerate(unique_coords)
    }
    n_vox = len(unique_coords)

    # Prebuild sparse 26-neighbor adjacency graph over occupied surface voxels.
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_vox)]
    for vid, c in enumerate(unique_coords):
        cx, cy, cz = int(c[0]), int(c[1]), int(c[2])
        nbrs: list[tuple[int, float]] = []
        for dx, dy, dz, step_len in _NEIGHBORS_26:
            nid = coord_to_vid.get((cx + dx, cy + dy, cz + dz))
            if nid is not None:
                nbrs.append((nid, step_len * voxel_size))
        adj[vid] = nbrs

    vox_centers = origin[None, :] + (unique_coords.astype(np.float64) + 0.5) * voxel_size
    vert_coords = np.floor((verts64 - origin[None, :]) / voxel_size).astype(np.int64)
    vert_vids = np.asarray(
        [coord_to_vid[(int(c[0]), int(c[1]), int(c[2]))] for c in vert_coords],
        dtype=np.int64,
    )

    heads = np.asarray([b.head for b in rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in rig.bones], dtype=np.float64)

    geodesic_dists = np.full((n_verts, n_bones), fill_value=1e6, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, 7, dtype=np.float64)

    for b_idx in range(n_bones):
        seg_pts = heads[b_idx : b_idx + 1] + ts[:, None] * (
            tails[b_idx : b_idx + 1] - heads[b_idx : b_idx + 1]
        )
        # Seed bone from nearest surface voxel to each sample along the bone segment
        dist_arr = np.full((n_vox,), fill_value=math.inf, dtype=np.float64)
        heap: list[tuple[float, int]] = []
        diff = vox_centers[:, None, :] - seg_pts[None, :, :]
        vox_to_seg = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        min_vox_d = float(np.min(vox_to_seg))
        seed_mask = vox_to_seg <= (min_vox_d + 1.15 * voxel_size)
        for svid in np.flatnonzero(seed_mask):
            vid_int = int(svid)
            d0 = float(vox_to_seg[vid_int])
            if d0 < dist_arr[vid_int]:
                dist_arr[vid_int] = d0
                heapq.heappush(heap, (d0, vid_int))

        while heap:
            d_curr, u = heapq.heappop(heap)
            if d_curr > dist_arr[u]:
                continue
            for v_nbr, edge_w in adj[u]:
                cand = d_curr + edge_w
                if cand < dist_arr[v_nbr]:
                    dist_arr[v_nbr] = cand
                    heapq.heappush(heap, (cand, v_nbr))

        vert_d = dist_arr[vert_vids]
        # Fallback for disconnected mesh islands so every vertex gets finite distance
        if not bool(np.all(np.isfinite(vert_d))):
            v_diff = verts64[:, None, :] - seg_pts[None, :, :]
            euc_d = np.sqrt(np.min(np.sum(v_diff * v_diff, axis=2), axis=1)) + diag
            vert_d = np.where(np.isfinite(vert_d), vert_d, euc_d)
        geodesic_dists[:, b_idx] = vert_d

    eps = diag * 0.025
    raw_weights = np.power(np.maximum(geodesic_dists, 0.0) + eps, -falloff_power)
    row_sums = np.maximum(np.sum(raw_weights, axis=1, keepdims=True), 1e-12)
    dense = raw_weights / row_sums
    return refine_skin_weights(
        dense,
        faces32,
        max_influences=max_influences,
        min_weight=0.01,
        smooth_iters=smooth_iters,
    )

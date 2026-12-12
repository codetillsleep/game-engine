"""Deterministic mesh graph feature builder (faces + kNN edges) (P2-14)."""

from __future__ import annotations

from collections import defaultdict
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

_CURVATURE_CLIP = 1e4
_MIN_DENSITY_EDGE_LEN = 1e-4


@dataclass(frozen=True)
class MeshGraphFeature:
    """Graph representation with vertex features and face + kNN edge features.

    node_features: [V, 9] = [x, y, z, nx, ny, nz, mean_curv, gauss_curv, density]
    edge_index:    [2, E] directed (src, dst) sorted lexicographically
    edge_features: [E, 5] = [length, dihedral_rad, dx, dy, dz]
    edge_kind:     [E]    uint8 (0=face_only, 1=knn_only, 2=face_and_knn)
    """

    node_features: NDArray[np.float32]
    edge_index: NDArray[np.int32]
    edge_features: NDArray[np.float32]
    edge_kind: NDArray[np.uint8]
    forward_transform: NDArray[np.float64]
    inverse_transform: NDArray[np.float64]
    knn_k: int
    seed: int
    input_sha256: str
    schema_version: str = FEATURE_SCHEMA_VERSION
    pipeline_version: str = FEATURE_PIPELINE_VERSION


def _compute_knn_edges(pos_norm: NDArray[np.float64], knn_k: int) -> NDArray[np.int64]:
    """Return sorted unique directed kNN edges [(src, dst), ...] with deterministic ties."""
    n_verts = int(pos_norm.shape[0])
    k_eff = min(knn_k, max(0, n_verts - 1))
    if k_eff == 0 or n_verts <= 1:
        return np.zeros((0, 2), dtype=np.int64)

    norms_sq = np.sum(pos_norm * pos_norm, axis=1)
    src_parts: list[NDArray[np.int64]] = []
    dst_parts: list[NDArray[np.int64]] = []
    batch_size = 256

    for start in range(0, n_verts, batch_size):
        end = min(start + batch_size, n_verts)
        block = pos_norm[start:end]
        b_norms = norms_sq[start:end][:, None]
        dists = np.maximum(b_norms + norms_sq[None, :] - 2.0 * (block @ pos_norm.T), 0.0)
        row_ids = np.arange(start, end, dtype=np.int64)
        dists[np.arange(end - start), row_ids] = np.inf

        if n_verts <= 4096:
            # Stable argsort breaks equal-distance ties deterministically by ascending vertex id.
            order = np.argsort(dists, axis=1, kind="stable")[:, :k_eff]
        else:
            order = np.empty((end - start, k_eff), dtype=np.int64)
            part = np.argpartition(dists, k_eff - 1, axis=1)[:, :k_eff]
            for local_idx in range(end - start):
                row = dists[local_idx]
                kth_val = float(np.max(row[part[local_idx]]))
                cands = np.flatnonzero(row <= kth_val + 1e-12)
                cands_sorted = cands[np.argsort(row[cands], kind="stable")]
                order[local_idx] = cands_sorted[:k_eff]

        src_parts.append(np.repeat(row_ids, k_eff))
        dst_parts.append(order.reshape(-1).astype(np.int64))

    src_all = np.concatenate(src_parts)
    dst_all = np.concatenate(dst_parts)
    return np.column_stack([src_all, dst_all])


def _sanitize_curvatures(values: NDArray[np.float64]) -> NDArray[np.float64]:
    clean = np.where(np.isfinite(values), values, 0.0)
    return np.asarray(np.clip(clean, -_CURVATURE_CLIP, _CURVATURE_CLIP), dtype=np.float64)


def build_mesh_graph(
    mesh: CanonicalMesh,
    *,
    knn_k: int = 8,
    seed: int = 0,
) -> MeshGraphFeature:
    """Build deterministic vertex/edge graph combining face topology and spatial kNN."""
    if knn_k < 0:
        raise ValueError("knn_k must be non-negative.")

    n_verts = int(mesh.vertices.shape[0])
    bbox_tf = compute_unit_bbox_transform(mesh.vertices)
    pos_norm = apply_affine_points(mesh.vertices, bbox_tf.forward_transform)

    if n_verts == 0:
        return MeshGraphFeature(
            node_features=np.zeros((0, 9), dtype=np.float32),
            edge_index=np.zeros((2, 0), dtype=np.int32),
            edge_features=np.zeros((0, 5), dtype=np.float32),
            edge_kind=np.zeros((0,), dtype=np.uint8),
            forward_transform=bbox_tf.forward_transform,
            inverse_transform=bbox_tf.inverse_transform,
            knn_k=int(knn_k),
            seed=int(seed),
            input_sha256=mesh.meta.sha256 or compute_canonical_hash(mesh),
        )

    curv_fields = compute_vertex_curvatures(mesh)
    v_normals64 = curv_fields.unit_vertex_normals
    stored_vn = mesh.vertex_normals.astype(np.float64)
    vn_lens = np.linalg.norm(v_normals64, axis=1)
    stored_lens = np.linalg.norm(stored_vn, axis=1)
    safe_normals = np.where(
        vn_lens[:, None] > 1e-12,
        v_normals64,
        np.where(
            stored_lens[:, None] > 1e-12,
            stored_vn / np.maximum(stored_lens, 1e-12)[:, None],
            0.0,
        ),
    )

    mean_curv = _sanitize_curvatures(curv_fields.mean_curvature)
    gauss_curv = _sanitize_curvatures(curv_fields.gaussian_curvature)

    faces = mesh.faces
    n_faces = int(faces.shape[0])

    # Unit face normals in float64 for dihedral computation.
    if n_faces > 0:
        tri_v0 = pos_norm[faces[:, 0]]
        tri_v1 = pos_norm[faces[:, 1]]
        tri_v2 = pos_norm[faces[:, 2]]
        f_cross = np.cross(tri_v1 - tri_v0, tri_v2 - tri_v0)
        f_len = np.linalg.norm(f_cross, axis=1)
        unit_fn = np.where(
            f_len[:, None] > 1e-15,
            f_cross / np.maximum(f_len, 1e-15)[:, None],
            0.0,
        )
    else:
        unit_fn = np.zeros((0, 3), dtype=np.float64)

    undirected_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for f_idx in range(n_faces):
        a, b, c = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            undirected_faces[key].append(f_idx)

    # Local vertex density = 1 / mean(normalized incident face-edge length).
    edge_len_sum = np.zeros((n_verts,), dtype=np.float64)
    edge_deg = np.zeros((n_verts,), dtype=np.int64)
    face_edge_dihedral: dict[tuple[int, int], float] = {}
    face_directed_pairs: list[tuple[int, int]] = []

    for (u, v), inc_faces in undirected_faces.items():
        diff = pos_norm[v] - pos_norm[u]
        dist = float(np.linalg.norm(diff))
        edge_len_sum[u] += dist
        edge_len_sum[v] += dist
        edge_deg[u] += 1
        edge_deg[v] += 1

        if len(inc_faces) == 2:
            n1 = unit_fn[inc_faces[0]]
            n2 = unit_fn[inc_faces[1]]
            if float(np.linalg.norm(n1)) > 0.5 and float(np.linalg.norm(n2)) > 0.5:
                dot = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
                dihedral = float(np.arccos(dot))
            else:
                dihedral = 0.0
        else:
            dihedral = 0.0

        face_edge_dihedral[(u, v)] = dihedral
        face_directed_pairs.append((u, v))
        face_directed_pairs.append((v, u))

    density = np.where(
        edge_deg > 0,
        1.0 / np.maximum(edge_len_sum / np.maximum(edge_deg, 1), _MIN_DENSITY_EDGE_LEN),
        0.0,
    )

    node_features = np.column_stack(
        [
            pos_norm,
            safe_normals,
            mean_curv,
            gauss_curv,
            density,
        ]
    ).astype(np.float32)

    knn_pairs = _compute_knn_edges(pos_norm, knn_k)
    face_set = set(face_directed_pairs)
    knn_set = {(int(r[0]), int(r[1])) for r in knn_pairs if int(r[0]) != int(r[1])}
    all_edges = sorted(face_set | knn_set)

    n_edges = len(all_edges)
    if n_edges == 0:
        return MeshGraphFeature(
            node_features=node_features,
            edge_index=np.zeros((2, 0), dtype=np.int32),
            edge_features=np.zeros((0, 5), dtype=np.float32),
            edge_kind=np.zeros((0,), dtype=np.uint8),
            forward_transform=bbox_tf.forward_transform,
            inverse_transform=bbox_tf.inverse_transform,
            knn_k=int(knn_k),
            seed=int(seed),
            input_sha256=mesh.meta.sha256 or compute_canonical_hash(mesh),
        )

    edge_arr = np.asarray(all_edges, dtype=np.int32)
    src = edge_arr[:, 0]
    dst = edge_arr[:, 1]
    rel_pos = pos_norm[dst] - pos_norm[src]
    lengths = np.linalg.norm(rel_pos, axis=1)

    dihedrals = np.zeros((n_edges,), dtype=np.float64)
    kinds = np.zeros((n_edges,), dtype=np.uint8)
    for idx, pair in enumerate(all_edges):
        u, v = pair
        in_face = pair in face_set
        in_knn = pair in knn_set
        if in_face and in_knn:
            kinds[idx] = 2
        elif in_knn:
            kinds[idx] = 1
        else:
            kinds[idx] = 0
        if in_face:
            key = (u, v) if u < v else (v, u)
            dihedrals[idx] = face_edge_dihedral[key]

    edge_features = np.column_stack([lengths, dihedrals, rel_pos]).astype(np.float32)
    edge_index = np.vstack([src, dst]).astype(np.int32)

    return MeshGraphFeature(
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        edge_kind=kinds,
        forward_transform=bbox_tf.forward_transform,
        inverse_transform=bbox_tf.inverse_transform,
        knn_k=int(knn_k),
        seed=int(seed),
        input_sha256=mesh.meta.sha256 or compute_canonical_hash(mesh),
    )

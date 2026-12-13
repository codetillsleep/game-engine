"""Non-destructive mesh repair operations producing a new CanonicalMesh + change log (P2-07)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from meshcore.analysis.report import AnalysisReport, analyze_mesh
from meshcore.analysis.topology import build_topology_adjacency
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash

RepairOpName = Literal[
    "merge_duplicates",
    "drop_degenerate",
    "stitch_t_junctions",
    "split_non_manifold",
    "drop_loose_parts",
    "fill_small_holes",
    "fix_winding",
]

REPAIR_OPERATIONS: tuple[RepairOpName, ...] = (
    "merge_duplicates",
    "drop_degenerate",
    "stitch_t_junctions",
    "split_non_manifold",
    "drop_loose_parts",
    "fill_small_holes",
    "fix_winding",
)


@dataclass(frozen=True)
class RepairChangeEntry:
    """Audit record for a single mesh repair step."""

    operation: str
    applied: bool
    summary: str
    details: dict[str, int | float | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "applied": self.applied,
            "summary": self.summary,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepairChangeEntry:
        return cls(
            operation=str(data["operation"]),
            applied=bool(data["applied"]),
            summary=str(data["summary"]),
            details=dict(data.get("details", {})),
        )


@dataclass(frozen=True)
class RepairResult:
    """Result of applying reversible mesh repair operations."""

    mesh: CanonicalMesh
    operations_requested: list[str]
    change_log: list[RepairChangeEntry]
    before_sha256: str
    after_sha256: str
    before_report: AnalysisReport
    after_report: AnalysisReport

    def changelog_dict(self) -> dict[str, Any]:
        """Return JSON-serializable repair changelog summary."""
        return {
            "before_sha256": self.before_sha256,
            "after_sha256": self.after_sha256,
            "operations_requested": self.operations_requested,
            "before_score": self.before_report.rig_readiness.score,
            "after_score": self.after_report.rig_readiness.score,
            "before_grade": self.before_report.rig_readiness.grade,
            "after_grade": self.after_report.rig_readiness.grade,
            "changes": [entry.to_dict() for entry in self.change_log],
        }


def _compute_normals(
    verts64: NDArray[np.float64],
    faces32: NDArray[np.int32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute unit face normals and angle-weighted unit vertex normals."""
    v0 = verts64[faces32[:, 0]]
    v1 = verts64[faces32[:, 1]]
    v2 = verts64[faces32[:, 2]]
    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    cross = np.asarray(np.cross(e01, -e20), dtype=np.float64)
    cnorm = np.asarray(np.linalg.norm(cross, axis=1), dtype=np.float64)
    safe_c = np.maximum(cnorm, 1e-18)[:, None]
    unit_fn = np.where(cnorm[:, None] > 1e-18, cross / safe_c, np.array([0.0, 1.0, 0.0]))

    def _angles(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(np.arctan2(cnorm, np.sum(a * b, axis=1)), dtype=np.float64)

    a0 = _angles(e01, -e20)
    a1 = _angles(-e01, e12)
    a2 = _angles(e20, -e12)

    wn = np.zeros((verts64.shape[0], 3), dtype=np.float64)
    np.add.at(wn, faces32[:, 0], unit_fn * a0[:, None])
    np.add.at(wn, faces32[:, 1], unit_fn * a1[:, None])
    np.add.at(wn, faces32[:, 2], unit_fn * a2[:, None])

    wn_lens = np.asarray(np.linalg.norm(wn, axis=1), dtype=np.float64)
    unit_vn = np.where(wn_lens[:, None] > 1e-18, wn / np.maximum(wn_lens, 1e-18)[:, None], 0.0)
    zero_mask = wn_lens <= 1e-18
    if np.any(zero_mask):
        unit_vn[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    return (
        np.ascontiguousarray(unit_vn, dtype=np.float32),
        np.ascontiguousarray(unit_fn, dtype=np.float32),
    )


def _compact_vertices(
    verts64: NDArray[np.float64],
    faces32: NDArray[np.int32],
    old_vertex_map: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32] | None]:
    """Remove unreferenced vertices and remap face indices deterministically."""
    if faces32.shape[0] == 0:
        raise ValueError("Repair operation produced zero valid triangles.")
    used = np.unique(faces32.reshape(-1))
    if used.shape[0] == verts64.shape[0]:
        return verts64, faces32, old_vertex_map
    remap = np.full((verts64.shape[0],), -1, dtype=np.int32)
    remap[used] = np.arange(used.shape[0], dtype=np.int32)
    new_verts = np.asarray(verts64[used], dtype=np.float64)
    new_faces = np.ascontiguousarray(remap[faces32], dtype=np.int32)
    new_map = (
        np.ascontiguousarray(old_vertex_map[used], dtype=np.int32)
        if old_vertex_map is not None
        else np.ascontiguousarray(used, dtype=np.int32)
    )
    return new_verts, new_faces, new_map


def _rebuild_canonical_mesh(
    source: CanonicalMesh,
    verts64: NDArray[np.float64],
    faces32: NDArray[np.int32],
    *,
    preserve_topology_attrs: bool = False,
    old_vertex_map: NDArray[np.int32] | None = None,
    extra_warning: str | None = None,
) -> CanonicalMesh:
    """Create a fresh immutable CanonicalMesh with updated normals, stats, bbox, and hash."""
    if faces32.shape[0] == 0 or verts64.shape[0] == 0:
        raise ValueError("Repaired mesh cannot be empty.")

    verts32 = np.ascontiguousarray(verts64, dtype=np.float32)
    faces_c = np.ascontiguousarray(faces32, dtype=np.int32)
    vnorm, fnorm = _compute_normals(verts64, faces_c)

    if preserve_topology_attrs and faces_c.shape[0] == source.face_to_polygon.shape[0]:
        fpoly = source.face_to_polygon.copy()
        uv = source.uv.copy() if source.uv is not None else None
        loop_to_v = source.loop_to_vertex.copy() if source.loop_to_vertex is not None else None
        vcolors = source.vertex_colors.copy() if source.vertex_colors is not None else None
        skeleton = source.skeleton
    else:
        fpoly = np.arange(faces_c.shape[0], dtype=np.int32)
        uv = None
        loop_to_v = None
        skeleton = None
        if source.vertex_colors is not None and old_vertex_map is not None:
            valid_map = (old_vertex_map >= 0) & (old_vertex_map < source.vertex_colors.shape[0])
            if bool(np.all(valid_map)):
                vcolors = np.ascontiguousarray(source.vertex_colors[old_vertex_map], dtype=np.uint8)
            else:
                vcolors = None
        else:
            vcolors = None

    bmin = np.min(verts64, axis=0)
    bmax = np.max(verts64, axis=0)
    warnings = list(source.meta.warnings)
    if extra_warning and extra_warning not in warnings:
        warnings.append(extra_warning)

    meta = CanonicalMeta(
        source_format=source.meta.source_format,
        units=source.meta.units,
        sha256="",
        schema_version=source.meta.schema_version,
        source_units=source.meta.source_units,
        source_up=source.meta.source_up,
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        topology_stats={
            "vertex_count": int(verts32.shape[0]),
            "face_count": int(faces_c.shape[0]),
        },
        warnings=warnings,
        has_skeleton=skeleton is not None,
        has_animation=source.meta.has_animation if skeleton is not None else False,
        animation_names=list(source.meta.animation_names) if skeleton is not None else [],
    )
    rebuilt = CanonicalMesh(
        vertices=verts32,
        faces=faces_c,
        face_to_polygon=fpoly,
        vertex_normals=vnorm,
        face_normals=fnorm,
        transform_to_source=source.transform_to_source.copy(),
        meta=meta,
        uv=uv,
        loop_to_vertex=loop_to_v,
        vertex_colors=vcolors,
        materials=list(source.materials),
        skeleton=skeleton,
    )
    meta.sha256 = compute_canonical_hash(rebuilt)
    return rebuilt


def merge_duplicates(
    mesh: CanonicalMesh,
    *,
    tol: float = 1e-6,
) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Weld vertices within Euclidean distance <= tol and compact unreferenced vertices."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    n = int(verts64.shape[0])

    inv_tol = 1.0 / max(tol, 1e-12)
    tol_sq = tol * tol
    cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    quantized = np.floor(verts64 * inv_tol).astype(np.int64)
    for i in range(n):
        cells[(int(quantized[i, 0]), int(quantized[i, 1]), int(quantized[i, 2]))].append(i)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) >= (0, 0, 0)
    ]

    for (cx, cy, cz), indices in cells.items():
        m = len(indices)
        for ia in range(m):
            i = indices[ia]
            pi = verts64[i]
            for ib in range(ia + 1, m):
                j = indices[ib]
                diff = pi - verts64[j]
                if float(np.dot(diff, diff)) <= tol_sq:
                    union(i, j)
        for dx, dy, dz in offsets:
            if dx == 0 and dy == 0 and dz == 0:
                continue
            nbrs = cells.get((cx + dx, cy + dy, cz + dz))
            if not nbrs:
                continue
            for i in indices:
                pi = verts64[i]
                for j in nbrs:
                    diff = pi - verts64[j]
                    if float(np.dot(diff, diff)) <= tol_sq:
                        union(i, j)

    roots = np.asarray([find(i) for i in range(n)], dtype=np.int32)
    unique_roots = np.unique(roots)
    merged_count = n - int(unique_roots.shape[0])

    # Average positions per welded cluster so centroid stays centered before remapping.
    cluster_map = np.full((n,), -1, dtype=np.int32)
    cluster_map[unique_roots] = np.arange(unique_roots.shape[0], dtype=np.int32)
    new_idx_for_old = cluster_map[roots]

    sum_pos = np.zeros((unique_roots.shape[0], 3), dtype=np.float64)
    counts = np.zeros((unique_roots.shape[0],), dtype=np.float64)
    np.add.at(sum_pos, new_idx_for_old, verts64)
    np.add.at(counts, new_idx_for_old, 1.0)
    welded_verts = sum_pos / np.maximum(counts, 1.0)[:, None]
    welded_faces = np.ascontiguousarray(new_idx_for_old[faces], dtype=np.int32)

    comp_verts, comp_faces, old_map = _compact_vertices(
        welded_verts,
        welded_faces,
        old_vertex_map=unique_roots.astype(np.int32),
    )
    dropped_unref = int(welded_verts.shape[0] - comp_verts.shape[0])
    changed = merged_count > 0 or dropped_unref > 0

    if not changed:
        return mesh, RepairChangeEntry(
            operation="merge_duplicates",
            applied=False,
            summary="No duplicate or unreferenced vertices found.",
            details={"merged_vertices": 0, "dropped_unreferenced": 0},
        )

    rebuilt = _rebuild_canonical_mesh(mesh, comp_verts, comp_faces, old_vertex_map=old_map)
    return rebuilt, RepairChangeEntry(
        operation="merge_duplicates",
        applied=True,
        summary=(
            f"Merged {merged_count} duplicate vertex/vertices and dropped "
            f"{dropped_unref} unreferenced vertex/vertices."
        ),
        details={
            "merged_vertices": merged_count,
            "dropped_unreferenced": dropped_unref,
        },
    )


def drop_degenerate(
    mesh: CanonicalMesh,
    *,
    area_tol: float = 1e-12,
) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Drop triangles with repeated indices or near-zero area and compact unused vertices."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]
    cross = np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    repeated = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    )
    keep_mask = (~repeated) & (areas > area_tol)
    dropped = int(faces.shape[0] - int(np.sum(keep_mask)))

    if dropped == 0:
        return mesh, RepairChangeEntry(
            operation="drop_degenerate",
            applied=False,
            summary="No degenerate faces found.",
            details={"dropped_faces": 0},
        )

    kept_faces = np.ascontiguousarray(faces[keep_mask], dtype=np.int32)
    comp_verts, comp_faces, old_map = _compact_vertices(verts64, kept_faces)
    rebuilt = _rebuild_canonical_mesh(mesh, comp_verts, comp_faces, old_vertex_map=old_map)
    return rebuilt, RepairChangeEntry(
        operation="drop_degenerate",
        applied=True,
        summary=f"Dropped {dropped} degenerate triangle(s).",
        details={"dropped_faces": dropped, "remaining_faces": int(comp_faces.shape[0])},
    )


def _subdivide_triangle_by_edge_splits(
    a: int,
    b: int,
    c: int,
    s_ab: list[int],
    s_bc: list[int],
    s_ca: list[int],
) -> list[tuple[int, int, int]]:
    """Conformally split a CCW triangle along 0, 1, 2, or 3 boundary split chains."""
    split_count = int(bool(s_ab)) + int(bool(s_bc)) + int(bool(s_ca))
    if split_count == 0:
        return [(a, b, c)]

    if split_count == 1:
        if s_ab:
            u, v, opp, splits = a, b, c, s_ab
        elif s_bc:
            u, v, opp, splits = b, c, a, s_bc
        else:
            u, v, opp, splits = c, a, b, s_ca
        chain = [u, *splits, v]
        return [(chain[i], chain[i + 1], opp) for i in range(len(chain) - 1)]

    if split_count == 2:
        if not s_ca:
            ca, cb, cc, first_s, second_s = a, b, c, s_ab, s_bc
        elif not s_ab:
            ca, cb, cc, first_s, second_s = b, c, a, s_bc, s_ca
        else:
            ca, cb, cc, first_s, second_s = c, a, b, s_ca, s_ab
        out: list[tuple[int, int, int]] = []
        ab_prefix = [ca, *first_s]
        for i in range(len(ab_prefix) - 1):
            out.append((ab_prefix[i], ab_prefix[i + 1], cc))
        pivot = first_s[-1]
        bc_chain = [cb, *second_s, cc]
        for i in range(len(bc_chain) - 1):
            out.append((bc_chain[i], bc_chain[i + 1], pivot))
        return out

    m_ab = len(s_ab) // 2
    m_bc = len(s_bc) // 2
    m_ca = len(s_ca) // 2
    p_ab = s_ab[m_ab]
    p_bc = s_bc[m_bc]
    p_ca = s_ca[m_ca]
    return [
        (p_ab, p_bc, p_ca),
        *_subdivide_triangle_by_edge_splits(
            a, p_ab, p_ca, s_ab[:m_ab], [], s_ca[m_ca + 1 :]
        ),
        *_subdivide_triangle_by_edge_splits(
            b, p_bc, p_ab, s_bc[:m_bc], [], s_ab[m_ab + 1 :]
        ),
        *_subdivide_triangle_by_edge_splits(
            c, p_ca, p_bc, s_ca[:m_ca], [], s_bc[m_bc + 1 :]
        ),
    ]


def stitch_t_junctions(
    mesh: CanonicalMesh,
    *,
    tol_ratio: float = 0.015,
) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Split open-boundary triangle edges that pass over nearby boundary vertices."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    if verts64.shape[0] < 3 or faces.shape[0] == 0:
        return mesh, RepairChangeEntry(
            operation="stitch_t_junctions",
            applied=False,
            summary="No T-junction seams detected.",
            details={"stitched_vertices": 0, "split_edges": 0},
        )

    bmin = np.min(verts64, axis=0)
    bmax = np.max(verts64, axis=0)
    bbox_diag = float(max(np.linalg.norm(bmax - bmin), 1e-3))

    # Weld micro-gap open-boundary seam corners before running T-junction edge splits.
    welded_corners = 0
    seam_tol = min(max(bbox_diag * 0.0005, 1e-4), 1e-3)
    seam_tol_sq = seam_tol * seam_tol
    same_tri_pairs: set[tuple[int, int]] = set()
    init_edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for fi in range(faces.shape[0]):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            pair = (u, v) if u < v else (v, u)
            same_tri_pairs.add(pair)
            if u != v:
                init_edge_counts[pair] += 1

    boundary_corner_verts = sorted(
        {vi for edge, cnt in init_edge_counts.items() if cnt == 1 for vi in edge}
    )
    if len(boundary_corner_verts) > 1:
        b_grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for vi in boundary_corner_verts:
            p = verts64[vi]
            key = (
                int(np.floor(p[0] / seam_tol)),
                int(np.floor(p[1] / seam_tol)),
                int(np.floor(p[2] / seam_tol)),
            )
            b_grid[key].append(vi)

        uf_parent = list(range(verts64.shape[0]))

        def _uf_find(x: int) -> int:
            while uf_parent[x] != x:
                uf_parent[x] = uf_parent[uf_parent[x]]
                x = uf_parent[x]
            return x

        for vi in boundary_corner_verts:
            p = verts64[vi]
            gx = int(np.floor(p[0] / seam_tol))
            gy = int(np.floor(p[1] / seam_tol))
            gz = int(np.floor(p[2] / seam_tol))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for vj in b_grid.get((gx + dx, gy + dy, gz + dz), ()):
                            if vj <= vi or (vi, vj) in same_tri_pairs:
                                continue
                            diff = verts64[vj] - p
                            if float(np.dot(diff, diff)) <= seam_tol_sq:
                                ra, rb = _uf_find(vi), _uf_find(vj)
                                if ra != rb:
                                    if ra < rb:
                                        uf_parent[rb] = ra
                                    else:
                                        uf_parent[ra] = rb

        clusters: dict[int, list[int]] = defaultdict(list)
        for vi in boundary_corner_verts:
            clusters[_uf_find(vi)].append(vi)

        remap = np.arange(verts64.shape[0], dtype=np.int32)
        for members in clusters.values():
            if len(members) <= 1:
                continue
            shares_edge = any(
                (min(members[i], members[j]), max(members[i], members[j])) in same_tri_pairs
                for i in range(len(members))
                for j in range(i + 1, len(members))
            )
            if shares_edge:
                continue
            rep = min(members)
            verts64[rep] = np.mean(verts64[members], axis=0)
            for m in members:
                if m != rep:
                    remap[m] = rep
                    welded_corners += 1

        if welded_corners > 0:
            faces = np.ascontiguousarray(remap[faces], dtype=np.int32)
            non_degen = (
                (faces[:, 0] != faces[:, 1])
                & (faces[:, 1] != faces[:, 2])
                & (faces[:, 0] != faces[:, 2])
            )
            faces = np.ascontiguousarray(faces[non_degen], dtype=np.int32)
            verts64, faces, _unused_map = _compact_vertices(verts64, faces)

    total_splits = 0
    total_edges_split = 0

    for _ in range(2):
        edge_counts: dict[tuple[int, int], tuple[int, int, int]] = {}
        for fi in range(faces.shape[0]):
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                if u == v:
                    continue
                ek = (u, v) if u < v else (v, u)
                rec = edge_counts.get(ek)
                if rec is None:
                    edge_counts[ek] = (1, u, v)
                else:
                    edge_counts[ek] = (rec[0] + 1, rec[1], rec[2])

        boundary_edges = [(u, v) for cnt, u, v in edge_counts.values() if cnt == 1]
        if not boundary_edges:
            break

        boundary_verts = sorted({vi for edge in boundary_edges for vi in edge})
        if len(boundary_verts) < 3:
            break

        cell_size = max(bbox_diag * 0.03, 1e-3)
        grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for vi in boundary_verts:
            p = verts64[vi]
            key = (
                int(np.floor(p[0] / cell_size)),
                int(np.floor(p[1] / cell_size)),
                int(np.floor(p[2] / cell_size)),
            )
            grid[key].append(vi)

        splits_by_edge: dict[tuple[int, int], list[int]] = {}
        for eu, ev in boundary_edges:
            va = verts64[eu]
            vb = verts64[ev]
            edge_vec = vb - va
            len_sq = float(np.dot(edge_vec, edge_vec))
            edge_len = float(np.sqrt(len_sq))
            if edge_len <= 1e-6:
                continue

            tol = min(max(edge_len * tol_ratio, 1.5e-4), max(bbox_diag * 0.0025, 4e-4))
            tol_sq = tol * tol
            ex_min = np.minimum(va, vb) - tol
            ex_max = np.maximum(va, vb) + tol

            c0 = np.floor(ex_min / cell_size).astype(np.int64)
            c1 = np.floor(ex_max / cell_size).astype(np.int64)
            if int(np.max(c1 - c0)) <= 8:
                candidates: list[int] = []
                for gx in range(int(c0[0]), int(c1[0]) + 1):
                    for gy in range(int(c0[1]), int(c1[1]) + 1):
                        for gz in range(int(c0[2]), int(c1[2]) + 1):
                            candidates.extend(grid.get((gx, gy, gz), ()))
            else:
                candidates = boundary_verts

            raw_hits: list[tuple[float, float, int]] = []
            for vp_idx in candidates:
                if vp_idx in (eu, ev):
                    continue
                vp = verts64[vp_idx]
                if bool(np.any(vp < ex_min) or np.any(vp > ex_max)):
                    continue
                rel = vp - va
                rel_b = vp - vb
                if float(np.dot(rel, rel)) <= 1e-8 or float(np.dot(rel_b, rel_b)) <= 1e-8:
                    continue
                t = float(np.dot(rel, edge_vec)) / len_sq
                if t <= 0.01 or t >= 0.99:
                    continue
                perp = rel - t * edge_vec
                perp_sq = float(np.dot(perp, perp))
                if perp_sq <= tol_sq:
                    raw_hits.append((t, perp_sq, vp_idx))

            if not raw_hits:
                continue
            raw_hits.sort(key=lambda item: (item[0], item[1]))
            dedup_verts: list[int] = []
            prev_t = -1.0
            for t, _psq, vp_idx in raw_hits:
                if prev_t >= 0.0 and abs(t - prev_t) < 1e-4:
                    continue
                dedup_verts.append(vp_idx)
                prev_t = t
            if dedup_verts:
                splits_by_edge[(eu, ev)] = dedup_verts

        if not splits_by_edge:
            break

        next_faces: list[tuple[int, int, int]] = []
        pass_splits = 0
        for fi in range(faces.shape[0]):
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            s_ab = splits_by_edge.get((a, b), [])
            s_bc = splits_by_edge.get((b, c), [])
            s_ca = splits_by_edge.get((c, a), [])
            if not s_ab and not s_bc and not s_ca:
                next_faces.append((a, b, c))
                continue

            orig_cross = np.cross(verts64[b] - verts64[a], verts64[c] - verts64[a])
            orig_norm_len = float(np.linalg.norm(orig_cross))
            if orig_norm_len <= 1e-12:
                next_faces.append((a, b, c))
                continue
            orig_norm = orig_cross / orig_norm_len

            sub_tris = _subdivide_triangle_by_edge_splits(a, b, c, s_ab, s_bc, s_ca)
            all_valid = True
            for sa, sb, sc in sub_tris:
                sub_cross = np.cross(verts64[sb] - verts64[sa], verts64[sc] - verts64[sa])
                sub_len = float(np.linalg.norm(sub_cross))
                if 0.5 * sub_len <= 1e-12:
                    all_valid = False
                    break
                sub_norm = sub_cross / sub_len
                if float(np.dot(sub_norm, orig_norm)) <= 0.05:
                    all_valid = False
                    break

            if all_valid:
                next_faces.extend(sub_tris)
                edges_here = int(bool(s_ab)) + int(bool(s_bc)) + int(bool(s_ca))
                splits_here = len(s_ab) + len(s_bc) + len(s_ca)
                total_edges_split += edges_here
                total_splits += splits_here
                pass_splits += splits_here
            else:
                next_faces.append((a, b, c))

        faces = np.asarray(next_faces, dtype=np.int32)
        if pass_splits == 0:
            break

    if total_splits == 0 and welded_corners == 0:
        return mesh, RepairChangeEntry(
            operation="stitch_t_junctions",
            applied=False,
            summary="No T-junction seams detected.",
            details={
                "stitched_vertices": 0,
                "split_edges": 0,
                "welded_seam_corners": 0,
            },
        )

    rebuilt = _rebuild_canonical_mesh(mesh, verts64, faces)
    summary_parts: list[str] = []
    if welded_corners > 0:
        summary_parts.append(f"Welded {welded_corners} open-boundary seam corner(s).")
    if total_splits > 0:
        summary_parts.append(
            f"Stitched {total_splits} T-junction vertex/vertices across "
            f"{total_edges_split} edge(s)."
        )
    return rebuilt, RepairChangeEntry(
        operation="stitch_t_junctions",
        applied=True,
        summary=" ".join(summary_parts),
        details={
            "stitched_vertices": total_splits,
            "split_edges": total_edges_split,
            "welded_seam_corners": welded_corners,
        },
    )


def split_non_manifold(mesh: CanonicalMesh) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Detach excess faces on non-manifold edges and split multi-fan pinch vertices."""
    verts_list: list[list[float]] = mesh.vertices.astype(np.float64).tolist()
    faces = mesh.faces.astype(np.int32).copy()
    old_map: list[int] = list(range(len(verts_list)))

    def _dup_vertex(vi: int) -> int:
        new_id = len(verts_list)
        verts_list.append(list(verts_list[vi]))
        old_map.append(old_map[vi])
        return new_id

    # 1. Split faces beyond the first 2 on any non-manifold edge.
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(faces.shape[0]):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append(fi)

    split_edge_ops = 0
    for (u, v), flist in edge_faces.items():
        if len(flist) <= 2:
            continue
        split_edge_ops += 1
        for extra_fi in flist[2:]:
            new_u = _dup_vertex(u)
            new_v = _dup_vertex(v)
            for col in range(3):
                if int(faces[extra_fi, col]) == u:
                    faces[extra_fi, col] = new_u
                elif int(faces[extra_fi, col]) == v:
                    faces[extra_fi, col] = new_v

    # 2. Split pinch vertices whose incident faces partition into >1 umbrella fan.
    num_verts = len(verts_list)
    v_faces: list[list[int]] = [[] for _ in range(num_verts)]
    edge_map2: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(faces.shape[0]):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        v_faces[a].append(fi)
        v_faces[b].append(fi)
        v_faces[c].append(fi)
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                edge_map2[(u, v) if u < v else (v, u)].append(fi)

    v_face_links: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(num_verts)]
    for (u, v), flist in edge_map2.items():
        if len(flist) == 2 and flist[0] != flist[1]:
            f0, f1 = flist[0], flist[1]
            v_face_links[u][f0].append(f1)
            v_face_links[u][f1].append(f0)
            v_face_links[v][f0].append(f1)
            v_face_links[v][f1].append(f0)

    split_vertex_ops = 0
    for vi in range(num_verts):
        incident = v_faces[vi]
        if not incident:
            continue
        links = v_face_links[vi]
        visited: set[int] = set()
        fans: list[list[int]] = []
        for start_f in incident:
            if start_f in visited:
                continue
            fan: list[int] = [start_f]
            visited.add(start_f)
            queue: deque[int] = deque([start_f])
            while queue:
                curr = queue.popleft()
                for nxt in links.get(curr, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        fan.append(nxt)
                        queue.append(nxt)
            fans.append(fan)

        if len(fans) > 1:
            split_vertex_ops += 1
            for extra_fan in fans[1:]:
                new_vi = _dup_vertex(vi)
                for fi in extra_fan:
                    for col in range(3):
                        if int(faces[fi, col]) == vi:
                            faces[fi, col] = new_vi

    if split_edge_ops == 0 and split_vertex_ops == 0:
        return mesh, RepairChangeEntry(
            operation="split_non_manifold",
            applied=False,
            summary="Mesh is already edge- and vertex-manifold.",
            details={"split_edges": 0, "split_vertices": 0},
        )

    verts64 = np.asarray(verts_list, dtype=np.float64)
    old_map_arr = np.asarray(old_map, dtype=np.int32)
    comp_verts, comp_faces, comp_map = _compact_vertices(verts64, faces, old_vertex_map=old_map_arr)
    rebuilt = _rebuild_canonical_mesh(mesh, comp_verts, comp_faces, old_vertex_map=comp_map)
    return rebuilt, RepairChangeEntry(
        operation="split_non_manifold",
        applied=True,
        summary=(
            f"Split {split_edge_ops} non-manifold edge(s) and "
            f"{split_vertex_ops} pinch vertex/vertices."
        ),
        details={"split_edges": split_edge_ops, "split_vertices": split_vertex_ops},
    )


def drop_loose_parts(
    mesh: CanonicalMesh,
    *,
    min_component_face_ratio: float = 0.05,
) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Drop small disconnected shells whose face count < ratio * largest_component."""
    adj = build_topology_adjacency(mesh.faces, int(mesh.vertices.shape[0]))
    if adj.connected_components <= 1:
        return mesh, RepairChangeEntry(
            operation="drop_loose_parts",
            applied=False,
            summary="Single connected shell; nothing dropped.",
            details={"dropped_components": 0, "dropped_faces": 0},
        )

    comp_counts = np.bincount(adj.face_components)
    max_faces = int(np.max(comp_counts))
    min_scrap_faces = 3 if max_faces >= 6 else 1
    threshold = max(min_scrap_faces, int(np.ceil(max_faces * min_component_face_ratio)))
    largest_comp = int(np.argmax(comp_counts))
    keep_comps = {
        int(cid)
        for cid, count in enumerate(comp_counts)
        if cid == largest_comp or int(count) >= threshold
    }

    keep_face_mask = np.isin(adj.face_components, list(keep_comps))
    dropped_faces = int(mesh.faces.shape[0] - int(np.sum(keep_face_mask)))
    dropped_comps = adj.connected_components - len(keep_comps)
    if dropped_faces == 0:
        return mesh, RepairChangeEntry(
            operation="drop_loose_parts",
            applied=False,
            summary="All disconnected shells meet minimum size ratio.",
            details={"dropped_components": 0, "dropped_faces": 0},
        )

    verts64 = mesh.vertices.astype(np.float64)
    kept_faces = np.ascontiguousarray(mesh.faces[keep_face_mask], dtype=np.int32)
    comp_verts, comp_faces, old_map = _compact_vertices(verts64, kept_faces)
    rebuilt = _rebuild_canonical_mesh(mesh, comp_verts, comp_faces, old_vertex_map=old_map)
    return rebuilt, RepairChangeEntry(
        operation="drop_loose_parts",
        applied=True,
        summary=(f"Removed {dropped_comps} small loose shell(s) ({dropped_faces} triangle(s))."),
        details={
            "dropped_components": dropped_comps,
            "dropped_faces": dropped_faces,
            "remaining_components": len(keep_comps),
        },
    )


def fill_small_holes(
    mesh: CanonicalMesh,
    *,
    max_hole_edges: int = 16,
) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Close closed boundary loops up to max_hole_edges with manifold-oriented caps."""
    adj = build_topology_adjacency(mesh.faces, int(mesh.vertices.shape[0]))
    if not adj.boundary_loops:
        return mesh, RepairChangeEntry(
            operation="fill_small_holes",
            applied=False,
            summary="No open boundary loops found.",
            details={"filled_loops": 0, "added_faces": 0},
        )

    # Confirm which boundary loops actually close cleanly (first vertex connects back to last).
    boundary_set = {(int(e[0]), int(e[1])) for e in adj.boundary_edges}
    verts_list: list[list[float]] = mesh.vertices.astype(np.float64).tolist()
    old_map: list[int] = list(range(len(verts_list)))
    new_faces: list[list[int]] = []
    filled_loops = 0

    def _tri_area(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
        return float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0)))

    for loop in adj.boundary_loops:
        k = len(loop)
        if not (3 <= k <= max_hole_edges):
            continue
        is_closed = all((loop[i], loop[(i + 1) % k]) in boundary_set for i in range(k))
        if not is_closed:
            continue

        if k == 3:
            p0 = np.asarray(verts_list[loop[1]], dtype=np.float64)
            p1 = np.asarray(verts_list[loop[0]], dtype=np.float64)
            p2 = np.asarray(verts_list[loop[2]], dtype=np.float64)
            if _tri_area(p0, p1, p2) <= 1e-12:
                continue
            # Traverse (v1, v0) opposite boundary (v0, v1) -> outward CCW triangle.
            new_faces.append([loop[1], loop[0], loop[2]])
        else:
            center = np.mean(np.asarray([verts_list[vi] for vi in loop], dtype=np.float64), axis=0)
            fan_valid = all(
                _tri_area(
                    center,
                    np.asarray(verts_list[loop[(i + 1) % k]], dtype=np.float64),
                    np.asarray(verts_list[loop[i]], dtype=np.float64),
                )
                > 1e-12
                for i in range(k)
            )
            if not fan_valid:
                continue
            c_idx = len(verts_list)
            verts_list.append([float(center[0]), float(center[1]), float(center[2])])
            old_map.append(-1)
            for i in range(k):
                u = loop[i]
                v = loop[(i + 1) % k]
                new_faces.append([c_idx, v, u])
        filled_loops += 1

    if not new_faces:
        return mesh, RepairChangeEntry(
            operation="fill_small_holes",
            applied=False,
            summary=f"No closed boundary loops within max_hole_edges={max_hole_edges}.",
            details={"filled_loops": 0, "added_faces": 0},
        )

    verts64 = np.asarray(verts_list, dtype=np.float64)
    all_faces = np.vstack([mesh.faces.astype(np.int32), np.asarray(new_faces, dtype=np.int32)])
    rebuilt = _rebuild_canonical_mesh(
        mesh,
        verts64,
        np.ascontiguousarray(all_faces, dtype=np.int32),
        old_vertex_map=np.asarray(old_map, dtype=np.int32),
    )
    return rebuilt, RepairChangeEntry(
        operation="fill_small_holes",
        applied=True,
        summary=f"Filled {filled_loops} small hole loop(s) (+{len(new_faces)} triangle(s)).",
        details={"filled_loops": filled_loops, "added_faces": len(new_faces)},
    )


def fix_winding(mesh: CanonicalMesh) -> tuple[CanonicalMesh, RepairChangeEntry]:
    """Propagate CCW winding per component, orient closed shells outward, refresh normals."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32).copy()
    n_faces = int(faces.shape[0])

    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]
    face_areas = 0.5 * np.linalg.norm(
        np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64),
        axis=1,
    )

    # Build undirected edge -> incident faces lookup.
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(n_faces):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                edge_faces[(u, v) if u < v else (v, u)].append(fi)

    adj = build_topology_adjacency(faces, int(verts64.shape[0]))
    flipped_faces = 0
    inverted_shells_flipped = 0

    for cid in range(adj.connected_components):
        comp_face_ids = np.flatnonzero(adj.face_components == cid)
        if comp_face_ids.size == 0:
            continue

        # Seed BFS at largest-area face in this component.
        seed = int(comp_face_ids[int(np.argmax(face_areas[comp_face_ids]))])
        visited = {seed}
        comp_flipped: set[int] = set()
        queue: deque[int] = deque([seed])

        while queue:
            curr = queue.popleft()
            ca, cb, cc = int(faces[curr, 0]), int(faces[curr, 1]), int(faces[curr, 2])
            curr_dirs = ((ca, cb), (cb, cc), (cc, ca))
            for du, dv in curr_dirs:
                if du == dv:
                    continue
                ekey = (du, dv) if du < dv else (dv, du)
                nbrs = edge_faces.get(ekey, [])
                if len(nbrs) != 2:
                    continue
                nxt = nbrs[1] if nbrs[0] == curr else nbrs[0]
                if nxt in visited:
                    continue
                na, nb, nc = int(faces[nxt, 0]), int(faces[nxt, 1]), int(faces[nxt, 2])
                nxt_dirs = ((na, nb), (nb, nc), (nc, na))
                # Consistent neighbor crosses (du, dv) in reverse (dv, du); flip if same direction.
                if (du, dv) in nxt_dirs:
                    faces[nxt] = faces[nxt, ::-1]
                    comp_flipped.add(nxt)
                visited.add(nxt)
                queue.append(nxt)

        # If this component is closed and manifold, ensure outward orientation (positive volume).
        comp_edges: dict[tuple[int, int], int] = defaultdict(int)
        for cf_idx in comp_face_ids:
            fid = int(cf_idx)
            a, b, c = int(faces[fid, 0]), int(faces[fid, 1]), int(faces[fid, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                if u != v:
                    comp_edges[(u, v) if u < v else (v, u)] += 1
        is_closed_manifold = all(cnt == 2 for cnt in comp_edges.values()) and len(comp_edges) > 0
        if is_closed_manifold:
            cf = faces[comp_face_ids]
            cv0 = verts64[cf[:, 0]]
            cv1 = verts64[cf[:, 1]]
            cv2 = verts64[cf[:, 2]]
            ccross = np.asarray(np.cross(cv1 - cv0, cv2 - cv0), dtype=np.float64)
            comp_vol = float(np.sum(np.einsum("ij,ij->i", cv0, ccross)) / 6.0)
            if comp_vol < -1e-12:
                faces[comp_face_ids] = faces[comp_face_ids, ::-1]
                comp_flipped = {int(fid) for fid in comp_face_ids if int(fid) not in comp_flipped}
                inverted_shells_flipped += 1
        elif comp_flipped:
            # Open shell safeguard: preserve majority surface orientation instead of
            # inverting the whole shell if the largest seed triangle was flipped.
            total_area = float(np.sum(face_areas[comp_face_ids]))
            flipped_area = float(np.sum(face_areas[list(comp_flipped)]))
            if flipped_area > (total_area - flipped_area) + 1e-12:
                faces[comp_face_ids] = faces[comp_face_ids, ::-1]
                comp_flipped = {int(fid) for fid in comp_face_ids if int(fid) not in comp_flipped}

        flipped_faces += len(comp_flipped)

    # Always recompute clean normals to see if normals or winding actually changed.
    rebuilt = _rebuild_canonical_mesh(
        mesh,
        verts64,
        faces,
        preserve_topology_attrs=True,
    )
    normals_updated = not np.allclose(
        rebuilt.vertex_normals, mesh.vertex_normals, atol=1e-4
    ) or not np.allclose(rebuilt.face_normals, mesh.face_normals, atol=1e-4)
    changed = flipped_faces > 0 or inverted_shells_flipped > 0 or normals_updated

    if not changed:
        return mesh, RepairChangeEntry(
            operation="fix_winding",
            applied=False,
            summary="Winding and unit normals are already consistent.",
            details={"flipped_faces": 0, "inverted_shells_flipped": 0, "normals_updated": 0},
        )

    return rebuilt, RepairChangeEntry(
        operation="fix_winding",
        applied=True,
        summary=(
            f"Normalized winding ({flipped_faces} face(s), {inverted_shells_flipped} shell(s)) "
            "and recomputed unit normals."
        ),
        details={
            "flipped_faces": flipped_faces,
            "inverted_shells_flipped": inverted_shells_flipped,
            "normals_updated": int(normals_updated),
        },
    )


def repair_mesh(
    mesh: CanonicalMesh,
    *,
    operations: list[RepairOpName] | tuple[RepairOpName, ...] | None = None,
    duplicate_tol: float = 1e-6,
    area_tol: float = 1e-12,
    max_hole_edges: int = 16,
    min_component_face_ratio: float = 0.05,
) -> RepairResult:
    """Apply selected repair operations non-destructively and return new CanonicalMesh + log."""
    selected = list(REPAIR_OPERATIONS if operations is None else operations)
    for op in selected:
        if op not in REPAIR_OPERATIONS:
            raise ValueError(f"Unsupported repair operation: {op}")

    before_sha256 = mesh.meta.sha256 or compute_canonical_hash(mesh)
    before_report = analyze_mesh(mesh)

    current = mesh
    change_log: list[RepairChangeEntry] = []

    for op in selected:
        if op == "merge_duplicates":
            current, entry = merge_duplicates(current, tol=duplicate_tol)
        elif op == "drop_degenerate":
            current, entry = drop_degenerate(current, area_tol=area_tol)
        elif op == "stitch_t_junctions":
            current, entry = stitch_t_junctions(current)
        elif op == "split_non_manifold":
            current, entry = split_non_manifold(current)
        elif op == "drop_loose_parts":
            current, entry = drop_loose_parts(
                current, min_component_face_ratio=min_component_face_ratio
            )
        elif op == "fill_small_holes":
            current, entry = fill_small_holes(current, max_hole_edges=max_hole_edges)
        elif op == "fix_winding":
            current, entry = fix_winding(current)
        else:
            raise ValueError(f"Unsupported repair operation: {op}")
        change_log.append(entry)

    after_sha256 = current.meta.sha256 or compute_canonical_hash(current)
    after_report = analyze_mesh(current)

    return RepairResult(
        mesh=current,
        operations_requested=[str(op) for op in selected],
        change_log=change_log,
        before_sha256=before_sha256,
        after_sha256=after_sha256,
        before_report=before_report,
        after_report=after_report,
    )

"""Topology adjacency and manifold/winding/Euler checks (P2-01, P2-02)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh


@dataclass(frozen=True)
class TopologyAdjacency:
    """Extracted vertex/edge/face adjacency, components, and boundary loops."""

    unique_edges: NDArray[np.int32]
    edge_face_counts: NDArray[np.int32]
    vertex_neighbors: list[list[int]]
    face_neighbors: list[list[int]]
    face_components: NDArray[np.int32]
    vertex_components: NDArray[np.int32]
    connected_components: int
    boundary_edges: NDArray[np.int32]
    boundary_loops: list[list[int]]
    boundary_vertices: frozenset[int]


@dataclass(frozen=True)
class TopologyMetrics:
    """Topological validity and defect counts for a CanonicalMesh."""

    vertex_count: int
    referenced_vertex_count: int
    unreferenced_vertex_count: int
    face_count: int
    edge_count: int
    connected_components: int
    boundary_edge_count: int
    boundary_loop_count: int
    non_manifold_edge_count: int
    non_manifold_vertex_count: int
    is_edge_manifold: bool
    is_vertex_manifold: bool
    is_manifold: bool
    is_watertight: bool
    euler_characteristic: int
    genus: int | None
    degenerate_face_count: int
    duplicate_vertex_count: int
    inconsistent_winding_edge_count: int
    is_winding_consistent: bool
    has_inverted_winding: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize topology metrics to a JSON-compatible dict."""
        return {
            "vertex_count": self.vertex_count,
            "referenced_vertex_count": self.referenced_vertex_count,
            "unreferenced_vertex_count": self.unreferenced_vertex_count,
            "face_count": self.face_count,
            "edge_count": self.edge_count,
            "connected_components": self.connected_components,
            "boundary_edge_count": self.boundary_edge_count,
            "boundary_loop_count": self.boundary_loop_count,
            "non_manifold_edge_count": self.non_manifold_edge_count,
            "non_manifold_vertex_count": self.non_manifold_vertex_count,
            "is_edge_manifold": self.is_edge_manifold,
            "is_vertex_manifold": self.is_vertex_manifold,
            "is_manifold": self.is_manifold,
            "is_watertight": self.is_watertight,
            "euler_characteristic": self.euler_characteristic,
            "genus": self.genus,
            "degenerate_face_count": self.degenerate_face_count,
            "duplicate_vertex_count": self.duplicate_vertex_count,
            "inconsistent_winding_edge_count": self.inconsistent_winding_edge_count,
            "is_winding_consistent": self.is_winding_consistent,
            "has_inverted_winding": self.has_inverted_winding,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TopologyMetrics:
        """Reconstruct TopologyMetrics from a JSON dict."""
        genus_raw = data.get("genus")
        return cls(
            vertex_count=int(data["vertex_count"]),
            referenced_vertex_count=int(data["referenced_vertex_count"]),
            unreferenced_vertex_count=int(data["unreferenced_vertex_count"]),
            face_count=int(data["face_count"]),
            edge_count=int(data["edge_count"]),
            connected_components=int(data["connected_components"]),
            boundary_edge_count=int(data["boundary_edge_count"]),
            boundary_loop_count=int(data["boundary_loop_count"]),
            non_manifold_edge_count=int(data["non_manifold_edge_count"]),
            non_manifold_vertex_count=int(data["non_manifold_vertex_count"]),
            is_edge_manifold=bool(data["is_edge_manifold"]),
            is_vertex_manifold=bool(data["is_vertex_manifold"]),
            is_manifold=bool(data["is_manifold"]),
            is_watertight=bool(data["is_watertight"]),
            euler_characteristic=int(data["euler_characteristic"]),
            genus=int(genus_raw) if genus_raw is not None else None,
            degenerate_face_count=int(data["degenerate_face_count"]),
            duplicate_vertex_count=int(data["duplicate_vertex_count"]),
            inconsistent_winding_edge_count=int(data["inconsistent_winding_edge_count"]),
            is_winding_consistent=bool(data["is_winding_consistent"]),
            has_inverted_winding=bool(data["has_inverted_winding"]),
        )


def _trace_boundary_loops(boundary_edges: NDArray[np.int32]) -> list[list[int]]:
    """Trace directed boundary edges into ordered vertex loops/chains."""
    if boundary_edges.shape[0] == 0:
        return []

    outgoing: dict[int, list[int]] = defaultdict(list)
    edges: list[tuple[int, int]] = []
    for edge_row in boundary_edges:
        u = int(edge_row[0])
        v = int(edge_row[1])
        idx = len(edges)
        edges.append((u, v))
        outgoing[u].append(idx)

    for u in outgoing:
        outgoing[u].sort(key=lambda i: edges[i][1])

    used = [False] * len(edges)
    loops: list[list[int]] = []

    for start_idx in range(len(edges)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        start_u, curr_v = edges[start_idx]
        chain: list[int] = [start_u]

        while curr_v != start_u:
            chain.append(curr_v)
            next_edge_idx = -1
            for candidate in outgoing.get(curr_v, []):
                if not used[candidate]:
                    next_edge_idx = candidate
                    break
            if next_edge_idx < 0:
                break
            used[next_edge_idx] = True
            _, curr_v = edges[next_edge_idx]

        loops.append(chain)

    return loops


def _build_edge_records(
    faces: NDArray[np.int32],
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    dict[tuple[int, int], list[tuple[int, int, int]]],
]:
    """Extract canonical undirected edges, incidence counts, and directed half-edge records."""
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    n_faces = faces.shape[0]
    for fi in range(n_faces):
        a = int(faces[fi, 0])
        b = int(faces[fi, 1])
        c = int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_map[key].append((fi, u, v))

    if not edge_map:
        return (
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            edge_map,
        )

    sorted_keys = sorted(edge_map.keys())
    unique_edges = np.asarray(sorted_keys, dtype=np.int32)
    edge_face_counts = np.asarray([len(edge_map[k]) for k in sorted_keys], dtype=np.int32)
    return unique_edges, edge_face_counts, edge_map


def build_topology_adjacency(
    faces: NDArray[np.int32],
    num_vertices: int,
) -> TopologyAdjacency:
    """Build vertex/face adjacency, connected components, and boundary loops (P2-01)."""
    unique_edges, _, edge_map = _build_edge_records(faces)

    v_neighbors_sets: list[set[int]] = [set() for _ in range(num_vertices)]
    f_neighbors_sets: list[set[int]] = [set() for _ in range(faces.shape[0])]
    vertex_incident_faces: list[list[int]] = [[] for _ in range(num_vertices)]

    for fi in range(faces.shape[0]):
        for vi in (int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])):
            vertex_incident_faces[vi].append(fi)

    boundary_list: list[tuple[int, int]] = []
    for (u, v), entries in edge_map.items():
        v_neighbors_sets[u].add(v)
        v_neighbors_sets[v].add(u)
        if len(entries) == 1:
            _, du, dv = entries[0]
            boundary_list.append((du, dv))
        else:
            f_ids = [entry[0] for entry in entries]
            for i in range(len(f_ids)):
                for j in range(i + 1, len(f_ids)):
                    fi = f_ids[i]
                    fj = f_ids[j]
                    if fi != fj:
                        f_neighbors_sets[fi].add(fj)
                        f_neighbors_sets[fj].add(fi)

    vertex_neighbors = [sorted(s) for s in v_neighbors_sets]
    face_neighbors = [sorted(s) for s in f_neighbors_sets]

    # Connected components across faces linked by shared vertices (catches pinch joins cleanly).
    face_components = np.full((faces.shape[0],), -1, dtype=np.int32)
    comp_id = 0
    for start_f in range(faces.shape[0]):
        if face_components[start_f] != -1:
            continue
        face_components[start_f] = comp_id
        queue: deque[int] = deque([start_f])
        while queue:
            curr_f = queue.popleft()
            for vi in (int(faces[curr_f, 0]), int(faces[curr_f, 1]), int(faces[curr_f, 2])):
                for nbr_f in vertex_incident_faces[vi]:
                    if face_components[nbr_f] == -1:
                        face_components[nbr_f] = comp_id
                        queue.append(nbr_f)
        comp_id += 1

    vertex_components = np.full((num_vertices,), -1, dtype=np.int32)
    for vi in range(num_vertices):
        if vertex_incident_faces[vi]:
            vertex_components[vi] = face_components[vertex_incident_faces[vi][0]]

    boundary_list.sort()
    boundary_edges = (
        np.asarray(boundary_list, dtype=np.int32)
        if boundary_list
        else np.zeros((0, 2), dtype=np.int32)
    )
    boundary_loops = _trace_boundary_loops(boundary_edges)
    boundary_vertices = frozenset(int(v) for edge in boundary_list for v in edge)

    edge_counts = np.asarray(
        [len(edge_map[(int(e[0]), int(e[1]))]) for e in unique_edges],
        dtype=np.int32,
    )

    return TopologyAdjacency(
        unique_edges=unique_edges,
        edge_face_counts=edge_counts,
        vertex_neighbors=vertex_neighbors,
        face_neighbors=face_neighbors,
        face_components=face_components,
        vertex_components=vertex_components,
        connected_components=comp_id,
        boundary_edges=boundary_edges,
        boundary_loops=boundary_loops,
        boundary_vertices=boundary_vertices,
    )


def _count_duplicate_vertices(verts64: NDArray[np.float64], tol: float) -> int:
    """Count excess vertices within Euclidean distance <= tol using spatial grid hashing."""
    n = int(verts64.shape[0])
    if n <= 1:
        return 0
    inv_tol = 1.0 / max(tol, 1e-12)
    tol_sq = tol * tol
    cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    quantized = np.floor(verts64 * inv_tol).astype(np.int64)
    for i in range(n):
        key = (int(quantized[i, 0]), int(quantized[i, 1]), int(quantized[i, 2]))
        cells[key].append(i)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    offsets = (
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) >= (0, 0, 0)
    )
    offset_list = list(offsets)

    for (cx, cy, cz), indices in cells.items():
        # Same-cell pairs
        m = len(indices)
        for idx_a in range(m):
            i = indices[idx_a]
            pi = verts64[i]
            for idx_b in range(idx_a + 1, m):
                j = indices[idx_b]
                diff = pi - verts64[j]
                if float(np.dot(diff, diff)) <= tol_sq:
                    union(i, j)

        # Forward neighbor cells
        for dx, dy, dz in offset_list:
            if dx == 0 and dy == 0 and dz == 0:
                continue
            nbr_indices = cells.get((cx + dx, cy + dy, cz + dz))
            if not nbr_indices:
                continue
            for i in indices:
                pi = verts64[i]
                for j in nbr_indices:
                    diff = pi - verts64[j]
                    if float(np.dot(diff, diff)) <= tol_sq:
                        union(i, j)

    roots = {find(i) for i in range(n)}
    return n - len(roots)


def _count_non_manifold_vertices(
    faces: NDArray[np.int32],
    num_vertices: int,
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]],
) -> int:
    """Detect vertices touching non-manifold edges or >1 umbrella fan component."""
    vertex_incident_faces: list[list[int]] = [[] for _ in range(num_vertices)]
    for fi in range(faces.shape[0]):
        for vi in (int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])):
            vertex_incident_faces[vi].append(fi)

    # Link incident faces around vertex v via shared manifold (<= 2 face) edges incident to v.
    vertex_face_links: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(num_vertices)]
    flagged_non_manifold = [False] * num_vertices

    for (u, v), entries in edge_map.items():
        if len(entries) > 2:
            flagged_non_manifold[u] = True
            flagged_non_manifold[v] = True
        elif len(entries) == 2:
            f0 = entries[0][0]
            f1 = entries[1][0]
            if f0 != f1:
                for vi in (u, v):
                    vertex_face_links[vi][f0].append(f1)
                    vertex_face_links[vi][f1].append(f0)

    count = 0
    for vi in range(num_vertices):
        incident = vertex_incident_faces[vi]
        if not incident:
            continue
        if flagged_non_manifold[vi]:
            count += 1
            continue

        links = vertex_face_links[vi]
        visited: set[int] = set()
        umbrella_fans = 0
        for start_f in incident:
            if start_f in visited:
                continue
            umbrella_fans += 1
            if umbrella_fans > 1:
                break
            queue: deque[int] = deque([start_f])
            visited.add(start_f)
            while queue:
                curr = queue.popleft()
                for nxt in links.get(curr, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
        if umbrella_fans > 1:
            count += 1

    return count


def analyze_topology(
    mesh: CanonicalMesh,
    *,
    duplicate_tol: float = 1e-6,
    area_tol: float = 1e-12,
) -> tuple[TopologyMetrics, TopologyAdjacency]:
    """Compute full topology metrics and adjacency for a CanonicalMesh (P2-01, P2-02)."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces
    n_verts = int(verts64.shape[0])
    n_faces = int(faces.shape[0])

    unique_edges, edge_counts, edge_map = _build_edge_records(faces)
    adjacency = build_topology_adjacency(faces, n_verts)

    referenced_mask = np.zeros((n_verts,), dtype=bool)
    referenced_mask[faces.reshape(-1)] = True
    referenced_count = int(np.sum(referenced_mask))
    unreferenced_count = n_verts - referenced_count

    edge_count = int(unique_edges.shape[0])
    boundary_edge_count = int(adjacency.boundary_edges.shape[0])
    boundary_loop_count = len(adjacency.boundary_loops)
    non_manifold_edge_count = int(np.sum(edge_counts > 2)) if edge_count > 0 else 0
    non_manifold_vertex_count = _count_non_manifold_vertices(faces, n_verts, edge_map)

    is_edge_manifold = non_manifold_edge_count == 0
    is_vertex_manifold = non_manifold_vertex_count == 0
    is_manifold = is_edge_manifold and is_vertex_manifold
    is_watertight = boundary_edge_count == 0 and is_edge_manifold and edge_count > 0

    inconsistent_winding_edges = 0
    for entries in edge_map.values():
        if len(entries) == 2:
            _, u0, v0 = entries[0]
            _, u1, v1 = entries[1]
            # Consistent CCW orientation crosses shared edge in opposite directions.
            if u0 == u1 and v0 == v1:
                inconsistent_winding_edges += 1

    is_winding_consistent = is_edge_manifold and inconsistent_winding_edges == 0

    # Degenerate faces: repeated vertex indices OR near-zero triangle area.
    p0 = verts64[faces[:, 0]]
    p1 = verts64[faces[:, 1]]
    p2 = verts64[faces[:, 2]]
    cross = np.asarray(np.cross(p1 - p0, p2 - p0), dtype=np.float64)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    repeated_idx = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    )
    degenerate_face_count = int(np.sum(repeated_idx | (areas <= area_tol)))

    duplicate_vertex_count = _count_duplicate_vertices(verts64, duplicate_tol)

    euler_characteristic = referenced_count - edge_count + n_faces
    genus: int | None = None
    if is_watertight and is_manifold and is_winding_consistent and euler_characteristic % 2 == 0:
        genus = adjacency.connected_components - (euler_characteristic // 2)

    has_inverted_winding = False
    if is_watertight and is_manifold and is_winding_consistent:
        signed_vol = float(np.sum(np.einsum("ij,ij->i", p0, cross)) / 6.0)
        has_inverted_winding = signed_vol < -1e-12

    metrics = TopologyMetrics(
        vertex_count=n_verts,
        referenced_vertex_count=referenced_count,
        unreferenced_vertex_count=unreferenced_count,
        face_count=n_faces,
        edge_count=edge_count,
        connected_components=adjacency.connected_components,
        boundary_edge_count=boundary_edge_count,
        boundary_loop_count=boundary_loop_count,
        non_manifold_edge_count=non_manifold_edge_count,
        non_manifold_vertex_count=non_manifold_vertex_count,
        is_edge_manifold=is_edge_manifold,
        is_vertex_manifold=is_vertex_manifold,
        is_manifold=is_manifold,
        is_watertight=is_watertight,
        euler_characteristic=euler_characteristic,
        genus=genus,
        degenerate_face_count=degenerate_face_count,
        duplicate_vertex_count=duplicate_vertex_count,
        inconsistent_winding_edge_count=inconsistent_winding_edges,
        is_winding_consistent=is_winding_consistent,
        has_inverted_winding=has_inverted_winding,
    )
    return metrics, adjacency

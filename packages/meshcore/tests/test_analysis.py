"""Unit & analytical tests for meshcore analysis engine (P2-01 to P2-05)."""

from __future__ import annotations

import math

import numpy as np
import trimesh

from meshcore.analysis import (
    ANALYSIS_PIPELINE_VERSION,
    ANALYSIS_SCHEMA_VERSION,
    AnalysisReport,
    analyze_curvature,
    analyze_geometry,
    analyze_mesh,
    analyze_topology,
    build_topology_adjacency,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash


def _canonical_from_arrays(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    source_format: str = "glb",
) -> CanonicalMesh:
    verts32 = np.ascontiguousarray(vertices, dtype=np.float32)
    faces32 = np.ascontiguousarray(faces, dtype=np.int32)
    tri_mesh = trimesh.Trimesh(vertices=verts32, faces=faces32, process=False)
    vnorm = np.ascontiguousarray(tri_mesh.vertex_normals, dtype=np.float32)
    fnorm = np.ascontiguousarray(tri_mesh.face_normals, dtype=np.float32)
    fpoly = np.arange(faces32.shape[0], dtype=np.int32)
    meta = CanonicalMeta(source_format=source_format)
    mesh = CanonicalMesh(
        vertices=verts32,
        faces=faces32,
        face_to_polygon=fpoly,
        vertex_normals=vnorm,
        face_normals=fnorm,
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=meta,
    )
    meta.sha256 = compute_canonical_hash(mesh)
    return mesh


def _build_open_cylinder(
    *,
    radius: float,
    height: float,
    radial_segments: int = 48,
    height_segments: int = 24,
) -> CanonicalMesh:
    """Build an open (+Y up) triangulated cylinder with outward CCW winding."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    ys = np.linspace(-0.5 * height, 0.5 * height, height_segments + 1)
    thetas = np.linspace(0.0, 2.0 * np.pi, radial_segments, endpoint=False)
    for y in ys:
        for theta in thetas:
            t = float(theta)
            verts.append([radius * math.cos(t), float(y), radius * math.sin(t)])

    for j in range(height_segments):
        row0 = j * radial_segments
        row1 = (j + 1) * radial_segments
        for i in range(radial_segments):
            inext = (i + 1) % radial_segments
            a = row0 + i
            b = row0 + inext
            c = row1 + i
            d = row1 + inext
            # Outward normals: (a, c, b) and (b, c, d) in (+Y up right-handed coords).
            faces.append([a, c, b])
            faces.append([b, c, d])

    return _canonical_from_arrays(np.asarray(verts), np.asarray(faces))


def _build_torus(
    *,
    major_radius: float = 2.0,
    minor_radius: float = 0.6,
    major_segments: int = 48,
    minor_segments: int = 24,
) -> CanonicalMesh:
    """Build a closed (+Y up) triangulated torus with outward CCW winding."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for i in range(major_segments):
        theta = 2.0 * math.pi * i / major_segments
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(minor_segments):
            phi = 2.0 * math.pi * j / minor_segments
            cp, sp = math.cos(phi), math.sin(phi)
            ring = major_radius + minor_radius * cp
            verts.append([ring * ct, minor_radius * sp, ring * st])

    for i in range(major_segments):
        inext = (i + 1) % major_segments
        for j in range(minor_segments):
            jnext = (j + 1) % minor_segments
            a = i * minor_segments + j
            b = inext * minor_segments + j
            c = i * minor_segments + jnext
            d = inext * minor_segments + jnext
            faces.append([a, c, b])
            faces.append([b, c, d])

    return _canonical_from_arrays(np.asarray(verts), np.asarray(faces))


def test_topology_golden_shapes_and_defects() -> None:
    # 1. Closed box: V=8, E=18 (12 box edges + 6 quad diagonals), F=12, chi=2, genus=0
    box = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    box_mesh = _canonical_from_arrays(box.vertices, box.faces)
    topo, adj = analyze_topology(box_mesh)
    assert topo.vertex_count == 8
    assert topo.edge_count == 18
    assert topo.face_count == 12
    assert topo.connected_components == 1
    assert topo.boundary_edge_count == 0
    assert topo.boundary_loop_count == 0
    assert topo.is_manifold is True
    assert topo.is_watertight is True
    assert topo.is_winding_consistent is True
    assert topo.has_inverted_winding is False
    assert topo.euler_characteristic == 2
    assert topo.genus == 0
    assert topo.degenerate_face_count == 0
    assert topo.duplicate_vertex_count == 0
    assert len(adj.vertex_neighbors[0]) >= 3
    assert len(adj.face_neighbors[0]) == 3

    # 2. Open cylinder: 2 boundary loops, not watertight, genus=None
    cyl_mesh = _build_open_cylinder(radius=1.5, height=3.0, radial_segments=24, height_segments=4)
    cyl_topo, cyl_adj = analyze_topology(cyl_mesh)
    assert cyl_topo.connected_components == 1
    assert cyl_topo.is_manifold is True
    assert cyl_topo.is_watertight is False
    assert cyl_topo.boundary_loop_count == 2
    assert cyl_topo.genus is None
    assert len(cyl_adj.boundary_loops) == 2

    # 3. Torus: genus=1, chi=0
    torus_mesh = _build_torus(major_segments=24, minor_segments=12)
    torus_topo, _ = analyze_topology(torus_mesh)
    assert torus_topo.is_watertight is True
    assert torus_topo.is_manifold is True
    assert torus_topo.euler_characteristic == 0
    assert torus_topo.genus == 1

    # 4. Disjoint two-component mesh: 2 spheres -> C=2, chi=4, genus=0
    s1 = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
    s2 = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
    s2.vertices += np.array([3.0, 0.0, 0.0])
    v_two = np.vstack([s1.vertices, s2.vertices])
    f_two = np.vstack([s1.faces, s2.faces + len(s1.vertices)])
    two_topo, _ = analyze_topology(_canonical_from_arrays(v_two, f_two))
    assert two_topo.connected_components == 2
    assert two_topo.is_watertight is True
    assert two_topo.euler_characteristic == 4
    assert two_topo.genus == 0

    # 5. Non-manifold edge: 3 triangles sharing edge (0, 1)
    nm_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ]
    )
    nm_faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    nm_topo, _ = analyze_topology(_canonical_from_arrays(nm_verts, nm_faces))
    assert nm_topo.non_manifold_edge_count == 1
    assert nm_topo.is_edge_manifold is False
    assert nm_topo.is_manifold is False

    # 6. Non-manifold pinch vertex: two tetrahedra sharing only vertex 0
    t1 = trimesh.creation.icosphere(subdivisions=0, radius=0.5)
    t1_verts = np.array(t1.vertices - t1.vertices[0])
    t2_verts = -t1_verts[1:]  # mirror away from shared vertex 0
    pinch_verts = np.vstack([t1_verts, t2_verts])
    n_t1 = len(t1_verts)
    remap = {0: 0}
    for k in range(1, n_t1):
        remap[k] = n_t1 + k - 1
    f2 = np.vectorize(lambda idx: remap[int(idx)])(t1.faces[:, ::-1])
    pinch_faces = np.vstack([t1.faces, f2])
    pinch_topo, _ = analyze_topology(_canonical_from_arrays(pinch_verts, pinch_faces))
    assert pinch_topo.is_edge_manifold is True
    assert pinch_topo.non_manifold_vertex_count == 1
    assert pinch_topo.is_vertex_manifold is False
    assert pinch_topo.is_manifold is False

    # 7. Degenerate triangle + duplicate vertex
    dup_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.0],  # collinear on edge (0, 1) -> zero-area triangle
            [0.0, 0.0, 0.0],  # exact duplicate of vertex 0
        ]
    )
    dup_faces = np.array([[0, 1, 2], [0, 1, 3], [4, 2, 1]])
    dup_topo, _ = analyze_topology(_canonical_from_arrays(dup_verts, dup_faces))
    assert dup_topo.degenerate_face_count == 1
    assert dup_topo.duplicate_vertex_count >= 1
    assert dup_topo.unreferenced_vertex_count == 0

    # 8. Inconsistent winding (one flipped face on box) & fully inverted watertight box
    inconsistent_faces = box.faces.copy()
    inconsistent_faces[0] = inconsistent_faces[0, ::-1]
    inc_topo, _ = analyze_topology(_canonical_from_arrays(box.vertices, inconsistent_faces))
    assert inc_topo.inconsistent_winding_edge_count == 3
    assert inc_topo.is_winding_consistent is False

    inv_topo, _ = analyze_topology(_canonical_from_arrays(box.vertices, box.faces[:, ::-1]))
    assert inv_topo.is_watertight is True
    assert inv_topo.is_winding_consistent is True
    assert inv_topo.has_inverted_winding is True

    # Direct build_topology_adjacency check on open triangle
    single_adj = build_topology_adjacency(np.array([[0, 1, 2]], dtype=np.int32), 3)
    assert single_adj.connected_components == 1
    assert len(single_adj.boundary_loops) == 1
    assert single_adj.boundary_loops[0] == [0, 1, 2]


def test_geometry_bbox_area_volume_pca_and_symmetry() -> None:
    # 1. Unit-centered 2x2x2 cube
    box = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    mesh = _canonical_from_arrays(box.vertices, box.faces)
    geom = analyze_geometry(mesh, is_watertight=True)
    assert np.allclose(geom.bbox_min, [-1.0, -1.0, -1.0], atol=1e-5)
    assert np.allclose(geom.bbox_max, [1.0, 1.0, 1.0], atol=1e-5)
    assert np.isclose(geom.surface_area, 24.0, rtol=1e-5)
    assert geom.volume is not None and np.isclose(geom.volume, 8.0, rtol=1e-5)
    assert np.allclose(geom.centroid, [0.0, 0.0, 0.0], atol=1e-5)
    assert geom.symmetry_score >= 0.99

    # 2. Rotated + translated 4x2x1 box: PCA axes orthonormal & right-handed, symmetry still high
    rect = trimesh.creation.box(extents=[4.0, 2.0, 1.0])
    rot = trimesh.transformations.rotation_matrix(0.55, [0.0, 1.0, 0.0])[:3, :3]
    shifted_verts = (rect.vertices @ rot.T) + np.array([5.0, -2.0, 1.5])
    rot_mesh = _canonical_from_arrays(shifted_verts, rect.faces)
    rot_geom = analyze_geometry(rot_mesh, is_watertight=True)
    axes = np.asarray(rot_geom.pca_axes, dtype=np.float64)
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(axes), 1.0, atol=1e-6)
    assert rot_geom.pca_eigenvalues[0] >= rot_geom.pca_eigenvalues[1] >= rot_geom.pca_eigenvalues[2]
    assert rot_geom.symmetry_score >= 0.99

    # 3. Deliberately asymmetric mesh has visibly lower symmetry score
    asym_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.1, 0.0],
            [0.4, 1.7, 0.0],
            [0.2, 0.3, 0.9],
            [1.6, 0.9, -0.4],
        ]
    )
    asym_faces = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [0, 2, 4]])
    asym_mesh = _canonical_from_arrays(asym_verts, asym_faces)
    asym_geom = analyze_geometry(asym_mesh, is_watertight=False)
    assert asym_geom.volume is None
    assert asym_geom.symmetry_score < 0.85


def test_curvature_analytical_sphere_cylinder_and_torus() -> None:
    # 1. Sphere of radius R=2.0 -> H = 1/R = 0.5, K_G = 1/R^2 = 0.25, Gauss-Bonnet = 4*pi
    radius_s = 2.0
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=radius_s)
    sphere_mesh = _canonical_from_arrays(sphere.vertices, sphere.faces)
    curv_s = analyze_curvature(sphere_mesh, boundary_vertices=frozenset())
    assert curv_s.non_unit_vertex_normals == 0
    assert curv_s.non_unit_face_normals == 0
    assert math.isclose(curv_s.mean_curvature.p50, 1.0 / radius_s, rel_tol=0.03)
    assert math.isclose(curv_s.gaussian_curvature.p50, 1.0 / (radius_s * radius_s), rel_tol=0.05)
    assert math.isclose(curv_s.gauss_bonnet_integral, 4.0 * math.pi, abs_tol=1e-6)
    assert len(curv_s.mean_curvature.histogram.counts) == 16

    # 2. Open cylinder of radius R=1.5 -> H = 1/(2R) = 1/3, K_G = 0
    radius_c = 1.5
    cyl_mesh = _build_open_cylinder(
        radius=radius_c,
        height=4.0,
        radial_segments=48,
        height_segments=24,
    )
    _, cyl_adj = analyze_topology(cyl_mesh)
    curv_c = analyze_curvature(cyl_mesh, boundary_vertices=cyl_adj.boundary_vertices)
    assert curv_c.boundary_vertex_count == 2 * 48
    assert curv_c.interior_vertex_count == (24 - 1) * 48
    assert math.isclose(curv_c.mean_curvature.p50, 1.0 / (2.0 * radius_c), rel_tol=0.05)
    assert abs(curv_c.gaussian_curvature.p50) < 1e-3

    # 3. Torus (R=2.0, r=0.6) -> Gauss-Bonnet = 0; positive outer K_G, negative inner K_G
    torus_mesh = _build_torus(
        major_radius=2.0,
        minor_radius=0.6,
        major_segments=48,
        minor_segments=24,
    )
    curv_t = analyze_curvature(torus_mesh, boundary_vertices=frozenset())
    assert math.isclose(curv_t.gauss_bonnet_integral, 0.0, abs_tol=1e-6)
    assert curv_t.gaussian_curvature.p95 > 0.25
    assert curv_t.gaussian_curvature.p05 < -0.5


def test_analysis_report_roundtrip_and_determinism() -> None:
    box = trimesh.creation.box(extents=[1.0, 2.0, 3.0])
    mesh = _canonical_from_arrays(box.vertices, box.faces)
    report1 = analyze_mesh(mesh)
    assert report1.schema_version == ANALYSIS_SCHEMA_VERSION
    assert report1.pipeline_version == ANALYSIS_PIPELINE_VERSION
    assert report1.input_sha256 == mesh.meta.sha256

    serialized = report1.to_json()
    report2 = AnalysisReport.from_json(serialized)
    assert report2.to_dict() == report1.to_dict()

    report_again = analyze_mesh(mesh)
    assert report_again.topology == report1.topology
    assert report_again.geometry == report1.geometry
    assert report_again.curvature == report1.curvature

"""Tests for validation rubric, reversible mesh repair ops, and decimation (P2-06, P2-07, P2-09)."""

from __future__ import annotations

import numpy as np
import trimesh

from meshcore.analysis import (
    ANALYSIS_PIPELINE_VERSION,
    ANALYSIS_SCHEMA_VERSION,
    AnalysisReport,
    analyze_mesh,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.repair import (
    decimate_to_budget,
    drop_degenerate,
    drop_loose_parts,
    fill_small_holes,
    fix_winding,
    merge_duplicates,
    repair_mesh,
    split_non_manifold,
    stitch_t_junctions,
)


def _canonical_from_arrays(vertices: np.ndarray, faces: np.ndarray) -> CanonicalMesh:
    verts32 = np.ascontiguousarray(vertices, dtype=np.float32)
    faces32 = np.ascontiguousarray(faces, dtype=np.int32)
    tmesh = trimesh.Trimesh(vertices=verts32, faces=faces32, process=False)
    meta = CanonicalMeta(source_format="glb")
    mesh = CanonicalMesh(
        vertices=verts32,
        faces=faces32,
        face_to_polygon=np.arange(faces32.shape[0], dtype=np.int32),
        vertex_normals=np.ascontiguousarray(tmesh.vertex_normals, dtype=np.float32),
        face_normals=np.ascontiguousarray(tmesh.face_normals, dtype=np.float32),
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=meta,
    )
    meta.sha256 = compute_canonical_hash(mesh)
    return mesh


def test_validation_rubric_clean_vs_defective_and_report_roundtrip() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    clean_mesh = _canonical_from_arrays(sphere.vertices, sphere.faces)
    clean_report = analyze_mesh(clean_mesh)

    assert clean_report.schema_version == ANALYSIS_SCHEMA_VERSION
    assert clean_report.pipeline_version == ANALYSIS_PIPELINE_VERSION
    assert clean_report.issues == []
    assert clean_report.rig_readiness.score == 100
    assert clean_report.rig_readiness.grade == "ready"
    assert clean_report.rig_readiness.deductions == []

    # Defective mesh: flipped manifold face + collinear degenerate face + non-manifold edge
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    midpoint = 0.5 * (box.vertices[0] + box.vertices[1])
    bad_verts = np.vstack([box.vertices, np.array([midpoint, [0.0, 0.0, 1.5]])])
    flipped_box = box.faces.copy()
    flipped_box[5] = flipped_box[5, ::-1]
    bad_faces = np.vstack(
        [
            flipped_box,
            np.array([[0, 1, 8], [2, 3, 9]]),  # zero-area collinear face + extra non-manifold face
        ]
    )
    bad_mesh = _canonical_from_arrays(bad_verts, bad_faces)
    bad_report = analyze_mesh(bad_mesh)
    codes = {issue.code for issue in bad_report.issues}
    assert "NON_MANIFOLD_EDGES" in codes
    assert "DEGENERATE_FACES" in codes
    assert "INCONSISTENT_WINDING" in codes
    assert bad_report.rig_readiness.score < 60
    assert bad_report.rig_readiness.grade == "blocked"

    restored = AnalysisReport.from_json(bad_report.to_json())
    assert restored.to_dict() == bad_report.to_dict()


def test_individual_repair_ops_and_immutability() -> None:
    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])

    # 1. merge_duplicates
    dup_verts = np.vstack([box.vertices, box.vertices[0:1], np.array([[9.0, 9.0, 9.0]])])
    dup_faces = box.faces.copy()
    dup_faces[0, 0] = 8  # reference duplicate copy
    mesh_dup = _canonical_from_arrays(dup_verts, dup_faces)
    orig_hash = compute_canonical_hash(mesh_dup)
    welded, entry_dup = merge_duplicates(mesh_dup)
    assert entry_dup.applied is True
    assert welded.vertices.shape[0] == 8
    assert analyze_mesh(welded).topology.duplicate_vertex_count == 0
    assert compute_canonical_hash(mesh_dup) == orig_hash

    # 2. drop_degenerate (collinear midpoint on edge 0-1 -> zero-area triangle)
    deg_verts = np.vstack([box.vertices, np.array([0.5 * (box.vertices[0] + box.vertices[1])])])
    deg_faces = np.vstack([box.faces, np.array([[0, 1, 8]])])
    mesh_deg = _canonical_from_arrays(deg_verts, deg_faces)
    cleaned_deg, entry_deg = drop_degenerate(mesh_deg)
    assert entry_deg.applied is True
    assert cleaned_deg.faces.shape[0] == 12
    assert analyze_mesh(cleaned_deg).topology.degenerate_face_count == 0

    # 3. split_non_manifold (non-manifold edge + pinch vertex)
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
    cleaned_nm, entry_nm = split_non_manifold(_canonical_from_arrays(nm_verts, nm_faces))
    assert entry_nm.applied is True
    assert analyze_mesh(cleaned_nm).topology.is_manifold is True

    t1 = trimesh.creation.icosphere(subdivisions=0, radius=0.5)
    t1_verts = np.array(t1.vertices - t1.vertices[0])
    t2_verts = -t1_verts[1:]
    pinch_verts = np.vstack([t1_verts, t2_verts])
    remap = {0: 0, **{k: len(t1_verts) + k - 1 for k in range(1, len(t1_verts))}}
    f2 = np.vectorize(lambda idx: remap[int(idx)])(t1.faces[:, ::-1])
    pinch_mesh = _canonical_from_arrays(pinch_verts, np.vstack([t1.faces, f2]))
    assert analyze_mesh(pinch_mesh).topology.non_manifold_vertex_count == 1
    cleaned_pinch, entry_pinch = split_non_manifold(pinch_mesh)
    assert entry_pinch.applied is True
    assert analyze_mesh(cleaned_pinch).topology.is_manifold is True

    # 4. drop_loose_parts
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
    shard_verts = np.array([[3.0, 0.0, 0.0], [3.1, 0.0, 0.0], [3.0, 0.1, 0.0]])
    loose_mesh = _canonical_from_arrays(
        np.vstack([sphere.vertices, shard_verts]),
        np.vstack([sphere.faces, np.array([[0, 1, 2]]) + len(sphere.vertices)]),
    )
    cleaned_loose, entry_loose = drop_loose_parts(loose_mesh)
    assert entry_loose.applied is True
    assert analyze_mesh(cleaned_loose).topology.connected_components == 1

    # 5. fill_small_holes (open cube missing 2 top triangles -> 4-edge loop)
    open_faces = box.faces[:-2]
    open_box = _canonical_from_arrays(box.vertices, open_faces)
    assert analyze_mesh(open_box).topology.is_watertight is False
    filled_box, entry_hole = fill_small_holes(open_box, max_hole_edges=8)
    assert entry_hole.applied is True
    filled_report = analyze_mesh(filled_box)
    assert filled_report.topology.is_watertight is True
    assert filled_report.topology.is_winding_consistent is True
    assert filled_report.topology.genus == 0

    # 6. fix_winding (flipped face + inverted shell)
    bad_wind_faces = box.faces.copy()
    bad_wind_faces[0] = bad_wind_faces[0, ::-1]
    bad_wind_mesh = _canonical_from_arrays(box.vertices, bad_wind_faces)
    fixed_w, entry_w = fix_winding(bad_wind_mesh)
    assert entry_w.applied is True
    rep_w = analyze_mesh(fixed_w)
    assert rep_w.topology.is_winding_consistent is True
    assert rep_w.topology.has_inverted_winding is False


def test_repair_mesh_combined_pipeline_leaves_source_untouched() -> None:
    box = trimesh.creation.box(extents=[1.2, 1.8, 0.8])
    open_faces = box.faces[:-2].copy()
    # Flip face 0 winding
    open_faces[0] = open_faces[0, ::-1]
    # Add coincident duplicate vertex + zero-area face + tiny loose triangle
    verts = np.vstack(
        [
            box.vertices,
            box.vertices[0:1],
            np.array([[4.0, 0.0, 0.0], [4.1, 0.0, 0.0], [4.0, 0.1, 0.0]]),
        ]
    )
    faces = np.vstack(
        [
            open_faces,
            np.array([[0, 1, 8], [9, 10, 11]]),
        ]
    )
    dirty = _canonical_from_arrays(verts, faces)
    verts_snapshot = dirty.vertices.tobytes()
    faces_snapshot = dirty.faces.tobytes()
    before_hash = compute_canonical_hash(dirty)

    result = repair_mesh(dirty)
    assert dirty.vertices.tobytes() == verts_snapshot
    assert dirty.faces.tobytes() == faces_snapshot
    assert compute_canonical_hash(dirty) == before_hash
    assert result.after_sha256 != result.before_sha256
    assert any(c.applied for c in result.change_log)
    assert result.after_report.rig_readiness.score > result.before_report.rig_readiness.score
    assert result.after_report.topology.is_watertight is True
    assert result.after_report.topology.is_manifold is True
    assert result.after_report.topology.is_winding_consistent is True
    assert result.after_report.topology.connected_components == 1
    assert result.after_report.rig_readiness.score >= 85


def test_decimate_to_budget_within_hausdorff_threshold() -> None:
    # 1. Subdivided sphere (5120 tris -> 2000 tris)
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    sphere_mesh = _canonical_from_arrays(sphere.vertices, sphere.faces)
    res_sphere = decimate_to_budget(sphere_mesh, target_faces=2000)
    assert res_sphere.after_faces <= 2100
    assert res_sphere.hausdorff_ratio < 0.01
    assert res_sphere.within_budget is True

    # 2. Torus (2304 tris -> 1000 tris)
    torus = trimesh.creation.torus(
        major_radius=1.0,
        minor_radius=0.3,
        major_sections=48,
        minor_sections=24,
    )
    torus_mesh = _canonical_from_arrays(torus.vertices, torus.faces)
    res_torus = decimate_to_budget(torus_mesh, target_faces=1000)
    assert res_torus.after_faces <= 1050
    assert res_torus.hausdorff_ratio < 0.01
    assert res_torus.within_budget is True
    print(
        f"MEASURED_HAUSDORFF sphere_ratio={res_sphere.hausdorff_ratio:.6f} "
        f"torus_ratio={res_torus.hausdorff_ratio:.6f}"
    )


def test_fill_small_holes_skips_collinear_slit_loop() -> None:
    slit_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ]
    )
    slit_faces = np.array(
        [
            [3, 0, 5],
            [0, 4, 5],
            [2, 3, 5],
            [4, 2, 5],
            [0, 3, 1],
            [1, 3, 2],
            [0, 2, 4],
        ]
    )
    mesh = _canonical_from_arrays(slit_verts, slit_faces)

    repaired, entry = fill_small_holes(mesh, max_hole_edges=8)
    assert entry.applied is False
    assert repaired.faces.shape[0] == 7
    assert analyze_mesh(repaired).topology.degenerate_face_count == 0


def test_fix_winding_preserves_majority_orientation_on_open_shell() -> None:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.5, 0.0, 0.0],
            [3.5, 1.0, 0.0],
        ]
    )
    # Triangle 0 is the single largest face (area=1.0) and is inverted (-Z),
    # while triangles 1..3 combined (area=1.5 > 1.0) face +Z.
    faces = np.array(
        [
            [0, 1, 2],
            [1, 2, 3],
            [2, 4, 3],
            [3, 4, 5],
        ]
    )
    mesh = _canonical_from_arrays(verts, faces)

    fixed, entry = fix_winding(mesh)
    assert entry.applied is True
    assert entry.details["flipped_faces"] == 1
    assert np.all(fixed.face_normals[:, 2] > 0.99)


def test_stitch_t_junctions_connects_coarse_and_dense_patches() -> None:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [1.5, 2.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.5, -1.5, 0.0],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 5, 3],
            [3, 5, 4],
            [4, 5, 1],
        ]
    )
    mesh = _canonical_from_arrays(verts, faces)
    before_rep = analyze_mesh(mesh)

    repaired, entry = stitch_t_junctions(mesh)
    assert entry.applied is True
    assert int(entry.details["stitched_vertices"]) >= 2
    assert repaired.faces.shape[0] == 6

    after_rep = analyze_mesh(repaired)
    assert after_rep.topology.is_manifold is True
    assert after_rep.topology.degenerate_face_count == 0
    assert after_rep.topology.boundary_edge_count < before_rep.topology.boundary_edge_count


def test_stitch_t_junctions_welds_micro_gap_boundary_corners() -> None:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0003, 0.0, 0.0],
            [0.5003, 1.0, 0.0],
            [-0.4, 0.8, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    mesh = _canonical_from_arrays(verts, faces)
    before_rep = analyze_mesh(mesh)
    assert before_rep.topology.boundary_edge_count == 6

    repaired, entry = stitch_t_junctions(mesh)
    assert entry.applied is True
    assert int(entry.details["welded_seam_corners"]) == 2
    assert repaired.vertices.shape[0] == 4

    after_rep = analyze_mesh(repaired)
    assert after_rep.topology.boundary_edge_count == 4
    assert after_rep.topology.degenerate_face_count == 0

"""Unit tests for deterministic meshcore ML feature builders and persistence (P2-14, P2-15)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh

from meshcore.canonical import CanonicalMesh
from meshcore.features import (
    ALLOWED_POINT_COUNTS,
    MeshGraphFeature,
    PointCloudFeature,
    VoxelGridFeature,
    apply_affine_points,
    build_mesh_graph,
    build_point_cloud,
    build_voxel_grid,
    compute_arrays_sha256,
    deserialize_feature_bytes,
    feature_storage_keys,
    load_feature,
    parse_feature_metadata_bytes,
    save_feature,
    serialize_feature_bytes,
)
from meshcore.parsers import SupportedFormat, parse_mesh_bytes


def _from_trimesh(mesh: trimesh.Trimesh) -> CanonicalMesh:
    exported = mesh.export(file_type="glb")
    if not isinstance(exported, bytes):
        raise TypeError("Expected binary GLB bytes from trimesh export.")
    return parse_mesh_bytes(exported, source_format=SupportedFormat.GLB)


def _open_cylinder_mesh(radius: float = 0.5, height: float = 1.6, segs: int = 24) -> CanonicalMesh:
    lines: list[str] = []
    for y in (-0.5 * height, 0.0, 0.5 * height):
        for i in range(segs):
            ang = 2.0 * math.pi * float(i) / float(segs)
            lines.append(f"v {radius * math.cos(ang):.6f} {y:.6f} {radius * math.sin(ang):.6f}")
    for ring in range(2):
        base = ring * segs + 1
        nxt = (ring + 1) * segs + 1
        for i in range(segs):
            a = base + i
            b = base + ((i + 1) % segs)
            c = nxt + i
            d = nxt + ((i + 1) % segs)
            lines.append(f"f {a} {b} {d}")
            lines.append(f"f {a} {d} {c}")
    return parse_mesh_bytes("\n".join(lines).encode("utf-8"), source_format=SupportedFormat.OBJ)


@pytest.mark.parametrize("num_points", sorted(ALLOWED_POINT_COUNTS))
def test_point_cloud_allowed_counts_and_determinism(num_points: int) -> None:
    mesh = _from_trimesh(trimesh.creation.icosphere(subdivisions=2, radius=1.2))
    pc1 = build_point_cloud(mesh, num_points=num_points, seed=42)
    pc2 = build_point_cloud(mesh, num_points=num_points, seed=42)
    pc_diff = build_point_cloud(mesh, num_points=num_points, seed=99)

    assert pc1.xyz.shape == (num_points, 3)
    assert pc1.normals.shape == (num_points, 3)
    assert pc1.curvature.shape == (num_points, 2)
    assert pc1.face_ids.shape == (num_points,)
    assert pc1.barycentric.shape == (num_points, 3)

    assert np.array_equal(pc1.xyz, pc2.xyz)
    assert np.array_equal(pc1.normals, pc2.normals)
    assert np.array_equal(pc1.curvature, pc2.curvature)
    assert np.array_equal(pc1.face_ids, pc2.face_ids)
    assert np.array_equal(pc1.barycentric, pc2.barycentric)
    assert not np.array_equal(pc1.face_ids, pc_diff.face_ids)

    n_norms = np.linalg.norm(pc1.normals, axis=1)
    assert np.allclose(n_norms, 1.0, atol=1e-4)
    assert np.all(np.isfinite(pc1.curvature))
    assert np.all((pc1.face_ids >= 0) & (pc1.face_ids < mesh.faces.shape[0]))
    assert np.all(pc1.barycentric >= -1e-6)
    assert np.allclose(np.sum(pc1.barycentric, axis=1), 1.0, atol=1e-5)

    # Forward & inverse transform round-trip.
    assert np.allclose(pc1.forward_transform @ pc1.inverse_transform, np.eye(4), atol=1e-12)
    world_pts = apply_affine_points(pc1.xyz, pc1.inverse_transform)
    vmin = np.min(mesh.vertices.astype(np.float64), axis=0)
    vmax = np.max(mesh.vertices.astype(np.float64), axis=0)
    assert np.all(world_pts >= vmin - 1e-4)
    assert np.all(world_pts <= vmax + 1e-4)


def test_point_cloud_rejects_invalid_size() -> None:
    mesh = _from_trimesh(trimesh.creation.box(extents=[1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="num_points must be one of"):
        build_point_cloud(mesh, num_points=1024, seed=0)


def test_mesh_graph_features_dihedrals_and_knn() -> None:
    cube = _from_trimesh(trimesh.creation.box(extents=[2.0, 1.0, 1.0]))
    graph = build_mesh_graph(cube, knn_k=4, seed=7)

    n_verts = cube.vertices.shape[0]
    assert graph.node_features.shape == (n_verts, 9)
    assert graph.edge_index.shape[0] == 2
    n_edges = graph.edge_index.shape[1]
    assert n_edges > 0
    assert graph.edge_features.shape == (n_edges, 5)
    assert graph.edge_kind.shape == (n_edges,)
    assert np.all(np.isfinite(graph.node_features))
    assert np.all(np.isfinite(graph.edge_features))

    # Lexicographically sorted directed edges with no self-loops.
    src, dst = graph.edge_index[0], graph.edge_index[1]
    assert np.all(src != dst)
    pairs = list(zip(src.tolist(), dst.tolist(), strict=True))
    assert pairs == sorted(pairs)

    # Cube face edges should exhibit coplanar 0 rad diagonals and pi/2 orthogonal edges.
    face_mask = (graph.edge_kind == 0) | (graph.edge_kind == 2)
    face_dihedrals = graph.edge_features[face_mask, 1]
    assert np.any(np.isclose(face_dihedrals, 0.0, atol=1e-4))
    assert np.any(np.isclose(face_dihedrals, math.pi / 2.0, atol=1e-4))

    # Verify inverse transform restores canonical vertex coordinates.
    assert np.allclose(graph.forward_transform @ graph.inverse_transform, np.eye(4), atol=1e-12)
    restored = apply_affine_points(graph.node_features[:, :3], graph.inverse_transform)
    assert np.allclose(restored, cube.vertices.astype(np.float64), atol=1e-5)

    # Larger mesh with knn_k=4 produces explicit knn_only (kind=1) shortcut edges too.
    torus = _from_trimesh(trimesh.creation.torus(major_radius=1.0, minor_radius=0.35))
    torus_graph = build_mesh_graph(torus, knn_k=8, seed=11)
    assert np.any(torus_graph.edge_kind == 1)
    torus_graph2 = build_mesh_graph(torus, knn_k=8, seed=11)
    assert np.array_equal(torus_graph.node_features, torus_graph2.node_features)
    assert np.array_equal(torus_graph.edge_index, torus_graph2.edge_index)
    assert np.array_equal(torus_graph.edge_features, torus_graph2.edge_features)


def test_voxel_grid_occupancy_and_sdf_64_and_128() -> None:
    cube = _from_trimesh(trimesh.creation.box(extents=[2.0, 2.0, 2.0]))
    vox64 = build_voxel_grid(cube, resolution=64, mode="occupancy", seed=5)
    assert vox64.resolution == 64
    assert vox64.is_signed is True
    assert vox64.coords.ndim == 2 and vox64.coords.shape[1] == 3
    assert vox64.values.shape == (vox64.coords.shape[0],)
    assert np.allclose(vox64.values, 1.0)

    dense64 = vox64.to_dense()
    assert dense64.shape == (64, 64, 64)
    # Interior center of cube is filled; corner outside padded bbox is empty.
    assert dense64[32, 32, 32] == 1.0
    assert dense64[0, 0, 0] == 0.0

    # Voxel inverse transform recovers canonical origin near center index 31.5.
    assert np.allclose(vox64.forward_transform @ vox64.inverse_transform, np.eye(4), atol=1e-11)
    origin_world = apply_affine_points(np.array([[31.5, 31.5, 31.5]]), vox64.inverse_transform)
    assert np.allclose(origin_world, np.zeros((1, 3)), atol=1e-6)

    # Torus interior is filled while center hole stays empty.
    torus = _from_trimesh(trimesh.creation.torus(major_radius=1.0, minor_radius=0.3))
    torus_occ = build_voxel_grid(torus, resolution=64, mode="occupancy", seed=5).to_dense()
    assert torus_occ[32, 32, 32] == 0.0

    # 128^3 SDF on closed cube has negative interior, 0 surface, and positive narrow band.
    sdf128 = build_voxel_grid(
        cube,
        resolution=128,
        mode="sdf",
        truncation_voxels=3,
        seed=5,
    )
    assert sdf128.resolution == 128
    assert sdf128.mode == "sdf"
    assert sdf128.is_signed is True
    assert np.any(sdf128.values < 0.0)
    assert np.any(sdf128.values == 0.0)
    assert np.any(sdf128.values > 0.0)
    assert np.all((sdf128.values >= -1.0) & (sdf128.values <= 1.0))

    # Open mesh skips signed interior fill (is_signed=False, non-negative SDF only).
    open_cyl = _open_cylinder_mesh()
    open_sdf = build_voxel_grid(open_cyl, resolution=64, mode="sdf", seed=5)
    assert open_sdf.is_signed is False
    assert np.all(open_sdf.values >= 0.0)

    with pytest.raises(ValueError, match="resolution must be in"):
        build_voxel_grid(cube, resolution=32)
    with pytest.raises(ValueError, match="resolution must be in"):
        build_voxel_grid(cube, resolution=256)


def test_feature_persistence_json_yaml_and_integrity(tmp_path: Path) -> None:
    sphere = _from_trimesh(trimesh.creation.icosphere(subdivisions=2, radius=1.0))
    pc = build_point_cloud(sphere, num_points=2048, seed=13)
    graph = build_mesh_graph(sphere, knn_k=6, seed=13)
    vox = build_voxel_grid(sphere, resolution=64, mode="sdf", seed=13)

    # Check Section 5.7 storage key structure.
    npz_key, meta_key = feature_storage_keys(
        "org_1", "proj_2", "asset_3", "v1", "point_cloud", metadata_format="json"
    )
    assert npz_key == "org_1/proj_2/asset_3/v1/features/point_cloud.npz"
    assert meta_key == "org_1/proj_2/asset_3/v1/features/point_cloud.json"

    for feat, fmt in (
        (pc, "json"),
        (pc, "yaml"),
        (graph, "json"),
        (graph, "yaml"),
        (vox, "json"),
        (vox, "yaml"),
    ):
        npz_path, m_path = save_feature(
            feat,
            tmp_path / fmt,
            metadata_format=fmt,  # type: ignore[arg-type]
        )
        loaded = load_feature(npz_path, m_path)
        assert type(loaded) is type(feat)
        if isinstance(feat, PointCloudFeature) and isinstance(loaded, PointCloudFeature):
            assert np.array_equal(feat.xyz, loaded.xyz)
            assert np.array_equal(feat.face_ids, loaded.face_ids)
        elif isinstance(feat, MeshGraphFeature) and isinstance(loaded, MeshGraphFeature):
            assert np.array_equal(feat.node_features, loaded.node_features)
            assert np.array_equal(feat.edge_index, loaded.edge_index)
            assert np.array_equal(feat.edge_kind, loaded.edge_kind)
        elif isinstance(feat, VoxelGridFeature) and isinstance(loaded, VoxelGridFeature):
            assert np.array_equal(feat.coords, loaded.coords)
            assert np.array_equal(feat.values, loaded.values)
            assert feat.mode == loaded.mode
            assert feat.is_signed == loaded.is_signed

    # Checksum tamper detection and schema version enforcement.
    npz_bytes, json_bytes = serialize_feature_bytes(pc, metadata_format="json")
    meta_dict: dict[str, Any] = json.loads(json_bytes.decode("utf-8"))
    meta_dict["arrays_sha256"] = "0" * 64
    tampered_json = json.dumps(meta_dict).encode("utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        deserialize_feature_bytes(npz_bytes, tampered_json, metadata_format="json")

    parsed_meta = parse_feature_metadata_bytes(json_bytes, metadata_format="json")
    assert parsed_meta.arrays_sha256 == compute_arrays_sha256(
        {
            "xyz": pc.xyz,
            "normals": pc.normals,
            "curvature": pc.curvature,
            "face_ids": pc.face_ids,
            "barycentric": pc.barycentric,
            "forward_transform": pc.forward_transform,
            "inverse_transform": pc.inverse_transform,
        }
    )

    bad_schema_dict = json.loads(json_bytes.decode("utf-8"))
    bad_schema_dict["schema_version"] = "99.0.0"
    with pytest.raises(ValueError, match="Unsupported feature schema_version"):
        deserialize_feature_bytes(
            npz_bytes, json.dumps(bad_schema_dict).encode("utf-8"), metadata_format="json"
        )

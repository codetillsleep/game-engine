"""Tests verifying GLB skeleton matrices match CanonicalMesh unit/axis normalization."""

from __future__ import annotations

import numpy as np
import pygltflib
import trimesh

from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from rigcore import (
    H_CORE_TEMPLATE,
    build_template_hierarchy_rig,
    compute_classical_skin_weights,
    export_skinned_glb,
)


def _sample_skinned_glb() -> tuple[bytes, np.ndarray]:
    box = trimesh.creation.box(extents=[1.6, 1.75, 0.35]).subdivide()
    box.apply_translation([0.0, 0.875, 0.0])
    verts = np.asarray(box.vertices, dtype=np.float32)
    faces = np.asarray(box.faces, dtype=np.int32)
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    rig = build_template_hierarchy_rig(heads, tails, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)
    glb_bytes = export_skinned_glb(verts, faces, rig, weights, target_naming="canonical")
    return glb_bytes, heads


def test_skeleton_rest_matrices_follow_mesh_node_transform_and_canonical_units() -> None:
    glb_bytes, orig_heads = _sample_skinned_glb()

    # Scale the skinned mesh node x100 (cm export) and parse with source_units='centimeters'
    gltf = pygltflib.GLTF2.load_from_bytes(glb_bytes)
    assert gltf.nodes
    gltf.nodes[0].scale = [100.0, 100.0, 100.0]
    scaled_glb = b"".join(gltf.save_to_bytes())

    mesh = parse_mesh_bytes(
        scaled_glb,
        source_format=SupportedFormat.GLB,
        source_units="centimeters",
        source_up="+Y",
    )
    assert mesh.skeleton is not None
    parsed_heads = mesh.skeleton.rest_matrices[:, :3, 3]
    # Joints converted back to meters should align with original meter heads within 1e-3
    assert np.allclose(parsed_heads, orig_heads, atol=1e-3)

    # Also test Z-up -> Y-up axis conversion
    zup_mesh = parse_mesh_bytes(
        glb_bytes,
        source_format=SupportedFormat.GLB,
        source_units="meters",
        source_up="+Z",
    )
    assert zup_mesh.skeleton is not None
    zup_heads = zup_mesh.skeleton.rest_matrices[:, :3, 3]
    # Canonicalization maps +Z -> +Y and +Y -> -Z cleanly for both vertices and joints
    v_min = np.min(zup_mesh.vertices, axis=0) - 0.15
    v_max = np.max(zup_mesh.vertices, axis=0) + 0.15
    assert np.all(zup_heads >= v_min[None, :])
    assert np.all(zup_heads <= v_max[None, :])

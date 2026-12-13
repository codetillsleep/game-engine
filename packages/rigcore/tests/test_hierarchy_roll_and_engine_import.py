"""Tests for P3-10 hierarchy/roll math and P3-11 Blender/Unity/Unreal import axis checks."""

from __future__ import annotations

import math

import numpy as np
import pygltflib
import pytest
import trimesh

from rigcore import (
    H_CORE_TEMPLATE,
    apply_rule_based_rolls,
    bone_world_rotation,
    build_template_hierarchy_rig,
    compute_classical_skin_weights,
    export_skinned_glb,
    fit_template_joints_from_landmarks,
    roll_from_bone_frame,
    validate_rig,
    verify_glb_engine_import,
    wrap_angle_deg,
)


def _sample_humanoid_mesh_and_landmarks() -> tuple[
    np.ndarray, np.ndarray, dict[str, tuple[float, float, float]]
]:
    parts: list[trimesh.Trimesh] = []

    def _add_box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> None:
        box = trimesh.creation.box(extents=extents).subdivide()
        box.apply_translation(center)
        parts.append(box)

    _add_box((0.30, 0.56, 0.18), (0.0, 1.20, 0.0))
    _add_box((0.20, 0.22, 0.20), (0.0, 1.61, 0.01))
    _add_box((0.64, 0.09, 0.09), (0.49, 1.42, 0.0))
    _add_box((0.64, 0.09, 0.09), (-0.49, 1.42, 0.0))
    _add_box((0.12, 0.92, 0.12), (0.10, 0.49, 0.0))
    _add_box((0.12, 0.92, 0.12), (-0.10, 0.49, 0.0))
    _add_box((0.12, 0.08, 0.22), (0.10, 0.04, 0.08))
    _add_box((0.12, 0.08, 0.22), (-0.10, 0.04, 0.08))

    combined = trimesh.util.concatenate(parts)
    landmarks: dict[str, tuple[float, float, float]] = {
        "pelvis": (0.0, 0.96, 0.0),
        "mid_spine": (0.0, 1.15, 0.0),
        "chest": (0.0, 1.32, 0.0),
        "neck_base": (0.0, 1.46, 0.0),
        "chin": (0.0, 1.54, 0.05),
        "head_top": (0.0, 1.71, 0.01),
        "shoulder_L": (0.17, 1.42, -0.01),
        "shoulder_R": (-0.17, 1.42, -0.01),
        "elbow_L": (0.43, 1.42, -0.01),
        "elbow_R": (-0.43, 1.42, -0.01),
        "wrist_L": (0.68, 1.42, 0.01),
        "wrist_R": (-0.68, 1.42, 0.01),
        "hand_tip_L": (0.80, 1.42, 0.01),
        "hand_tip_R": (-0.80, 1.42, 0.01),
        "hip_L": (0.10, 0.94, 0.0),
        "hip_R": (-0.10, 0.94, 0.0),
        "knee_L": (0.10, 0.51, 0.01),
        "knee_R": (-0.10, 0.51, 0.01),
        "ankle_L": (0.10, 0.08, -0.01),
        "ankle_R": (-0.10, 0.08, -0.01),
        "toe_L": (0.10, 0.02, 0.17),
        "toe_R": (-0.10, 0.02, 0.17),
    }
    return (
        np.asarray(combined.vertices, dtype=np.float32),
        np.asarray(combined.faces, dtype=np.int32),
        landmarks,
    )


def test_bone_frame_and_roll_bijection_no_flipped_axes() -> None:
    directions = [
        (0.0, 1.0, 0.0),     # straight +Y (spine)
        (0.0, -1.0, 0.0),    # straight -Y antiparallel singularity (legs!)
        (1.0, 0.0, 0.0),     # +X (left arm)
        (-1.0, 0.0, 0.0),    # -X (right arm)
        (0.0, 0.0, 1.0),     # +Z (feet/toes)
        (0.3, -0.8, 0.5),    # diagonal
    ]
    for d in directions:
        head = np.array([0.1, 0.8, -0.05], dtype=np.float64)
        vec = np.asarray(d, dtype=np.float64)
        unit_vec = vec / np.linalg.norm(vec)
        tail = head + 0.35 * unit_vec

        for roll in (-165.0, -45.0, 0.0, 32.5, 135.0):
            rot = bone_world_rotation(head, tail, roll_deg=roll)
            assert rot.shape == (3, 3)
            assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
            assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-6)
            assert np.allclose(rot[:, 1], unit_vec, atol=1e-6)

            recovered = roll_from_bone_frame(head, tail, rot)
            diff = wrap_angle_deg(recovered - roll)
            assert abs(diff) < 1e-4


def test_template_hierarchy_and_rule_based_roll_symmetry() -> None:
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)

    rig_rule = build_template_hierarchy_rig(heads, tails, template="H-Core")
    assert rig_rule.template == "H-Core"
    assert len(rig_rule.bones) == 24
    for spec, bone in zip(H_CORE_TEMPLATE.specs, rig_rule.bones, strict=True):
        assert bone.name == spec.name
        assert bone.parent == spec.parent
        rot = bone_world_rotation(bone.head, bone.tail, bone.roll_deg)
        assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-6)

    # Check bilateral +Z forward axis alignment on L/R upper arms and legs
    by_name = {b.name: b for b in rig_rule.bones}
    for base in ("upper_arm", "lower_arm", "upper_leg", "lower_leg"):
        b_l = by_name[f"{base}_L"]
        b_r = by_name[f"{base}_R"]
        r_l = bone_world_rotation(b_l.head, b_l.tail, b_l.roll_deg)
        r_r = bone_world_rotation(b_r.head, b_r.tail, b_r.roll_deg)
        assert r_l[2, 2] > 0.9
        assert r_r[2, 2] > 0.9

    # Residual composition wraps cleanly
    rig_res = apply_rule_based_rolls(rig_rule, roll_residuals_deg={"hand_L": 15.0, "hand_R": -15.0})
    res_map = {b.name: b for b in rig_res.bones}
    assert math.isclose(
        abs(wrap_angle_deg(res_map["hand_L"].roll_deg - by_name["hand_L"].roll_deg - 15.0)),
        0.0,
        abs_tol=1e-4,
    )

    verts, _, landmarks = _sample_humanoid_mesh_and_landmarks()
    baseline_rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    rep = validate_rig(baseline_rig, vertices=verts)
    assert rep.passed is True


@pytest.mark.parametrize(
    ("target_naming", "engine"),
    [
        ("rigify", "blender"),
        ("unity", "unity"),
        ("unreal", "unreal"),
    ],
)
def test_glb_export_oriented_frames_and_engine_import_no_flipped_axes(
    target_naming: str,
    engine: str,
) -> None:
    verts, faces, landmarks = _sample_humanoid_mesh_and_landmarks()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)

    glb_bytes = export_skinned_glb(
        verts,
        faces,
        rig,
        weights,
        target_naming=target_naming,  # type: ignore[arg-type]
    )
    report = verify_glb_engine_import(
        glb_bytes,
        rig,
        weights,
        engine=engine,  # type: ignore[arg-type]
    )
    assert report.passed is True, (
        f"Engine {engine} import check failed: flipped={report.flipped_bones}, "
        f"hierarchy={report.hierarchy_errors}, missing={report.missing_required_bones}, "
        f"bind_err={report.max_bind_identity_error}, axis_err={report.max_axis_alignment_error_deg}"
    )
    assert report.flipped_bones == []
    assert report.hierarchy_errors == []
    assert report.missing_required_bones == []
    assert report.max_bind_identity_error < 1e-4
    assert report.max_axis_alignment_error_deg < 0.5
    assert report.max_weight_error <= 1e-3


def test_engine_import_verifier_catches_flipped_axis_and_broken_hierarchy() -> None:
    verts, faces, landmarks = _sample_humanoid_mesh_and_landmarks()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)
    glb_bytes = export_skinned_glb(verts, faces, rig, weights, target_naming="unity")

    gltf = pygltflib.GLTF2.load_from_bytes(glb_bytes)
    assert gltf.nodes is not None
    # Corrupt one joint's scale to negative X -> flipped axis!
    corrupted_node_idx = gltf.skins[0].joints[5]
    gltf.nodes[corrupted_node_idx].scale = [-1.0, 1.0, 1.0]
    corrupted_bytes = b"".join(gltf.save_to_bytes())

    report = verify_glb_engine_import(corrupted_bytes, rig, weights, engine="unity")
    assert report.passed is False
    assert gltf.nodes[corrupted_node_idx].name in report.flipped_bones

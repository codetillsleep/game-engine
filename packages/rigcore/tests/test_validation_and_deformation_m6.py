"""Tests for P3-18 9-rule validators and P3-19 16-pose deformation + self-intersection suite."""

from __future__ import annotations

import numpy as np
import trimesh

from rigcore import (
    DEFORMATION_POSES_16,
    VALIDATOR_CODES,
    DeformationThresholds,
    SparseSkinWeights,
    compute_classical_skin_weights,
    compute_self_intersection_ratio,
    fit_template_joints_from_landmarks,
    run_deformation_suite,
    validate_rig,
)


def _sample_humanoid() -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float, float]]]:
    parts: list[trimesh.Trimesh] = []

    def _box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> None:
        b = trimesh.creation.box(extents=extents).subdivide()
        b.apply_translation(center)
        parts.append(b)

    _box((0.30, 0.56, 0.18), (0.0, 1.20, 0.0))
    _box((0.20, 0.22, 0.20), (0.0, 1.61, 0.01))
    _box((0.64, 0.09, 0.09), (0.49, 1.42, 0.0))
    _box((0.64, 0.09, 0.09), (-0.49, 1.42, 0.0))
    _box((0.12, 0.92, 0.12), (0.10, 0.49, 0.0))
    _box((0.12, 0.92, 0.12), (-0.10, 0.49, 0.0))
    _box((0.12, 0.08, 0.22), (0.10, 0.04, 0.08))
    _box((0.12, 0.08, 0.22), (-0.10, 0.04, 0.08))

    combined = trimesh.util.concatenate(parts)
    landmarks: dict[str, tuple[float, float, float]] = {
        "pelvis": (0.0, 0.96, 0.0),
        "mid_spine": (0.0, 1.15, 0.0),
        "chest": (0.0, 1.32, 0.0),
        "neck_base": (0.0, 1.46, 0.0),
        "chin": (0.0, 1.54, 0.05),
        "head_top": (0.0, 1.71, 0.01),
        "shoulder_L": (0.17, 1.42, 0.0),
        "shoulder_R": (-0.17, 1.42, 0.0),
        "elbow_L": (0.43, 1.42, 0.0),
        "elbow_R": (-0.43, 1.42, 0.0),
        "wrist_L": (0.68, 1.42, 0.0),
        "wrist_R": (-0.68, 1.42, 0.0),
        "hand_tip_L": (0.80, 1.42, 0.0),
        "hand_tip_R": (-0.80, 1.42, 0.0),
        "hip_L": (0.10, 0.94, 0.0),
        "hip_R": (-0.10, 0.94, 0.0),
        "knee_L": (0.10, 0.51, 0.0),
        "knee_R": (-0.10, 0.51, 0.0),
        "ankle_L": (0.10, 0.08, 0.0),
        "ankle_R": (-0.10, 0.08, 0.0),
        "toe_L": (0.10, 0.02, 0.17),
        "toe_R": (-0.10, 0.02, 0.17),
    }
    return (
        np.asarray(combined.vertices, dtype=np.float32),
        np.asarray(combined.faces, dtype=np.int32),
        landmarks,
    )


def test_all_nine_validator_codes_enumerated_and_checked() -> None:
    assert set(VALIDATOR_CODES) == {
        "SINGLE_ROOT",
        "ACYCLIC_HIERARCHY",
        "LR_SYMMETRY",
        "BONE_LENGTH_BOUNDS",
        "JOINTS_INSIDE_VOLUME",
        "WEIGHTS_NORMALIZED",
        "NO_UNWEIGHTED_VERTS",
        "EXPORT_INFLUENCE_CAP",
        "ISLAND_COVERAGE",
    }

    verts, faces, landmarks = _sample_humanoid()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)

    rep = validate_rig(rig, skin_weights=weights, vertices=verts, faces=faces, export_mode=True)
    assert rep.passed is True, f"Expected pass, failed: {rep.failed_codes}"
    assert {c.code for c in rep.checks} == set(VALIDATOR_CODES)

    # Corrupt BONE_LENGTH_BOUNDS with an absurdly stretched limb segment (> 0.70 * span)
    long_bones = [b.model_copy() for b in rig.bones]
    ua_l = next(b.id for b in long_bones if b.name == "upper_arm_L")
    long_bones[ua_l] = long_bones[ua_l].model_copy(
        update={"head": (0.17, 1.42, 0.0), "tail": (1.95, 1.42, 0.0)}
    )
    long_rig = rig.model_copy(update={"bones": long_bones})
    long_rep = validate_rig(long_rig, skin_weights=weights, vertices=verts, faces=faces)
    assert "BONE_LENGTH_BOUNDS" in long_rep.failed_codes

    # Floating joint far outside arm/torso fails JOINTS_INSIDE_VOLUME even inside AABB corner
    float_bones = [b.model_copy() for b in rig.bones]
    kn_l = next(b.id for b in float_bones if b.name == "lower_leg_L")
    float_bones[kn_l] = float_bones[kn_l].model_copy(update={"head": (0.72, 0.25, 0.0)})
    float_rig = rig.model_copy(update={"bones": float_bones})
    float_rep = validate_rig(float_rig, skin_weights=weights, vertices=verts, faces=faces)
    assert "JOINTS_INSIDE_VOLUME" in float_rep.failed_codes


def test_self_intersection_detector_exactness_and_16_pose_suite() -> None:
    # 1. Analytical triangle-triangle intersection test
    disjoint_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    tri_faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    ratio_clean, pairs_clean = compute_self_intersection_ratio(disjoint_verts, tri_faces)
    assert ratio_clean == 0.0
    assert pairs_clean == 0

    crossing_verts = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.4, -1.0],
            [0.0, 0.4, 1.0],
            [0.0, -0.5, 0.0],
        ],
        dtype=np.float64,
    )
    ratio_hit, pairs_hit = compute_self_intersection_ratio(crossing_verts, tri_faces)
    assert ratio_hit == 1.0
    assert pairs_hit == 1

    # 2. 16-pose deformation suite passes cleanly on well-rigged humanoid
    assert len(DEFORMATION_POSES_16) >= 16
    for required_pose in (
        "arm_raise_L",
        "elbow_bend_90",
        "knee_bend_90",
        "hip_flex_L",
        "spine_twist",
        "head_turn_tilt",
        "forearm_twist_90",
        "torso_side_bend",
        "kick_forward_L",
        "shoulder_shrug",
    ):
        assert required_pose in DEFORMATION_POSES_16

    verts, faces, landmarks = _sample_humanoid()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)

    suite = run_deformation_suite(
        verts,
        faces,
        rig,
        weights,
        poses=DEFORMATION_POSES_16,
        thresholds=DeformationThresholds(),
    )
    assert len(suite.poses) == 16
    assert suite.passed is True, f"Failed poses: {suite.failed_poses}"
    payload = suite.to_dict()
    assert payload["passed"] is True
    assert "self_intersection_ratio" in payload["poses"][0]
    assert "volume_change_ratio" in payload["poses"][0]

    # 3. Severely broken weights on right arm crossing straight through torso trigger failure
    bad_idx = np.zeros((verts.shape[0], 1), dtype=np.int32)
    name_to_id = {b.name: b.id for b in rig.bones}
    arm_verts = verts[:, 0] > 0.25
    bad_idx[:, 0] = np.where(arm_verts, name_to_id["lower_leg_R"], name_to_id["hips"])
    bad_w = SparseSkinWeights(
        indices=bad_idx, weights=np.ones((verts.shape[0], 1), dtype=np.float32)
    )
    broken_suite = run_deformation_suite(
        verts,
        faces,
        rig,
        bad_w,
        poses=DEFORMATION_POSES_16,
    )
    assert broken_suite.passed is False

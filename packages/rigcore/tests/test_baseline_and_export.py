"""End-to-end tests for classical baseline joints/weights, validators, and GLB export."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pygltflib
import trimesh
from PIL import Image

from rigcore import (
    DEFORMATION_POSES_12,
    REQUIRED_LANDMARK_IDS,
    SparseSkinWeights,
    compute_classical_skin_weights,
    export_rig_bundle,
    export_skinned_glb,
    fit_template_joints_from_landmarks,
    render_pose_strip_png,
    run_deformation_suite,
    validate_rig,
)


def _make_humanoid_mesh_and_landmarks() -> tuple[
    np.ndarray, np.ndarray, dict[str, tuple[float, float, float]]
]:
    parts: list[trimesh.Trimesh] = []

    def _add_box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> None:
        box = trimesh.creation.box(extents=extents)
        box = box.subdivide()
        box.apply_translation(center)
        parts.append(box)

    # Torso, neck, head, arms, hands, legs, feet aligned cleanly to landmarks
    _add_box((0.30, 0.56, 0.18), (0.0, 1.20, 0.0))      # torso (y: 0.92..1.48)
    _add_box((0.20, 0.22, 0.20), (0.0, 1.61, 0.01))     # head (y: 1.50..1.72)
    _add_box((0.64, 0.09, 0.09), (0.49, 1.42, 0.0))     # left arm + hand (x: 0.17..0.81)
    _add_box((0.64, 0.09, 0.09), (-0.49, 1.42, 0.0))    # right arm + hand (x: -0.81..-0.17)
    _add_box((0.12, 0.92, 0.12), (0.10, 0.49, 0.0))     # left leg (y: 0.03..0.95)
    _add_box((0.12, 0.92, 0.12), (-0.10, 0.49, 0.0))    # right leg (y: 0.03..0.95)
    _add_box((0.12, 0.08, 0.22), (0.10, 0.04, 0.08))    # left foot
    _add_box((0.12, 0.08, 0.22), (-0.10, 0.04, 0.08))   # right foot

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
    assert set(landmarks.keys()) == set(REQUIRED_LANDMARK_IDS)
    return (
        np.asarray(combined.vertices, dtype=np.float32),
        np.asarray(combined.faces, dtype=np.int32),
        landmarks,
    )


def test_landmark_fitted_joints_and_classical_weights_pass_all_validators() -> None:
    verts, faces, landmarks = _make_humanoid_mesh_and_landmarks()

    # Slightly noisy L/R asymmetry should be cleanly symmetrized when enforce_symmetry=True.
    noisy_lm = dict(landmarks)
    noisy_lm["elbow_L"] = (0.445, 1.43, -0.01)

    rig_core = fit_template_joints_from_landmarks(
        noisy_lm, vertices=verts, template="H-Core", enforce_symmetry=True, input_sha256="d" * 64
    )
    assert rig_core.template == "H-Core"
    assert len(rig_core.bones) == 24

    weights = compute_classical_skin_weights(verts, faces, rig_core, max_influences=4)
    report = validate_rig(
        rig_core,
        skin_weights=weights,
        vertices=verts,
        faces=faces,
        export_mode=False,
    )
    assert report.passed is True, f"Validators failed: {report.failed_codes}"

    # Export-prepared weights pass strict export_mode=True too.
    exp_w = weights.prepare_export_weights(max_influences=4, prune_threshold=0.01)
    exp_report = validate_rig(
        rig_core,
        skin_weights=exp_w,
        vertices=verts,
        faces=faces,
        export_mode=True,
    )
    assert exp_report.passed is True, f"Export validation failed: {exp_report.failed_codes}"

    # H-Full template also fits 63 joints cleanly from the 22 landmarks.
    rig_full = fit_template_joints_from_landmarks(
        landmarks, vertices=verts, template="H-Full", enforce_symmetry=True
    )
    assert rig_full.template == "H-Full"
    assert len(rig_full.bones) == 63


def test_validators_flag_expected_failure_codes() -> None:
    verts, faces, landmarks = _make_humanoid_mesh_and_landmarks()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)

    # 1. Joint outside mesh volume -> JOINTS_INSIDE_VOLUME + LR_SYMMETRY
    bad_bones = [b.model_copy() for b in rig.bones]
    arm_l_idx = next(b.id for b in bad_bones if b.name == "upper_arm_L")
    bad_bones[arm_l_idx] = bad_bones[arm_l_idx].model_copy(
        update={"head": (4.0, 4.0, 0.0), "tail": (4.3, 4.0, 0.0)}
    )
    out_rig = rig.model_copy(update={"bones": bad_bones})
    out_rep = validate_rig(out_rig, skin_weights=weights, vertices=verts, faces=faces)
    assert "JOINTS_INSIDE_VOLUME" in out_rep.failed_codes
    assert "LR_SYMMETRY" in out_rep.failed_codes

    # 2. Unweighted vertex -> NO_UNWEIGHTED_VERTS + ISLAND_COVERAGE + WEIGHTS_NORMALIZED
    bad_w_arr = weights.weights.copy()
    bad_w_arr[0, :] = 0.0
    bad_weights = SparseSkinWeights(indices=weights.indices, weights=bad_w_arr)
    w_rep = validate_rig(rig, skin_weights=bad_weights, vertices=verts, faces=faces)
    assert "NO_UNWEIGHTED_VERTS" in w_rep.failed_codes
    assert "ISLAND_COVERAGE" in w_rep.failed_codes
    assert "WEIGHTS_NORMALIZED" in w_rep.failed_codes

    # 3. 6 active influences fails EXPORT_INFLUENCE_CAP in export_mode=True
    dense_w = compute_classical_skin_weights(verts, faces, rig, max_influences=6)
    cap_rep = validate_rig(
        rig, skin_weights=dense_w, vertices=verts, faces=faces, export_mode=True
    )
    assert "EXPORT_INFLUENCE_CAP" in cap_rep.failed_codes


def test_deformation_suite_12_poses_and_pose_strip_png() -> None:
    verts, faces, landmarks = _make_humanoid_mesh_and_landmarks()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    weights = compute_classical_skin_weights(verts, faces, rig, max_influences=4)

    assert len(DEFORMATION_POSES_12) == 12
    suite = run_deformation_suite(verts, faces, rig, weights)
    assert len(suite.poses) == 12
    assert suite.passed is True, f"Failed poses: {suite.failed_poses}"

    png_bytes = render_pose_strip_png(verts, faces, rig, weights, tile_size=96)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == (4 * 96, 3 * 96)
        assert img.mode == "RGB"


def test_export_skinned_glb_and_bundle_validates_with_pygltflib(tmp_path: Path) -> None:
    verts, faces, landmarks = _make_humanoid_mesh_and_landmarks()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")
    # Pass K=6 raw weights to confirm exporter prunes/caps to <=4 cleanly
    raw_weights = compute_classical_skin_weights(verts, faces, rig, max_influences=6)

    glb_bytes = export_skinned_glb(verts, faces, rig, raw_weights, target_naming="unity")
    gltf = pygltflib.GLTF2.load_from_bytes(glb_bytes)

    assert gltf is not None
    assert len(gltf.skins) == 1
    assert len(gltf.skins[0].joints) == 24
    assert gltf.skins[0].skeleton == 1
    assert gltf.nodes[0].mesh == 0
    assert gltf.nodes[0].skin == 0
    assert gltf.nodes[1].name == "Hips"

    attrs = gltf.meshes[0].primitives[0].attributes
    assert attrs.POSITION is not None
    assert attrs.NORMAL is not None
    assert attrs.JOINTS_0 is not None
    assert attrs.WEIGHTS_0 is not None

    bundle = export_rig_bundle(tmp_path / "out", verts, faces, rig, raw_weights)
    assert bundle["rig_json"].exists()
    assert bundle["weights_npz"].exists()
    assert bundle["rigged_glb"].exists()

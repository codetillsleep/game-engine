"""Tests for P3-14 skin weight refinement and P3-16 geodesic voxel binding."""

from __future__ import annotations

import numpy as np
import trimesh

from rigcore import (
    compute_geodesic_voxel_weights,
    fit_template_joints_from_landmarks,
    laplacian_smooth_weights,
    project_onto_simplex,
    refine_skin_weights,
    validate_rig,
)


def _make_close_limb_humanoid() -> tuple[
    np.ndarray, np.ndarray, dict[str, tuple[float, float, float]]
]:
    parts: list[trimesh.Trimesh] = []

    def _box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> None:
        b = trimesh.creation.box(extents=extents).subdivide().subdivide()
        b.apply_translation(center)
        parts.append(b)

    _box((0.28, 0.56, 0.18), (0.0, 1.20, 0.0))
    _box((0.18, 0.22, 0.18), (0.0, 1.61, 0.01))
    # Arms angled slightly down close to torso to challenge Euclidean heat weights
    _box((0.62, 0.08, 0.08), (0.46, 1.40, 0.0))
    _box((0.62, 0.08, 0.08), (-0.46, 1.40, 0.0))
    # Close inner thighs (4 cm air gap between leg_L and leg_R)
    _box((0.12, 0.92, 0.12), (0.08, 0.49, 0.0))
    _box((0.12, 0.92, 0.12), (-0.08, 0.49, 0.0))
    _box((0.12, 0.08, 0.22), (0.08, 0.04, 0.08))
    _box((0.12, 0.08, 0.22), (-0.08, 0.04, 0.08))

    combined = trimesh.util.concatenate(parts)
    landmarks: dict[str, tuple[float, float, float]] = {
        "pelvis": (0.0, 0.96, 0.0),
        "mid_spine": (0.0, 1.15, 0.0),
        "chest": (0.0, 1.32, 0.0),
        "neck_base": (0.0, 1.46, 0.0),
        "chin": (0.0, 1.54, 0.05),
        "head_top": (0.0, 1.71, 0.01),
        "shoulder_L": (0.16, 1.40, 0.0),
        "shoulder_R": (-0.16, 1.40, 0.0),
        "elbow_L": (0.42, 1.40, 0.0),
        "elbow_R": (-0.42, 1.40, 0.0),
        "wrist_L": (0.66, 1.40, 0.0),
        "wrist_R": (-0.66, 1.40, 0.0),
        "hand_tip_L": (0.77, 1.40, 0.0),
        "hand_tip_R": (-0.77, 1.40, 0.0),
        "hip_L": (0.08, 0.94, 0.0),
        "hip_R": (-0.08, 0.94, 0.0),
        "knee_L": (0.08, 0.51, 0.0),
        "knee_R": (-0.08, 0.51, 0.0),
        "ankle_L": (0.08, 0.08, 0.0),
        "ankle_R": (-0.08, 0.08, 0.0),
        "toe_L": (0.08, 0.02, 0.17),
        "toe_R": (-0.08, 0.02, 0.17),
    }
    return (
        np.asarray(combined.vertices, dtype=np.float32),
        np.asarray(combined.faces, dtype=np.int32),
        landmarks,
    )


def test_simplex_projection_top_k_and_laplacian_refinement() -> None:
    rng = np.random.default_rng(7)
    raw = np.array(
        [
            [-0.4, 0.8, 0.9, 0.1, -0.2, 0.5],
            [0.2, 0.3, 0.5, 0.0, 0.0, 0.0],  # already on simplex
            [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0],  # all negative
        ],
        dtype=np.float64,
    )
    proj = project_onto_simplex(raw)
    assert proj.shape == raw.shape
    assert np.all(proj >= 0.0)
    assert np.allclose(proj.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(proj[1], raw[1], atol=1e-6)

    # Create simple ring mesh with noisy weights and check Laplacian Dirichlet energy drops.
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int32)
    noisy = rng.uniform(0.0, 1.0, size=(4, 24))
    noisy /= noisy.sum(axis=1, keepdims=True)
    smoothed = laplacian_smooth_weights(noisy, faces, iterations=3, alpha=0.4)
    assert np.allclose(smoothed.sum(axis=1), 1.0, atol=1e-6)

    def _dirichlet(w: np.ndarray) -> float:
        total = 0.0
        for a, b, c in faces:
            total += float(np.sum((w[a] - w[b]) ** 2 + (w[b] - w[c]) ** 2 + (w[c] - w[a]) ** 2))
        return total

    assert _dirichlet(smoothed) < _dirichlet(noisy)

    sparse = refine_skin_weights(
        noisy,
        faces,
        max_influences=4,
        min_weight=0.02,
        smooth_iters=2,
    )
    sparse.validate(24)
    assert sparse.max_influences == 4
    assert np.allclose(sparse.weights.sum(axis=1), 1.0, atol=1e-5)


def test_geodesic_voxel_binding_separates_adjacent_limbs_and_passes_validators() -> None:
    verts, faces, landmarks = _make_close_limb_humanoid()
    rig = fit_template_joints_from_landmarks(landmarks, vertices=verts, template="H-Core")

    weights = compute_geodesic_voxel_weights(
        verts,
        faces,
        rig,
        resolution=96,
        max_influences=4,
    )
    rep = validate_rig(
        rig,
        skin_weights=weights,
        vertices=verts,
        faces=faces,
        export_mode=True,
    )
    assert rep.passed is True, f"Geodesic voxel validation failed: {rep.failed_codes}"

    # Verify lower left leg vertices bind predominantly to left leg bones, not right leg bones.
    name_to_id = {b.name: b.id for b in rig.bones}
    left_leg_ids = {name_to_id["upper_leg_L"], name_to_id["lower_leg_L"], name_to_id["foot_L"]}
    right_leg_ids = {name_to_id["upper_leg_R"], name_to_id["lower_leg_R"], name_to_id["foot_R"]}

    left_calf_mask = (verts[:, 0] > 0.04) & (verts[:, 1] > 0.15) & (verts[:, 1] < 0.70)
    assert int(np.sum(left_calf_mask)) > 10
    calf_indices = np.flatnonzero(left_calf_mask)
    left_dom = 0
    right_leak = 0
    for vi in calf_indices:
        best_bone = int(weights.indices[vi, 0])
        if best_bone in left_leg_ids:
            left_dom += 1
        if best_bone in right_leg_ids:
            right_leak += 1
    assert left_dom > 0.85 * len(calf_indices)
    assert right_leak == 0


def test_refine_skin_weights_unifies_coincident_split_normal_vertices() -> None:
    box = trimesh.creation.box(extents=[0.4, 1.2, 0.3]).subdivide()
    orig_v = np.asarray(box.vertices, dtype=np.float32)
    orig_f = np.asarray(box.faces, dtype=np.int32)
    # Convert to flat-shaded triangle soup (every face corner has its own duplicate vertex)
    split_verts = orig_v[orig_f.reshape(-1)]
    split_faces = np.arange(split_verts.shape[0], dtype=np.int32).reshape(-1, 3)

    rng = np.random.default_rng(123)
    noisy_dense = rng.uniform(0.01, 1.0, size=(split_verts.shape[0], 24)).astype(np.float32)
    refined = refine_skin_weights(
        noisy_dense,
        split_faces,
        vertices=split_verts,
        max_influences=4,
        smooth_iters=2,
    )

    coords = np.round(split_verts.astype(np.float64) * 1e4).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    dup_clusters = np.flatnonzero(counts > 1)
    assert dup_clusters.size > 0
    for cid in dup_clusters[:25]:
        members = np.flatnonzero(inv == cid)
        ref_idx = refined.indices[members[0]]
        ref_w = refined.weights[members[0]]
        for m in members[1:]:
            assert np.array_equal(refined.indices[m], ref_idx)
            assert np.allclose(refined.weights[m], ref_w, atol=1e-7)

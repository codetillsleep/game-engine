"""Tests for P3-23 cached feature re-solve, P3-24 weight mirror, and P3-25 versioning."""

from __future__ import annotations

import time

import numpy as np
import pytest
import trimesh

from rigcore import (
    H_CORE_TEMPLATE,
    RigVersionHistory,
    build_cached_mesh_features,
    build_template_hierarchy_rig,
    compute_classical_skin_weights,
    mirror_skin_weights,
    resolve_weights_from_cached_features,
    validate_rig,
)


def _build_50k_tri_humanoid_proxy() -> tuple[np.ndarray, np.ndarray]:
    # icosphere(subdivisions=6) = 81,920 faces (> 50k triangles); scale to humanoid arm+torso span
    sph = trimesh.creation.icosphere(subdivisions=6, radius=0.45)
    verts = np.asarray(sph.vertices, dtype=np.float32).copy()
    verts[:, 0] = verts[:, 0] * 2.0
    verts[:, 1] = verts[:, 1] * 1.95 + 0.90
    faces = np.asarray(sph.faces, dtype=np.int32)
    assert faces.shape[0] >= 50_000
    return verts, faces


def test_cached_feature_reweight_50k_triangles_under_30s() -> None:
    verts, faces = _build_50k_tri_humanoid_proxy()
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    rig_v1 = build_template_hierarchy_rig(heads, tails, template="H-Core")

    cached = build_cached_mesh_features(verts, faces)
    w_v1 = resolve_weights_from_cached_features(cached, rig_v1, max_influences=4)

    # Move upper_arm_L joint head/tail and measure cached re-solve time
    moved_bones = [b.model_copy() for b in rig_v1.bones]
    ua_l = next(b.id for b in moved_bones if b.name == "upper_arm_L")
    old_h = moved_bones[ua_l].head
    old_t = moved_bones[ua_l].tail
    moved_bones[ua_l] = moved_bones[ua_l].model_copy(
        update={
            "head": (old_h[0] + 0.08, old_h[1] + 0.06, old_h[2]),
            "tail": (old_t[0] + 0.08, old_t[1] + 0.06, old_t[2]),
        }
    )
    rig_v2 = rig_v1.model_copy(update={"bones": moved_bones})

    t0 = time.perf_counter()
    w_v2 = resolve_weights_from_cached_features(cached, rig_v2, max_influences=4)
    elapsed_s = time.perf_counter() - t0

    assert elapsed_s < 30.0, f"50k-tri cached re-solve took {elapsed_s:.2f}s (>= 30s)."
    w_v2.validate(len(rig_v2.bones))
    rep = validate_rig(rig_v2, skin_weights=w_v2, vertices=verts, faces=faces, export_mode=True)
    assert rep.passed is True, f"Validators failed: {rep.failed_codes}"
    assert not np.array_equal(w_v1.weights, w_v2.weights) or not np.array_equal(
        w_v1.indices, w_v2.indices
    )


def test_rig_version_history_diff_and_byte_identical_revert() -> None:
    box = trimesh.creation.box(extents=[0.4, 1.7, 0.25]).subdivide()
    box.apply_translation([0.0, 0.9, 0.0])
    verts = np.asarray(box.vertices, dtype=np.float32)
    faces = np.asarray(box.faces, dtype=np.int32)

    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    rig_v1 = build_template_hierarchy_rig(heads, tails, template="H-Core")
    w_v1 = compute_classical_skin_weights(verts, faces, rig_v1, max_influences=4)

    history = RigVersionHistory()
    snap1 = history.commit_version(rig_v1, w_v1, note="initial auto-rig")
    assert snap1.version_id == "v1"

    # Edit joint position, roll, and weights -> commit v2
    bones2 = [b.model_copy() for b in rig_v1.bones]
    idx = next(b.id for b in bones2 if b.name == "upper_arm_L")
    old_h = bones2[idx].head
    bones2[idx] = bones2[idx].model_copy(
        update={
            "head": (old_h[0] + 0.05, old_h[1], old_h[2]),
            "roll_deg": 22.5,
        }
    )
    rig_v2 = rig_v1.model_copy(update={"bones": bones2})
    w_v2 = compute_classical_skin_weights(verts, faces, rig_v2, max_influences=4)
    snap2 = history.commit_version(rig_v2, w_v2, note="adjusted arm + roll")

    # Apply a third edit -> commit v3
    bones3 = [b.model_copy() for b in rig_v2.bones]
    hand_idx = next(b.id for b in bones3 if b.name == "hand_L")
    bones3[hand_idx] = bones3[hand_idx].model_copy(update={"parent": "shoulder_L"})
    rig_v3 = rig_v2.model_copy(update={"bones": bones3})
    snap3 = history.commit_version(rig_v3, w_v2, note="reparented hand_L")

    diff12 = history.diff_versions(snap1.version_id, snap2.version_id)
    assert "upper_arm_L" in diff12.moved_bones
    assert diff12.moved_bones["upper_arm_L"] == pytest.approx(0.05, abs=1e-5)
    assert "upper_arm_L" in diff12.roll_changes_deg
    assert diff12.mean_weight_l1 > 0.0

    diff23 = history.diff_versions(snap2.version_id, snap3.version_id)
    assert "hand_L" in diff23.reparented_bones
    assert len(history.list_versions()) == 3

    reverted_rig, reverted_w, reverted_snap = history.revert_to_version("v1")
    assert reverted_snap.rig_json_bytes == snap1.rig_json_bytes
    assert reverted_snap.weights_npz_bytes == snap1.weights_npz_bytes
    assert reverted_snap.rig_sha256 == snap1.rig_sha256
    assert reverted_snap.weights_sha256 == snap1.weights_sha256
    assert reverted_rig.bones[idx].head == rig_v1.bones[idx].head
    assert np.allclose(reverted_w.weights, w_v1.weights, atol=1e-7)


def test_weight_tools_smooth_normalize_mirror_in_rigcore() -> None:
    box = trimesh.creation.box(extents=[0.5, 1.7, 0.25]).subdivide()
    box.apply_translation([0.0, 0.85, 0.0])
    verts = np.asarray(box.vertices, dtype=np.float32)

    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    rig = build_template_hierarchy_rig(heads, tails, template="H-Core")
    name_to_id = {b.name: b.id for b in rig.bones}

    from rigcore.schema import SparseSkinWeights

    # Set all left-side (x > 0.05) vertices strongly to upper_arm_L, right-side to hips (wrong)
    idx_arr = np.zeros((verts.shape[0], 2), dtype=np.int32)
    w_arr = np.zeros((verts.shape[0], 2), dtype=np.float32)
    idx_arr[:, 0] = np.where(verts[:, 0] > 0.05, name_to_id["upper_arm_L"], name_to_id["hips"])
    idx_arr[:, 1] = name_to_id["spine"]
    w_arr[:, 0] = 0.8
    w_arr[:, 1] = 0.2
    raw = SparseSkinWeights(indices=idx_arr, weights=w_arr)

    mirrored = mirror_skin_weights(raw, verts, rig, direction="L_to_R")
    mirrored.validate(len(rig.bones))
    right_mask = verts[:, 0] < -0.05
    assert int(np.sum(right_mask)) > 0
    for vi in np.flatnonzero(right_mask):
        assert int(mirrored.indices[vi, 0]) == name_to_id["upper_arm_R"]

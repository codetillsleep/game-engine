"""Tests for ground-truth rig canonicalizer and unmappable rejection gates (P3-02)."""

from __future__ import annotations

import numpy as np

from rigcore import (
    H_CORE_TEMPLATE,
    H_FULL_TEMPLATE,
    RejectionCode,
    RigTemplate,
    SourceRig,
    canonical_to_target,
    canonicalize_ground_truth_rig,
    canonicalize_rig_batch,
)
from rigcore.retarget import RetargetTarget


def _build_source_from_template(
    asset_id: str,
    tmpl: RigTemplate,
    *,
    target: RetargetTarget = "canonical",
    drop_bones: set[str] | None = None,
    extra_bones: list[tuple[str, str, tuple[float, float, float]]] | None = None,
) -> SourceRig:
    """Create a realistic synthetic SourceRig mapped to a given engine naming scheme."""
    drop = drop_bones or set()
    specs_by_name = tmpl.spec_map()
    kept_specs = [
        spec
        for spec in tmpl.specs
        if spec.name not in drop and canonical_to_target(spec.name, target) is not None
    ]
    kept_set = {s.name for s in kept_specs}

    bone_names: list[str] = []
    parents: list[int] = []
    matrices: list[np.ndarray] = []
    name_to_src_idx: dict[str, int] = {}

    for spec in kept_specs:
        raw = canonical_to_target(spec.name, target)
        assert raw is not None
        idx = len(bone_names)
        name_to_src_idx[spec.name] = idx
        bone_names.append(raw)

        # Nearest kept ancestor if direct parent was dropped (e.g. shoulder/upper_chest omitted)
        curr_p = spec.parent
        while curr_p is not None and curr_p not in kept_set:
            curr_p = specs_by_name[curr_p].parent
        parents.append(name_to_src_idx[curr_p] if curr_p is not None else -1)

        mat = np.eye(4, dtype=np.float32)
        mat[:3, 3] = np.asarray(spec.default_head, dtype=np.float32)
        matrices.append(mat)

    for extra_name, parent_canon, head_xyz in extra_bones or []:
        bone_names.append(extra_name)
        parents.append(name_to_src_idx[parent_canon])
        mat = np.eye(4, dtype=np.float32)
        mat[:3, 3] = np.asarray(head_xyz, dtype=np.float32)
        matrices.append(mat)

    return SourceRig(
        asset_id=asset_id,
        bone_names=bone_names,
        bone_parents=np.asarray(parents, dtype=np.int32),
        rest_matrices=np.stack(matrices, axis=0),
        input_sha256="c" * 64,
    )


def test_canonicalizes_mixamo_unity_rigify_and_unreal_onto_templates() -> None:
    for conv in ("mixamo", "unity", "unreal"):
        src = _build_source_from_template(f"asset_{conv}", H_CORE_TEMPLATE, target=conv)
        res = canonicalize_ground_truth_rig(src, template="H-Core")
        assert res.accepted is True, f"{conv} rejected: {res.rejection_code} {res.rejection_reason}"
        assert res.rig is not None
        assert res.rig.template == "H-Core"
        assert len(res.rig.bones) == 24
        if conv in ("mixamo", "unreal"):
            assert "eye_L" in res.synthesized_bones
            assert "eye_R" in res.synthesized_bones

    # Rigify full 63-bone skeleton canonicalizes cleanly onto H-Full
    full_src = _build_source_from_template("rigify_full", H_FULL_TEMPLATE, target="rigify")
    full_res = canonicalize_ground_truth_rig(full_src, template="H-Full")
    assert full_res.accepted is True
    assert full_res.rig is not None
    assert full_res.rig.template == "H-Full"
    assert len(full_res.rig.bones) == 63
    assert full_res.synthesized_bones == []


def test_canonicalize_rolls_up_unmapped_accessory_weights_and_synthesizes_optional_bones() -> None:
    src = _build_source_from_template(
        "mixamo_with_hair_sword",
        H_CORE_TEMPLATE,
        target="mixamo",
        drop_bones={"shoulder_L", "shoulder_R", "upper_chest", "toe_L", "toe_R"},
        extra_bones=[
            ("ponytail_01", "head", (0.0, 1.60, -0.10)),
            ("belt_pouch", "hips", (0.14, 0.96, 0.05)),
        ],
    )
    head_src_idx = src.bone_names.index("mixamorig:Head")
    ponytail_idx = src.bone_names.index("ponytail_01")
    pouch_idx = src.bone_names.index("belt_pouch")

    skin_idx = np.array(
        [
            [ponytail_idx, head_src_idx],
            [pouch_idx, 0],
        ],
        dtype=np.int32,
    )
    skin_w = np.array([[0.7, 0.3], [1.0, 0.0]], dtype=np.float32)
    src_skinned = SourceRig(
        asset_id=src.asset_id,
        bone_names=src.bone_names,
        bone_parents=src.bone_parents,
        rest_matrices=src.rest_matrices,
        skin_idx=skin_idx,
        skin_w=skin_w,
        input_sha256=src.input_sha256,
    )

    res = canonicalize_ground_truth_rig(src_skinned, template="H-Core")
    assert res.accepted is True
    assert res.rig is not None
    assert res.skin_weights is not None
    assert res.unmapped_rolled_up["ponytail_01"] == "head"
    assert res.unmapped_rolled_up["belt_pouch"] == "hips"
    assert set(["upper_chest", "shoulder_L", "shoulder_R", "toe_L", "toe_R"]).issubset(
        set(res.synthesized_bones)
    )

    canon_ids = {b.name: b.id for b in res.rig.bones}
    # Vertex 0 aggregated ponytail_01 (0.7 -> head) + head (0.3) = 1.0 on head!
    assert int(res.skin_weights.indices[0, 0]) == canon_ids["head"]
    assert float(res.skin_weights.weights[0, 0]) == 1.0
    # Vertex 1 rolled belt_pouch into hips (id=0)
    assert int(res.skin_weights.indices[1, 0]) == canon_ids["hips"]


def test_canonicalizer_fallback_h_full_to_h_core_when_fingers_absent() -> None:
    core_only = _build_source_from_template("no_fingers", H_CORE_TEMPLATE, target="unity")
    rejected = canonicalize_ground_truth_rig(
        core_only, template="H-Full", allow_template_fallback=False
    )
    assert rejected.accepted is False
    assert rejected.rejection_code == RejectionCode.UNMAPPABLE_NAMING

    fallback_ok = canonicalize_ground_truth_rig(
        core_only, template="H-Full", allow_template_fallback=True
    )
    assert fallback_ok.accepted is True
    assert fallback_ok.rig is not None
    assert fallback_ok.rig.template == "H-Core"


def test_canonicalizer_rejects_unmappable_invalid_and_broken_assets() -> None:
    # 1. Empty skeleton
    empty = SourceRig(
        asset_id="empty",
        bone_names=[],
        bone_parents=np.zeros((0,), dtype=np.int32),
        rest_matrices=np.zeros((0, 4, 4), dtype=np.float32),
    )
    assert canonicalize_ground_truth_rig(empty).rejection_code == RejectionCode.EMPTY_SKELETON

    # 2. Cyclic hierarchy
    valid = _build_source_from_template("valid", H_CORE_TEMPLATE, target="canonical")
    cyc_parents = valid.bone_parents.copy()
    cyc_parents[1] = 2
    cyc_parents[2] = 1
    cyclic = SourceRig("cyc", valid.bone_names, cyc_parents, valid.rest_matrices)
    assert canonicalize_ground_truth_rig(cyclic).rejection_code == RejectionCode.CYCLIC_HIERARCHY

    # 3. Non-finite transforms
    bad_mat = valid.rest_matrices.copy()
    bad_mat[0, 0, 3] = np.nan
    nan_rig = SourceRig("nan", valid.bone_names, valid.bone_parents, bad_mat)
    assert canonicalize_ground_truth_rig(nan_rig).rejection_code == (
        RejectionCode.NON_FINITE_TRANSFORMS
    )

    # 4. Non-humanoid / prop skeleton
    prop = SourceRig(
        asset_id="chair_prop",
        bone_names=["seat_root", "leg_fl", "leg_fr", "backrest"],
        bone_parents=np.array([-1, 0, 0, 0], dtype=np.int32),
        rest_matrices=np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 4, axis=0),
    )
    assert canonicalize_ground_truth_rig(prop).rejection_code == RejectionCode.UNMAPPABLE_NAMING

    # 5. Conflicting duplicate canonical bones on unrelated branches
    dup_names = [*valid.bone_names, "LeftHandExtra"]
    # Wait: make an exact second hand_L parented under hips
    dup_names[-1] = "DEF-hand.L"
    dup_parents = np.append(valid.bone_parents, np.int32(0))
    dup_mats = np.concatenate([valid.rest_matrices, valid.rest_matrices[0:1]], axis=0)
    dup_rig = SourceRig("dup_hand", dup_names, dup_parents, dup_mats)
    assert canonicalize_ground_truth_rig(dup_rig).rejection_code == (
        RejectionCode.DUPLICATE_CANONICAL_CONFLICT
    )

    # 6. Inconsistent hierarchy (hand_L parented directly to upper_leg_R)
    bad_hier_parents = valid.bone_parents.copy()
    hand_l_idx = valid.bone_names.index("hand_L")
    leg_r_idx = valid.bone_names.index("upper_leg_R")
    bad_hier_parents[hand_l_idx] = leg_r_idx
    bad_hier = SourceRig("bad_hier", valid.bone_names, bad_hier_parents, valid.rest_matrices)
    assert canonicalize_ground_truth_rig(bad_hier).rejection_code == (
        RejectionCode.INCONSISTENT_HIERARCHY
    )

    # 7. Swapped Left/Right arms
    swapped_mats = valid.rest_matrices.copy()
    ua_l = valid.bone_names.index("upper_arm_L")
    ua_r = valid.bone_names.index("upper_arm_R")
    swapped_mats[ua_l], swapped_mats[ua_r] = (
        valid.rest_matrices[ua_r].copy(),
        valid.rest_matrices[ua_l].copy(),
    )
    swapped = SourceRig("swapped", valid.bone_names, valid.bone_parents, swapped_mats)
    assert canonicalize_ground_truth_rig(swapped).rejection_code == (
        RejectionCode.ASYMMETRIC_OR_BROKEN_SIDEDNESS
    )

    # 8. Zero-length leaf or limb bone (hand_L coincident with lower_arm_L)
    zero_mats = valid.rest_matrices.copy()
    la_l = valid.bone_names.index("lower_arm_L")
    zero_mats[la_l, :3, 3] = zero_mats[ua_l, :3, 3]
    zero_rig = SourceRig("zero_limb", valid.bone_names, valid.bone_parents, zero_mats)
    assert canonicalize_ground_truth_rig(zero_rig).rejection_code == (
        RejectionCode.INVALID_BONE_LENGTHS
    )

    # 9. Invalid unweighted skin vertex
    bad_skin = SourceRig(
        asset_id="bad_skin",
        bone_names=valid.bone_names,
        bone_parents=valid.bone_parents,
        rest_matrices=valid.rest_matrices,
        skin_idx=np.array([[0, 1], [0, 1]], dtype=np.int32),
        skin_w=np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    assert canonicalize_ground_truth_rig(bad_skin).rejection_code == (
        RejectionCode.INVALID_SKIN_WEIGHTS
    )

    # Batch helper aggregates accepted + rejected counts cleanly
    batch = canonicalize_rig_batch([valid, prop, empty])
    assert len(batch.accepted) == 1
    assert len(batch.rejected) == 2
    assert batch.rejection_counts[RejectionCode.UNMAPPABLE_NAMING] == 1
    assert batch.rejection_counts[RejectionCode.EMPTY_SKELETON] == 1

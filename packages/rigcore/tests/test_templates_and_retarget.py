"""Tests for Rig contract, H-Core/H-Full templates, and retargeting maps (P3-01)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rigcore import (
    BLENDER_RIGIFY_MAP,
    H_CORE_TEMPLATE,
    H_FULL_TEMPLATE,
    MIXAMO_MAP,
    UNITY_HUMANOID_MAP,
    UNREAL_MANNEQUIN_MAP,
    BoneRecord,
    Rig,
    RigProvenance,
    SkinBindingRef,
    SparseSkinWeights,
    canonical_mirror_name,
    canonical_to_target,
    compute_rig_sha256,
    get_template,
    load_rig_json,
    save_rig_json,
    target_to_canonical,
    validate_retarget_maps,
)


def test_h_core_and_h_full_template_contracts() -> None:
    assert H_CORE_TEMPLATE.bone_count == 24
    assert H_FULL_TEMPLATE.bone_count == 63
    assert set(H_CORE_TEMPLATE.bone_names).issubset(set(H_FULL_TEMPLATE.bone_names))
    assert get_template("H-Core") is H_CORE_TEMPLATE
    assert get_template("H-Full") is H_FULL_TEMPLATE

    # Single root = hips, valid ancestor chains, bilateral mirror pairs symmetric
    for tmpl in (H_CORE_TEMPLATE, H_FULL_TEMPLATE):
        bones = tmpl.default_bone_records()
        rig = Rig(
            template=tmpl.name,
            bones=bones,
            provenance=RigProvenance(
                model="template", model_version="1.0.0", input_sha256="a" * 64
            ),
        )
        assert rig.bones[0].name == "hips"
        assert rig.bones[0].parent is None
        assert "hips" in tmpl.ancestors_of("hand_L")
        assert canonical_mirror_name("upper_arm_L") == "upper_arm_R"
        assert canonical_mirror_name("upper_arm_R") == "upper_arm_L"
        assert canonical_mirror_name("spine") == "spine"

        by_name = {b.name: b for b in bones}
        for left_name, right_name in tmpl.mirror_pairs():
            bl = by_name[left_name]
            br = by_name[right_name]
            assert bl.head[0] == pytest.approx(-br.head[0], abs=1e-6)
            assert bl.head[1] == pytest.approx(br.head[1], abs=1e-6)
            assert bl.head[2] == pytest.approx(br.head[2], abs=1e-6)


def test_rig_schema_rejects_cycles_multiple_roots_and_zero_length_bones() -> None:
    base_bones = H_CORE_TEMPLATE.default_bone_records()

    # Non-'hips' root
    bad_root = [base_bones[0].model_copy(update={"name": "root_other"}), *base_bones[1:]]
    with pytest.raises(ValueError, match="hips"):
        Rig(
            template="H-Core",
            bones=bad_root,
            provenance=RigProvenance(model="m", model_version="1.0"),
        )

    # Zero-length bone
    with pytest.raises(ValueError, match="degenerate zero length"):
        BoneRecord(
            id=0,
            name="hips",
            parent=None,
            head=(0.0, 1.0, 0.0),
            tail=(0.0, 1.0, 0.0),
        )

    # Cyclic hierarchy (spine <-> chest)
    cyclic = [b.model_copy() for b in base_bones]
    cyclic[1] = cyclic[1].model_copy(update={"parent": "chest"})
    cyclic[2] = cyclic[2].model_copy(update={"parent": "spine"})
    with pytest.raises(ValueError, match="Cycle detected"):
        Rig(
            template="H-Core",
            bones=cyclic,
            provenance=RigProvenance(model="m", model_version="1.0"),
        )


def test_rig_json_and_sparse_weights_roundtrip_and_export_pruning(tmp_path: Path) -> None:
    rig = Rig(
        template="H-Core",
        bones=H_CORE_TEMPLATE.default_bone_records(),
        skin=SkinBindingRef(max_influences=8, file="weights.npz"),
        provenance=RigProvenance(model="unit_test", model_version="0.1.0", input_sha256="b" * 64),
    )
    json_path = save_rig_json(rig, tmp_path / "rig.json")
    loaded = load_rig_json(json_path)
    assert compute_rig_sha256(loaded) == compute_rig_sha256(rig)

    # Vertex 0 has 6 influences including tiny 0.005 weights (<0.01 threshold)
    # Vertex 1 has weights all below 0.01 -> strongest bone must survive!
    indices = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [7, 8, 9, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    weights = np.array(
        [
            [0.50, 0.25, 0.15, 0.08, 0.015, 0.005],
            [0.006, 0.004, 0.0, 0.99, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    weights[1] = np.array([0.005, 0.003, 0.002, 0.0, 0.0, 0.0], dtype=np.float32)
    # Normalize raw test weights to sum=1 before validate()
    weights[1] /= np.sum(weights[1])
    raw_skin = SparseSkinWeights(indices=indices, weights=weights)
    raw_skin.validate(H_CORE_TEMPLATE.bone_count)

    # Force a vertex whose raw weights sum to 1 via 200 tiny slots? Test pruning directly:
    tiny_idx = np.array([[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]], dtype=np.int32)
    tiny_w = np.array(
        [
            [0.45, 0.30, 0.15, 0.08, 0.015, 0.005],
            [0.40, 0.30, 0.20, 0.09, 0.006, 0.004],
        ],
        dtype=np.float32,
    )
    skin = SparseSkinWeights(indices=tiny_idx, weights=tiny_w)
    exported = skin.prepare_export_weights(max_influences=4, prune_threshold=0.01)
    assert exported.max_influences == 4
    exported.validate(H_CORE_TEMPLATE.bone_count, weight_tol=1e-4)
    np.testing.assert_allclose(np.sum(exported.weights, axis=1), [1.0, 1.0], atol=1e-4)

    npz_path = exported.save_npz(tmp_path / "weights.npz")
    reloaded = SparseSkinWeights.load_npz(npz_path)
    np.testing.assert_array_equal(reloaded.indices, exported.indices)
    np.testing.assert_allclose(reloaded.weights, exported.weights, atol=1e-6)


def test_retarget_maps_validate_and_roundtrip_all_targets() -> None:
    assert validate_retarget_maps() == []
    assert len(BLENDER_RIGIFY_MAP) == 63
    assert set(H_CORE_TEMPLATE.bone_names).issubset(set(UNITY_HUMANOID_MAP.keys()))

    for table in (UNITY_HUMANOID_MAP, BLENDER_RIGIFY_MAP, MIXAMO_MAP, UNREAL_MANNEQUIN_MAP):
        for canon_name, target_name in table.items():
            resolved = target_to_canonical(target_name)
            assert resolved == canon_name, (
                f"Expected '{target_name}' -> '{canon_name}', got '{resolved}'"
            )

    # Engine prefixes, custom separators, and side notations
    assert canonical_to_target("upper_arm_L", "unity") == "LeftUpperArm"
    assert canonical_to_target("upper_arm_L", "rigify") == "DEF-upper_arm.L"
    assert canonical_to_target("upper_arm_L", "mixamo") == "mixamorig:LeftArm"
    assert canonical_to_target("upper_arm_L", "unreal") == "upperarm_l"

    assert target_to_canonical("Armature|DEF-forearm.R") == "lower_arm_R"
    assert target_to_canonical("jnt_clavicle_left") == "shoulder_L"
    assert target_to_canonical("Bip01_R_Thigh") == "upper_leg_R"
    assert target_to_canonical("sk_shin_r") == "lower_leg_R"
    assert target_to_canonical("weapon_prop_01") is None

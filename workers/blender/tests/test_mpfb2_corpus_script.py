"""Unit tests for pure-Python helpers in Blender MPFB2 corpus generator (P3-30)."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "v1" / "generate_mpfb2_corpus.py"
)
_SPEC = importlib.util.spec_from_file_location("generate_mpfb2_corpus", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_sample_macro_profile_is_deterministic_and_bounded() -> None:
    p1 = _MOD.sample_macro_profile(random.Random(42))  # noqa: S311
    p2 = _MOD.sample_macro_profile(random.Random(42))  # noqa: S311
    p3 = _MOD.sample_macro_profile(random.Random(99))  # noqa: S311

    assert p1 == p2
    assert p1 != p3
    expected_keys = {
        "gender",
        "age",
        "muscle",
        "weight",
        "height",
        "proportions",
        "african",
        "asian",
        "caucasian",
    }
    assert set(p1.keys()) == expected_keys
    for val in p1.values():
        assert 0.0 <= val <= 1.0
    assert abs((p1["african"] + p1["asian"] + p1["caucasian"]) - 1.0) <= 1e-2


def test_sample_rest_pose_angles_and_bone_role_matching() -> None:
    rng = random.Random(7)  # noqa: S311
    for pose in _MOD.POSE_MODES:
        angles = _MOD.sample_rest_pose_angles(pose, rng)
        assert set(angles.keys()) == {
            "upper_arm_l",
            "upper_arm_r",
            "lower_arm_l",
            "lower_arm_r",
            "upper_leg_l",
            "upper_leg_r",
        }

    t_angles = _MOD.sample_rest_pose_angles("t_pose", random.Random(1))  # noqa: S311
    assert t_angles["upper_arm_l"][1] < -30.0
    assert t_angles["upper_arm_r"][1] > 30.0

    relaxed_angles = _MOD.sample_rest_pose_angles("relaxed", random.Random(1))  # noqa: S311
    assert 10.0 < relaxed_angles["upper_arm_l"][1] < 25.0
    assert -25.0 < relaxed_angles["upper_arm_r"][1] < -10.0

    assert _MOD._match_pose_bone_role("upperarm_l") == "upper_arm_l"
    assert _MOD._match_pose_bone_role("lowerarm_r") == "lower_arm_r"
    assert _MOD._match_pose_bone_role("thigh_l") == "upper_leg_l"
    assert _MOD._match_pose_bone_role("mixamorig:LeftArm") == "upper_arm_l"
    assert _MOD._match_pose_bone_role("mixamorig:LeftForeArm") == "lower_arm_l"
    assert _MOD._match_pose_bone_role("upperarm_twist_l") is None


def test_manifest_record_and_deduped_writer(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        _MOD.build_manifest_record(
            0,
            "mpfb2/mpfb2_0000_a_pose_native.glb",
            pose_name="a_pose_native",
            rig_type="game_engine",
        ),
        _MOD.build_manifest_record(
            1,
            "mpfb2/mpfb2_0001_t_pose.glb",
            pose_name="t_pose",
            rig_type="game_engine",
        ),
        _MOD.build_manifest_record(
            0,
            "mpfb2/mpfb2_0000_a_pose_native.glb",
            pose_name="a_pose_native",
            rig_type="game_engine",
        ),
    ]
    count = _MOD.write_manifest_deduped(manifest, rows)
    assert count == 2
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    parsed0 = json.loads(lines[0])
    assert parsed0["source_dataset"] == "MakeHuman / MPFB2 Generated Characters"
    assert parsed0["license_id"] == "CC0-1.0"
    assert parsed0["source_units"] == "meters"
    assert parsed0["source_up"] == "+Y"
    assert parsed0["artist_id"] == "mpfb2_archetype_00"

    parsed20 = _MOD.build_manifest_record(
        20, "mpfb2/mpfb2_0020_t_pose.glb", pose_name="t_pose", rig_type="game_engine"
    )
    assert parsed20["artist_id"] == "mpfb2_archetype_00"


def test_parse_cli_args_handles_blender_double_dash() -> None:
    args = _MOD.parse_cli_args(
        [
            "--background",
            "--python",
            "script.py",
            "--",
            "--output-dir",
            "custom/dir",
            "--count",
            "250",
            "--seed",
            "123",
            "--rig-type",
            "mixamo",
            "--overwrite",
        ]
    )
    assert args.output_dir == Path("custom/dir")
    assert args.count == 250
    assert args.seed == 123
    assert args.rig_type == "mixamo"
    assert args.overwrite is True

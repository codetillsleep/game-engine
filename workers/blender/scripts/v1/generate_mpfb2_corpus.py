"""Headless Blender + MPFB2 generator for CC0-1.0 rigged humanoids (P3-30, GPL).

Generates diverse realistic humans (gender, age, build, height, proportions,
ethnicity, and T/A/relaxed rest poses), exports skinned .glb characters, and writes
manifest.jsonl compatible with ``ml.dataset.rig_corpus``.

Usage (Blender 4.2+ LTS):
  blender --background --python workers/blender/scripts/v1/generate_mpfb2_corpus.py -- \\
    --output-dir data/real_rig_corpus --count 120 --seed 42
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

POSE_MODES: tuple[str, ...] = ("a_pose_native", "t_pose", "a_pose_wide", "relaxed")
APPROVED_DATASET = "MakeHuman / MPFB2 Generated Characters"
APPROVED_LICENSE = "CC0-1.0"
APPROVED_LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"


def sample_macro_profile(rng: random.Random) -> dict[str, float]:
    """Sample diverse realistic MakeHuman/MPFB2 macro sliders in [0, 1]."""
    eth = [rng.random() + 0.05, rng.random() + 0.05, rng.random() + 0.05]
    eth_sum = sum(eth)
    return {
        "gender": round(rng.uniform(0.0, 1.0), 4),
        "age": round(rng.uniform(0.35, 0.80), 4),
        "muscle": round(rng.uniform(0.15, 0.85), 4),
        "weight": round(rng.uniform(0.15, 0.85), 4),
        "height": round(rng.uniform(0.20, 0.85), 4),
        "proportions": round(rng.uniform(0.25, 0.75), 4),
        "african": round(eth[0] / eth_sum, 4),
        "asian": round(eth[1] / eth_sum, 4),
        "caucasian": round(eth[2] / eth_sum, 4),
    }


def sample_rest_pose_angles(
    pose_name: str,
    rng: random.Random,
) -> dict[str, tuple[float, float, float]]:
    """Sample armature-space XYZ deltas (degrees) relative to MPFB2's ~45-deg native A-pose."""
    jitter_a = rng.uniform(-3.0, 3.0)
    jitter_b = rng.uniform(-2.0, 2.0)

    if pose_name == "a_pose_native":
        return {
            "upper_arm_l": (0.0, jitter_a, 0.0),
            "upper_arm_r": (0.0, -jitter_a, 0.0),
            "lower_arm_l": (0.0, 0.0, 0.0),
            "lower_arm_r": (0.0, 0.0, 0.0),
            "upper_leg_l": (0.0, 0.0, 0.0),
            "upper_leg_r": (0.0, 0.0, 0.0),
        }
    if pose_name == "t_pose":
        # MPFB2 starts ~45 deg down: negative Y tilts +X left arm up toward +Z, +Y tilts -X up.
        raise_arm = rng.uniform(38.0, 44.0)
        leg_in = rng.uniform(-2.0, 2.0)
        return {
            "upper_arm_l": (0.0, -raise_arm, 0.0),
            "upper_arm_r": (0.0, raise_arm, 0.0),
            "lower_arm_l": (0.0, -3.0 + jitter_b, 0.0),
            "lower_arm_r": (0.0, 3.0 - jitter_b, 0.0),
            "upper_leg_l": (0.0, leg_in, 0.0),
            "upper_leg_r": (0.0, -leg_in, 0.0),
        }
    if pose_name == "a_pose_wide":
        raise_arm = rng.uniform(16.0, 22.0)
        leg_out = 3.0 + jitter_b
        return {
            "upper_arm_l": (0.0, -raise_arm, 0.0),
            "upper_arm_r": (0.0, raise_arm, 0.0),
            "lower_arm_l": (0.0, -2.0 + jitter_b, 0.0),
            "lower_arm_r": (0.0, 2.0 - jitter_b, 0.0),
            "upper_leg_l": (0.0, -leg_out, 0.0),
            "upper_leg_r": (0.0, leg_out, 0.0),
        }
    # relaxed: ~60-65 deg down without clipping into hips
    drop_arm = rng.uniform(14.0, 20.0)
    return {
        "upper_arm_l": (4.0, drop_arm, 0.0),
        "upper_arm_r": (4.0, -drop_arm, 0.0),
        "lower_arm_l": (-4.0, 4.0 + jitter_b, 0.0),
        "lower_arm_r": (-4.0, -(4.0 + jitter_b), 0.0),
        "upper_leg_l": (0.0, 1.5 + jitter_b, 0.0),
        "upper_leg_r": (0.0, -(1.5 + jitter_b), 0.0),
    }


def build_manifest_record(
    idx: int,
    rel_glb_path: str,
    *,
    pose_name: str,
    rig_type: str,
    archetype_count: int = 20,
) -> dict[str, Any]:
    """Build one manifest.jsonl row compliant with ml.dataset.rig_corpus."""
    return {
        "item_id": f"mpfb2_{idx:04d}",
        "path": rel_glb_path.replace("\\", "/"),
        "source_dataset": APPROVED_DATASET,
        "source_asset_id": f"mpfb2_body_{idx:04d}",
        "artist_id": f"mpfb2_archetype_{idx % max(archetype_count, 1):02d}",
        "license_id": APPROVED_LICENSE,
        "license_url": APPROVED_LICENSE_URL,
        "slice_tag": f"realistic_{pose_name}_{rig_type}",
        "source_units": "meters",
        "source_up": "+Y",
    }


def write_manifest_deduped(manifest_path: Path, records: list[dict[str, Any]]) -> int:
    """Merge records into manifest.jsonl, deduplicating by item_id."""
    by_id: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        for raw in manifest_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            key = str(row.get("item_id") or row.get("path") or "")
            if key:
                by_id[key] = row

    for row in records:
        key = str(row["item_id"])
        by_id[key] = row

    ordered = [by_id[k] for k in sorted(by_id)]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in ordered) + ("\n" if ordered else ""),
        encoding="utf-8",
    )
    return len(ordered)


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments passed after Blender's `--` delimiter (or raw argv)."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if "--" in tokens:
        tokens = tokens[tokens.index("--") + 1 :]

    parser = argparse.ArgumentParser(
        description="Generate CC0-1.0 realistic rigged humanoids with Blender + MPFB2.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/real_rig_corpus"))
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rig-type", type=str, default="game_engine")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(tokens)


def _dynamic_import_mpfb(module_suffix: str, symbol: str) -> Any:
    """Locate MPFB2 service symbols across legacy addons and Blender 4.2+ extensions."""
    for mod_name in list(sys.modules):
        if mod_name == module_suffix or mod_name.endswith(module_suffix):
            mod = importlib.import_module(mod_name)
            if hasattr(mod, symbol):
                return getattr(mod, symbol)

    import addon_utils  # type: ignore[import-not-found]

    for mod in addon_utils.modules():
        name = getattr(mod, "__name__", "")
        if name == "mpfb" or name.endswith(".mpfb"):
            addon_utils.enable(name, default_set=False, persistent=False)
            break

    for mod_name in list(sys.modules):
        if mod_name == module_suffix or mod_name.endswith(module_suffix):
            mod = importlib.import_module(mod_name)
            if hasattr(mod, symbol):
                return getattr(mod, symbol)

    raise RuntimeError(
        "MPFB2 extension is not installed/enabled in Blender. Install it via:\n"
        "  .\\scripts\\generate_mpfb2_corpus.ps1 -InstallMpfb\n"
        "or inside Blender UI: Edit -> Preferences -> Get Extensions -> search 'MPFB' -> Install."
    )


def _clear_blender_scene(bpy: Any) -> None:
    """Remove all objects and orphaned datablocks without resetting enabled extensions."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.actions,
    ):
        for datablock in list(collection):
            if datablock.users == 0:
                collection.remove(datablock)


def _match_pose_bone_role(bone_name: str) -> str | None:
    low = bone_name.rsplit(":", 1)[-1].lower()
    if any(tok in low for tok in ("twist", "roll", "cloth", "breast", "eye", "jaw")):
        return None
    is_left = (
        low.endswith(("_l", ".l", "-l"))
        or low.startswith(("left", "l_"))
        or "_l_" in low
    )
    is_right = (
        low.endswith(("_r", ".r", "-r"))
        or low.startswith(("right", "r_"))
        or "_r_" in low
    )
    if not is_left and not is_right:
        return None
    side = "l" if is_left else "r"

    if any(k in low for k in ("lowerarm", "lower_arm", "forearm")):
        return f"lower_arm_{side}"
    if any(k in low for k in ("upperarm", "upper_arm")) or low in (
        "leftarm",
        "rightarm",
        "arm_l",
        "arm_r",
    ):
        return f"upper_arm_{side}"
    if any(k in low for k in ("thigh", "upperleg", "upper_leg", "upleg")):
        return f"upper_leg_{side}"
    return None


def _bake_and_remove_shape_keys(bpy: Any, basemesh: Any) -> None:
    """Bake active MPFB2 shape keys into mesh vertices so skin + modifiers match 1:1."""
    if basemesh.data.shape_keys is None:
        return

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    bpy.context.view_layer.objects.active = basemesh

    try:
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
        return
    except (TypeError, RuntimeError):
        pass

    mix_key = basemesh.shape_key_add(name="__mpfb2_baked_mix__", from_mix=True)
    for kb in list(basemesh.data.shape_keys.key_blocks):
        if kb.name != mix_key.name:
            basemesh.shape_key_remove(kb)
    basemesh.shape_key_remove(mix_key)


def _apply_and_bake_rest_pose(
    bpy: Any,
    basemesh: Any,
    rig: Any,
    pose_angles: dict[str, tuple[float, float, float]],
) -> None:
    """Rotate pose bones cleanly in armature space, bake mesh, and reset bind pose."""
    from mathutils import Euler  # type: ignore[import-not-found]

    _bake_and_remove_shape_keys(bpy, basemesh)

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    for pbone in rig.pose.bones:
        role = _match_pose_bone_role(pbone.name)
        if role is None or role not in pose_angles:
            continue
        rx, ry, rz = pose_angles[role]
        r_arm = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_matrix()
        r_rest = pbone.bone.matrix_local.to_3x3()
        r_basis = r_rest.inverted() @ r_arm @ r_rest
        pbone.rotation_mode = "QUATERNION"
        pbone.rotation_quaternion = r_basis.to_quaternion()
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake current pose onto mesh vertices, apply pose as armature rest pose, re-attach Armature
    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    bpy.context.view_layer.objects.active = basemesh
    arm_mods = [m for m in basemesh.modifiers if m.type == "ARMATURE"]
    for mod in arm_mods:
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    new_mod = basemesh.modifiers.new(name="Armature", type="ARMATURE")
    new_mod.object = rig


def _add_rig_with_fallback(
    human_service: Any,
    basemesh: Any,
    preferred_rig: str,
) -> tuple[Any, str]:
    candidates = [preferred_rig]
    for fallback in ("game_engine", "mixamo", "default", "cmu"):
        if fallback not in candidates:
            candidates.append(fallback)
    last_err: Exception | None = None
    for rig_name in candidates:
        try:
            rig = human_service.add_builtin_rig(basemesh, rig_name)
            if rig is not None:
                return rig, rig_name
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to attach MPFB2 builtin rig ({candidates}): {last_err}")


def generate_corpus_in_blender(args: argparse.Namespace) -> None:
    """Run inside Blender headless mode to emit skinned GLBs and manifest.jsonl."""
    import bpy  # type: ignore[import-not-found]

    human_service = _dynamic_import_mpfb("mpfb.services.humanservice", "HumanService")
    target_service = _dynamic_import_mpfb("mpfb.services.targetservice", "TargetService")

    out_dir = args.output_dir.resolve()
    mesh_dir = out_dir / "mpfb2"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    rng = random.Random(int(args.seed))  # noqa: S311 - deterministic corpus sampling
    emitted_records: list[dict[str, Any]] = []
    used_rig_type = str(args.rig_type)

    try:
        for idx in range(int(args.count)):
            pose_name = POSE_MODES[idx % len(POSE_MODES)]
            macro_sample = sample_macro_profile(rng)
            pose_angles = sample_rest_pose_angles(pose_name, rng)

            rel_path = f"mpfb2/mpfb2_{idx:04d}_{pose_name}.glb"
            abs_glb = out_dir / rel_path
            if abs_glb.exists() and not args.overwrite:
                emitted_records.append(
                    build_manifest_record(
                        idx, rel_path, pose_name=pose_name, rig_type=used_rig_type
                    )
                )
                continue

            _clear_blender_scene(bpy)
            macro = dict(target_service.get_default_macro_info_dict())
            for key, val in macro_sample.items():
                if key in macro:
                    macro[key] = val

            basemesh = human_service.create_human(
                scale=0.1,
                feet_on_ground=True,
                macro_detail_dict=macro,
            )
            rig, used_rig_type = _add_rig_with_fallback(
                human_service, basemesh, str(args.rig_type)
            )
            _bake_and_remove_shape_keys(bpy, basemesh)

            if pose_name != "a_pose_native":
                _apply_and_bake_rest_pose(bpy, basemesh, rig, pose_angles)

            bpy.ops.object.select_all(action="DESELECT")
            basemesh.select_set(True)
            rig.select_set(True)
            bpy.context.view_layer.objects.active = rig

            bpy.ops.export_scene.gltf(
                filepath=str(abs_glb),
                export_format="GLB",
                use_selection=True,
                export_skins=True,
                export_yup=True,
                export_apply=False,
            )
            emitted_records.append(
                build_manifest_record(idx, rel_path, pose_name=pose_name, rig_type=used_rig_type)
            )
            print(f"[{idx + 1}/{args.count}] Exported {rel_path} (rig={used_rig_type})")
            if len(emitted_records) % 10 == 0:
                write_manifest_deduped(manifest_path, emitted_records)
    finally:
        total = write_manifest_deduped(manifest_path, emitted_records)
        print(
            f"Done: {len(emitted_records)} generated/verified, {total} total in {manifest_path}"
        )


def main() -> None:
    args = parse_cli_args()
    generate_corpus_in_blender(args)


if __name__ == "__main__":
    main()

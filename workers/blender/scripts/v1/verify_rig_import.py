"""Headless Blender script (v1) verifying imported GLB/FBX armature axes & skin weights (P3-11).

Usage:
  blender --background --factory-startup --python verify_rig_import.py -- \
    <input_rigged.(glb|fbx)> <output_report.json>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy


def main() -> None:
    if "--" not in sys.argv:
        raise RuntimeError("Expected '-- <input_rigged.(glb|fbx)> <output_report.json>'.")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) != 2:
        raise RuntimeError("Expected 2 arguments: <input_rigged> <output_report.json>.")

    input_path = Path(args[0]).resolve()
    report_path = Path(args[1]).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = input_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(input_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(input_path))
    else:
        raise RuntimeError(f"Unsupported rig import extension '{ext}'.")

    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if not armatures:
        raise RuntimeError("No armature object imported from rig file.")

    arm_obj = armatures[0]
    flipped_bones: list[str] = []
    hierarchy_errors: list[str] = []

    roots = [b.name for b in arm_obj.data.bones if b.parent is None]
    if len(roots) != 1:
        hierarchy_errors.append(f"Expected 1 root bone, found {roots}.")

    for bone in arm_obj.data.bones:
        det = float(bone.matrix_local.to_3x3().determinant())
        if det <= 0.0 or not math.isclose(det, 1.0, abs_tol=1e-3):
            flipped_bones.append(f"{bone.name} (det={det:.4f})")

    max_weight_sum_err = 0.0
    unweighted_verts = 0
    if meshes:
        mesh_obj = meshes[0]
        for vert in mesh_obj.data.vertices:
            total = sum(float(g.weight) for g in vert.groups)
            if total <= 1e-6:
                unweighted_verts += 1
            else:
                max_weight_sum_err = max(max_weight_sum_err, abs(total - 1.0))

    passed = (
        len(flipped_bones) == 0
        and len(hierarchy_errors) == 0
        and unweighted_verts == 0
        and max_weight_sum_err <= 1e-3
    )
    report: dict[str, Any] = {
        "passed": passed,
        "bone_count": len(arm_obj.data.bones),
        "roots": roots,
        "flipped_bones": flipped_bones,
        "hierarchy_errors": hierarchy_errors,
        "unweighted_verts": unweighted_verts,
        "max_weight_sum_error": max_weight_sum_err,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise RuntimeError(f"Rig import verification failed: {report}")


if __name__ == "__main__":
    main()

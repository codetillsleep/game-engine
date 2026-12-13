"""Headless Blender script (v1) exporting a skinned GLB to binary FBX (P3-06, GPL).

Usage:
  blender --background --factory-startup --python export_rig_fbx.py -- \
    <input_skinned.glb> <output.fbx> [default|unity|unreal]
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy


def main() -> None:
    if "--" not in sys.argv:
        raise RuntimeError(
            "Expected '-- <input_skinned.glb> <output.fbx> [default|unity|unreal]'."
        )
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) not in (2, 3):
        raise RuntimeError(
            "Expected 2 or 3 arguments: <input_skinned.glb> <output.fbx> [preset]."
        )

    input_glb = Path(args[0]).resolve()
    output_fbx = Path(args[1]).resolve()
    preset = args[2].lower() if len(args) == 3 else "default"
    output_fbx.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(input_glb))

    scale = 100.0 if preset == "unreal" else 1.0
    bpy.ops.export_scene.fbx(
        filepath=str(output_fbx),
        global_scale=scale,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_ALL" if preset == "unity" else "FBX_SCALE_NONE",
        add_leaf_bones=False,
        use_armature_deform_only=True,
        bake_anim=True,
        mesh_smooth_type="FACE",
        path_mode="COPY",
        embed_textures=True,
    )


if __name__ == "__main__":
    main()

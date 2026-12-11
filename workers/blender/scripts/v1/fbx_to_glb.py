"""Headless Blender script (v1) converting an input FBX file into GLB (GPL-isolated).

Usage:
  blender --background --factory-startup --python fbx_to_glb.py -- <input.fbx> <output.glb>
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy


def main() -> None:
    if "--" not in sys.argv:
        raise RuntimeError("Expected '-- <input.fbx> <output.glb>' arguments.")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) != 2:
        raise RuntimeError("Expected exactly two arguments: <input.fbx> <output.glb>.")

    input_fbx = Path(args[0]).resolve()
    output_glb = Path(args[1]).resolve()
    output_glb.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(input_fbx))
    bpy.ops.export_scene.gltf(
        filepath=str(output_glb),
        export_format="GLB",
        export_skins=True,
        export_animations=True,
        export_apply=False,
    )


if __name__ == "__main__":
    main()

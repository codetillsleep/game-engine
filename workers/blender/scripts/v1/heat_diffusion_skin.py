"""Headless Blender script (v1) computing bone heat-diffusion skin weights (P3-04, GPL).

Usage:
  blender --background --factory-startup --python heat_diffusion_skin.py -- \
    <input.glb> <rig.json> <output_weights.npz>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def _collect_mesh_objects() -> list[bpy.types.Object]:
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def _build_armature_from_rig_json(rig_data: dict[str, object]) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new("CanonicalArmature")
    arm_obj = bpy.data.objects.new("CanonicalArmature", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones_raw = rig_data.get("bones")
    if not isinstance(bones_raw, list):
        raise RuntimeError("rig.json must define a 'bones' list.")
    edit_bones = arm_data.edit_bones
    created: dict[str, bpy.types.EditBone] = {}

    for b in bones_raw:
        if not isinstance(b, dict):
            continue
        name = str(b["name"])
        eb = edit_bones.new(name)
        head = b["head"]
        tail = b["tail"]
        eb.head = (float(head[0]), float(head[1]), float(head[2]))
        eb.tail = (float(tail[0]), float(tail[1]), float(tail[2]))
        eb.use_deform = True
        created[name] = eb

    for b in bones_raw:
        if not isinstance(b, dict):
            continue
        parent_name = b.get("parent")
        if parent_name:
            created[str(b["name"])].parent = created[str(parent_name)]

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def main() -> None:
    if "--" not in sys.argv:
        raise RuntimeError("Expected '-- <input.glb> <rig.json> <output_weights.npz>'.")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) != 3:
        raise RuntimeError("Expected 3 arguments: <input.glb> <rig.json> <output_weights.npz>.")

    input_glb = Path(args[0]).resolve()
    rig_json = Path(args[1]).resolve()
    output_npz = Path(args[2]).resolve()
    output_npz.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(input_glb))

    meshes = _collect_mesh_objects()
    if not meshes:
        raise RuntimeError("No mesh objects imported from input GLB.")

    rig_data = json.loads(rig_json.read_text(encoding="utf-8"))
    arm_obj = _build_armature_from_rig_json(rig_data)

    bpy.ops.object.select_all(action="DESELECT")
    for m_obj in meshes:
        m_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    bones_raw = rig_data.get("bones")
    if not isinstance(bones_raw, list):
        raise RuntimeError("rig.json must define a 'bones' list.")
    bone_id_by_name = {
        str(b["name"]): int(b["id"]) for b in bones_raw if isinstance(b, dict)
    }
    max_k = 8

    all_idx: list[np.ndarray] = []
    all_w: list[np.ndarray] = []

    for m_obj in meshes:
        mesh_data = m_obj.data
        if not isinstance(mesh_data, bpy.types.Mesh):
            continue
        vgroups = m_obj.vertex_groups
        n_verts = len(mesh_data.vertices)
        out_idx = np.zeros((n_verts, max_k), dtype=np.int32)
        out_w = np.zeros((n_verts, max_k), dtype=np.float32)

        for vi, vert in enumerate(mesh_data.vertices):
            pairs: list[tuple[int, float]] = []
            for g in vert.groups:
                vg = vgroups[g.group]
                bid = bone_id_by_name.get(vg.name)
                if bid is not None and g.weight > 1e-8:
                    pairs.append((bid, float(g.weight)))
            if not pairs:
                pairs = [(0, 1.0)]
            pairs.sort(key=lambda item: (-item[1], item[0]))
            pairs = pairs[:max_k]
            total = sum(w for _, w in pairs)
            for slot, (bid, w) in enumerate(pairs):
                out_idx[vi, slot] = bid
                out_w[vi, slot] = float(w / total)

        all_idx.append(out_idx)
        all_w.append(out_w)

    np.savez_compressed(
        output_npz,
        indices=np.ascontiguousarray(np.vstack(all_idx), dtype=np.int32),
        weights=np.ascontiguousarray(np.vstack(all_w), dtype=np.float32),
    )


if __name__ == "__main__":
    main()

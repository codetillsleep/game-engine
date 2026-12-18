"""Spec-compliant glTF 2.0 skinned GLB and rig bundle exporter (P3-06)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rigcore.hierarchy import compute_bone_local_transforms, rotation_matrix_to_gltf_quat
from rigcore.retarget.maps import RetargetTarget, canonical_to_target
from rigcore.schema import Rig, SparseSkinWeights, save_rig_json

_GLTF_MAGIC = 0x46546C67  # "glTF"
_GLTF_VERSION = 2
_CHUNK_JSON = 0x4E4F534A  # "JSON"
_CHUNK_BIN = 0x004E4942  # "BIN\0"


def _compute_vertex_normals(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
) -> NDArray[np.float32]:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64)
    wn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(wn, faces[:, 0], cross)
    np.add.at(wn, faces[:, 1], cross)
    np.add.at(wn, faces[:, 2], cross)
    norms = np.linalg.norm(wn, axis=1, keepdims=True)
    unit = np.where(norms > 1e-12, wn / np.maximum(norms, 1e-12), np.array([0.0, 1.0, 0.0]))
    return np.ascontiguousarray(unit, dtype=np.float32)


def export_skinned_glb(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    rig: Rig,
    skin_weights: SparseSkinWeights,
    *,
    vertex_normals: NDArray[np.float32] | NDArray[np.float64] | None = None,
    uv: NDArray[np.float32] | NDArray[np.float64] | None = None,
    target_naming: RetargetTarget = "canonical",
) -> bytes:
    """Export mesh + skeleton hierarchy + <=4-influence skin weights to a glTF 2.0 binary GLB."""
    verts32 = np.ascontiguousarray(vertices, dtype="<f4")
    faces32 = np.ascontiguousarray(faces, dtype="<u4")
    if verts32.ndim != 2 or verts32.shape[1] != 3 or verts32.shape[0] == 0:
        raise ValueError("vertices must have shape [N, 3] with N >= 1.")
    if faces32.ndim != 2 or faces32.shape[1] != 3 or faces32.shape[0] == 0:
        raise ValueError("faces must have shape [F, 3] with F >= 1.")

    n_verts = int(verts32.shape[0])
    n_bones = len(rig.bones)
    skin_weights.validate(n_bones)

    export_w = skin_weights.prepare_export_weights(max_influences=4, prune_threshold=0.01)
    k_cols = export_w.max_influences
    joints4 = np.zeros((n_verts, 4), dtype="<u2")
    weights4 = np.zeros((n_verts, 4), dtype="<f4")
    joints4[:, :k_cols] = export_w.indices.astype("<u2")
    weights4[:, :k_cols] = export_w.weights.astype("<f4")

    if vertex_normals is not None:
        normals32 = np.ascontiguousarray(vertex_normals, dtype="<f4")
    else:
        normals32 = np.ascontiguousarray(
            _compute_vertex_normals(verts32.astype(np.float64), faces32.astype(np.int32)),
            dtype="<f4",
        )

    uv32: NDArray[np.float32] | None = None
    if uv is not None:
        uv32 = np.ascontiguousarray(uv, dtype="<f4")
        if uv32.shape != (n_verts, 2):
            raise ValueError(f"uv must have shape {(n_verts, 2)}, got {uv32.shape}.")

    # Column-major inverse bind matrices [J, 4, 4] matching oriented bone world frames.
    _, local_mats, inv_bind_mats = compute_bone_local_transforms(rig)
    ibm_chunks = bytearray()
    for ibm in inv_bind_mats:
        ibm_chunks.extend(np.ascontiguousarray(ibm.astype("<f4").T, dtype="<f4").tobytes())

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _append_view(
        raw: bytes,
        *,
        target: int | None,
        component_type: int,
        acc_type: str,
        count: int,
        acc_min: list[float] | None = None,
        acc_max: list[float] | None = None,
    ) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(raw)
        bv_idx = len(buffer_views)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)

        acc_idx = len(accessors)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": component_type,
            "count": count,
            "type": acc_type,
        }
        if acc_min is not None and acc_max is not None:
            acc["min"] = acc_min
            acc["max"] = acc_max
        accessors.append(acc)
        return acc_idx

    pos_min = [float(x) for x in np.min(verts32, axis=0)]
    pos_max = [float(x) for x in np.max(verts32, axis=0)]

    idx_acc = _append_view(
        faces32.reshape(-1).tobytes(),
        target=34963,
        component_type=5125,
        acc_type="SCALAR",
        count=int(faces32.size),
    )
    pos_acc = _append_view(
        verts32.tobytes(),
        target=34962,
        component_type=5126,
        acc_type="VEC3",
        count=n_verts,
        acc_min=pos_min,
        acc_max=pos_max,
    )
    norm_acc = _append_view(
        normals32.tobytes(),
        target=34962,
        component_type=5126,
        acc_type="VEC3",
        count=n_verts,
    )
    uv_acc: int | None = None
    if uv32 is not None:
        uv_acc = _append_view(
            uv32.tobytes(),
            target=34962,
            component_type=5126,
            acc_type="VEC2",
            count=n_verts,
        )
    joints_acc = _append_view(
        joints4.tobytes(),
        target=34962,
        component_type=5123,
        acc_type="VEC4",
        count=n_verts,
    )
    weights_acc = _append_view(
        weights4.tobytes(),
        target=34962,
        component_type=5126,
        acc_type="VEC4",
        count=n_verts,
    )
    ibm_acc = _append_view(
        bytes(ibm_chunks),
        target=None,
        component_type=5126,
        acc_type="MAT4",
        count=n_bones,
    )

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    # Node 0 = skinned mesh, Nodes 1..J = bone hierarchy (node 1 = hips root).
    name_to_id = {b.name: b.id for b in rig.bones}
    children_map: dict[int, list[int]] = {}
    for bone in rig.bones:
        if bone.parent is not None:
            pid = name_to_id[bone.parent]
            children_map.setdefault(pid, []).append(1 + bone.id)

    nodes: list[dict[str, Any]] = [
        {"name": "SkinnedMesh", "mesh": 0, "skin": 0},
    ]
    for bone in rig.bones:
        local_m = local_mats[bone.id]
        trans = [float(local_m[0, 3]), float(local_m[1, 3]), float(local_m[2, 3])]
        qx, qy, qz, qw = rotation_matrix_to_gltf_quat(local_m[:3, :3])
        mapped_name = canonical_to_target(bone.name, target_naming) or bone.name
        node_obj: dict[str, Any] = {
            "name": mapped_name,
            "translation": trans,
            "rotation": [qx, qy, qz, qw],
        }
        bone_children = children_map.get(bone.id)
        if bone_children:
            node_obj["children"] = bone_children
        nodes.append(node_obj)

    for bone in rig.bones:
        if bone.id in children_map:
            continue
        mapped_name = canonical_to_target(bone.name, target_naming) or bone.name
        bone_len = max(math.dist(bone.head, bone.tail), 0.02)
        tip_idx = len(nodes)
        nodes.append(
            {
                "name": f"{mapped_name}_End",
                "translation": [0.0, float(bone_len), 0.0],
            }
        )
        nodes[1 + bone.id]["children"] = [tip_idx]

    attributes: dict[str, int] = {
        "POSITION": pos_acc,
        "NORMAL": norm_acc,
        "JOINTS_0": joints_acc,
        "WEIGHTS_0": weights_acc,
    }
    if uv_acc is not None:
        attributes["TEXCOORD_0"] = uv_acc

    gltf_doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "ai3d-rigcore"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": [
            {
                "name": "SkinnedMesh",
                "primitives": [
                    {
                        "attributes": attributes,
                        "indices": idx_acc,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "DefaultMaterial",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.80, 0.82, 0.86, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.65,
                },
            }
        ],
        "skins": [
            {
                "name": rig.template,
                "skeleton": 1,
                "joints": [1 + j for j in range(n_bones)],
                "inverseBindMatrices": ibm_acc,
            }
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", _GLTF_MAGIC, _GLTF_VERSION, total_len)
    json_chunk_hdr = struct.pack("<II", len(json_bytes), _CHUNK_JSON)
    bin_chunk_hdr = struct.pack("<II", len(bin_buf), _CHUNK_BIN)
    return header + json_chunk_hdr + json_bytes + bin_chunk_hdr + bytes(bin_buf)


def export_rig_bundle(
    output_dir: str | Path,
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    rig: Rig,
    skin_weights: SparseSkinWeights,
    *,
    vertex_normals: NDArray[np.float32] | NDArray[np.float64] | None = None,
    uv: NDArray[np.float32] | NDArray[np.float64] | None = None,
    target_naming: RetargetTarget = "canonical",
) -> dict[str, Path]:
    """Write rig.json, weights.npz, and rigged.glb into output_dir."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rig_json_path = save_rig_json(rig, out_root / "rig.json")
    weights_path = skin_weights.save_npz(out_root / rig.skin.file)
    glb_bytes = export_skinned_glb(
        vertices,
        faces,
        rig,
        skin_weights,
        vertex_normals=vertex_normals,
        uv=uv,
        target_naming=target_naming,
    )
    glb_path = out_root / "rigged.glb"
    glb_path.write_bytes(glb_bytes)

    return {
        "rig_json": rig_json_path,
        "weights_npz": weights_path,
        "rigged_glb": glb_path,
    }

"""3D format parsers (GLB, GLTF, OBJ, PLY, STL, ZIP) producing CanonicalMesh (P1-14, P1-16)."""

from __future__ import annotations

import base64
import io
import posixpath
import struct
import zipfile
from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray
from pygltflib import GLTF2

from meshcore.canonical import CanonicalMesh, MaterialInfo, SkeletonSkinInfo
from meshcore.normalize import build_canonical_mesh, triangulate_polygons
from meshcore.parsers.sniff import SupportedFormat, verify_declared_format
from meshcore.parsers.zip_bundle import ZipValidationError, validate_zip_bundle

_GLTF_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_GLTF_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


class MeshParseError(ValueError):
    """Structured error raised when a 3D file cannot be parsed into CanonicalMesh."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _quat_to_mat4(q: list[float]) -> NDArray[np.float64]:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[0, 1] = 2.0 * (xy - wz)
    mat[0, 2] = 2.0 * (xz + wy)
    mat[1, 0] = 2.0 * (xy + wz)
    mat[1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[1, 2] = 2.0 * (yz - wx)
    mat[2, 0] = 2.0 * (xz - wy)
    mat[2, 1] = 2.0 * (yz + wx)
    mat[2, 2] = 1.0 - 2.0 * (xx + yy)
    return mat


def _node_local_matrix(node: Any) -> NDArray[np.float64]:
    if getattr(node, "matrix", None):
        return np.asarray(node.matrix, dtype=np.float64).reshape(4, 4).T
    mat = np.eye(4, dtype=np.float64)
    scale = getattr(node, "scale", None)
    if scale:
        s_mat = np.diag([float(scale[0]), float(scale[1]), float(scale[2]), 1.0])
        mat = s_mat @ mat
    rot = getattr(node, "rotation", None)
    if rot:
        mat = _quat_to_mat4(rot) @ mat
    trans = getattr(node, "translation", None)
    if trans:
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, 3] = [float(trans[0]), float(trans[1]), float(trans[2])]
        mat = t_mat @ mat
    return mat


def _resolve_gltf_buffer(
    gltf: GLTF2,
    buf_idx: int,
    extra_files: dict[str, bytes] | None,
) -> bytes:
    if buf_idx == 0 and gltf.binary_blob() is not None:
        blob = gltf.binary_blob()
        if blob is not None:
            return bytes(blob)
    if not gltf.buffers or buf_idx >= len(gltf.buffers):
        raise MeshParseError("PARSE_FAILED", "glTF buffer index out of range.")
    uri = gltf.buffers[buf_idx].uri
    if not uri:
        raise MeshParseError("PARSE_FAILED", "glTF buffer missing URI and binary blob.")
    if uri.startswith("data:"):
        _, b64 = uri.split(",", 1)
        return base64.b64decode(b64)
    if extra_files:
        clean = uri.lstrip("./")
        if clean in extra_files:
            return extra_files[clean]
        base = posixpath.basename(clean)
        for key, payload in extra_files.items():
            if posixpath.basename(key) == base:
                return payload
    raise MeshParseError("PARSE_FAILED", f"Missing external glTF buffer '{uri}'.")


def _read_accessor(
    gltf: GLTF2,
    accessor_idx: int,
    extra_files: dict[str, bytes] | None,
) -> NDArray[Any]:
    acc = gltf.accessors[accessor_idx]
    if acc.bufferView is None:
        raise MeshParseError(
            "PARSE_FAILED", "Sparse-only glTF accessors without bufferView unsupported."
        )
    bv = gltf.bufferViews[acc.bufferView]
    buf = _resolve_gltf_buffer(gltf, bv.buffer, extra_files)
    dtype = _GLTF_COMPONENT_DTYPES[acc.componentType]
    n_comp = _GLTF_TYPE_COUNTS[acc.type]
    elem_bytes = dtype.itemsize * n_comp
    stride = bv.byteStride or elem_bytes
    start = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    needed = start + (acc.count - 1) * stride + elem_bytes if acc.count > 0 else start
    if needed > len(buf):
        raise MeshParseError("PARSE_FAILED", "glTF accessor extends past end of buffer.")

    if stride == elem_bytes:
        arr = np.frombuffer(buf, dtype=dtype, count=acc.count * n_comp, offset=start)
        arr = arr.reshape((acc.count, n_comp) if n_comp > 1 else (acc.count,))
    else:
        rows = [
            np.frombuffer(buf, dtype=dtype, count=n_comp, offset=start + i * stride)
            for i in range(acc.count)
        ]
        arr = np.vstack(rows) if rows else np.empty((0, n_comp), dtype=dtype)
        if n_comp == 1:
            arr = arr.reshape(-1)

    if acc.normalized and dtype.kind in {"u", "i"}:
        max_val = float(np.iinfo(dtype).max)
        return np.asarray(arr, dtype=np.float32) / np.float32(max_val)
    return np.array(arr, copy=True)


def _extract_gltf_materials(gltf: GLTF2) -> list[MaterialInfo]:
    materials: list[MaterialInfo] = []
    images = gltf.images or []
    textures = gltf.textures or []

    def _tex_ref(tex_info: Any) -> str | None:
        if tex_info is None:
            return None
        idx = getattr(tex_info, "index", None)
        if idx is None or idx >= len(textures):
            return None
        src = textures[idx].source
        if src is None or src >= len(images):
            return None
        img = images[src]
        return img.uri or img.name or f"image_{src}"

    for i, mat in enumerate(gltf.materials or []):
        pbr = mat.pbrMetallicRoughness
        bcf = (0.8, 0.8, 0.8, 1.0)
        metallic = 0.0
        roughness = 0.8
        mr_tex = None
        bc_tex = None
        if pbr is not None:
            if pbr.baseColorFactor and len(pbr.baseColorFactor) == 4:
                bcf = (
                    float(pbr.baseColorFactor[0]),
                    float(pbr.baseColorFactor[1]),
                    float(pbr.baseColorFactor[2]),
                    float(pbr.baseColorFactor[3]),
                )
            if pbr.metallicFactor is not None:
                metallic = float(pbr.metallicFactor)
            if pbr.roughnessFactor is not None:
                roughness = float(pbr.roughnessFactor)
            bc_tex = _tex_ref(pbr.baseColorTexture)
            mr_tex = _tex_ref(pbr.metallicRoughnessTexture)
        materials.append(
            MaterialInfo(
                name=mat.name or f"material_{i}",
                base_color_factor=bcf,
                metallic_factor=metallic,
                roughness_factor=roughness,
                base_color_texture=bc_tex,
                normal_texture=_tex_ref(mat.normalTexture),
                metallic_roughness_texture=mr_tex,
            )
        )
    return materials


def _extract_gltf_skeleton(
    gltf: GLTF2,
    skin_idx_list: list[NDArray[np.int32]],
    skin_w_list: list[NDArray[np.float32]],
    extra_files: dict[str, bytes] | None,
    *,
    mesh_world_mat: NDArray[np.float64] | None = None,
    node_transforms: dict[int, NDArray[np.float64]] | None = None,
) -> SkeletonSkinInfo | None:
    if not gltf.skins or not skin_idx_list or not skin_w_list:
        return None
    skin = gltf.skins[0]
    joints = list(skin.joints or [])
    if not joints:
        return None

    joint_to_idx = {node_idx: i for i, node_idx in enumerate(joints)}
    parent_by_node: dict[int, int] = {}
    for node_idx, node in enumerate(gltf.nodes or []):
        for child in node.children or []:
            parent_by_node[child] = node_idx

    bone_names: list[str] = []
    bone_parents = np.full((len(joints),), -1, dtype=np.int32)
    for i, node_idx in enumerate(joints):
        node = gltf.nodes[node_idx]
        bone_names.append(node.name or f"bone_{i}")
        parent_node = parent_by_node.get(node_idx)
        if parent_node is not None and parent_node in joint_to_idx:
            bone_parents[i] = joint_to_idx[parent_node]

    if skin.inverseBindMatrices is not None:
        raw_ibm = _read_accessor(gltf, skin.inverseBindMatrices, extra_files)
        ibm = raw_ibm.reshape((len(joints), 4, 4)).transpose(0, 2, 1).astype(np.float64)
        inv_ibm = np.linalg.inv(ibm)
        world_mat = mesh_world_mat if mesh_world_mat is not None else np.eye(4, dtype=np.float64)
        rest_matrices = np.matmul(world_mat[None, :, :], inv_ibm).astype(np.float32)
    else:
        nt = node_transforms or {}
        rest_matrices = np.stack(
            [nt.get(node_idx, np.eye(4, dtype=np.float64)) for node_idx in joints],
            axis=0,
        ).astype(np.float32)

    all_idx = np.vstack(skin_idx_list).astype(np.int32)
    all_w = np.vstack(skin_w_list).astype(np.float32)
    anim_names = [anim.name or f"animation_{i}" for i, anim in enumerate(gltf.animations or [])]
    return SkeletonSkinInfo(
        bone_names=bone_names,
        bone_parents=bone_parents,
        rest_matrices=rest_matrices,
        skin_idx=all_idx,
        skin_w=all_w,
        animation_names=anim_names,
    )


def _parse_gltf_or_glb(
    data: bytes,
    *,
    source_format: SupportedFormat,
    source_units: str,
    source_up: str,
    extra_files: dict[str, bytes] | None,
) -> CanonicalMesh:
    try:
        if source_format == SupportedFormat.GLB:
            gltf = GLTF2.load_from_bytes(data)
        else:
            gltf = GLTF2.from_json(data.decode("utf-8"))
    except Exception as exc:
        raise MeshParseError(
            "PARSE_FAILED", f"Failed to load {source_format.value}: {exc}"
        ) from exc

    if not gltf.meshes:
        raise MeshParseError("EMPTY_MESH", "glTF asset contains no meshes.")

    node_transforms: dict[int, NDArray[np.float64]] = {}
    nodes = gltf.nodes or []

    def _walk(node_idx: int, parent_mat: NDArray[np.float64]) -> None:
        local = _node_local_matrix(nodes[node_idx])
        world = parent_mat @ local
        node_transforms[node_idx] = world
        for child in nodes[node_idx].children or []:
            _walk(child, world)

    if gltf.scenes:
        scene = gltf.scenes[gltf.scene or 0]
        for root_idx in scene.nodes or []:
            _walk(root_idx, np.eye(4, dtype=np.float64))

    mesh_instances: list[tuple[int, NDArray[np.float64]]] = []
    skinned_mesh_world_mat: NDArray[np.float64] | None = None
    for node_idx, node in enumerate(nodes):
        if node.mesh is not None:
            wmat = node_transforms.get(node_idx, np.eye(4, dtype=np.float64))
            mesh_instances.append((node.mesh, wmat))
            if node.skin is not None and skinned_mesh_world_mat is None:
                skinned_mesh_world_mat = wmat
    if not mesh_instances:
        for mesh_idx in range(len(gltf.meshes)):
            mesh_instances.append((mesh_idx, np.eye(4, dtype=np.float64)))

    all_verts: list[NDArray[np.float64]] = []
    all_faces: list[NDArray[np.int32]] = []
    all_uvs: list[NDArray[np.float32]] = []
    all_colors: list[NDArray[np.uint8]] = []
    all_skin_idx: list[NDArray[np.int32]] = []
    all_skin_w: list[NDArray[np.float32]] = []
    has_any_uv = False
    has_any_colors = False
    has_any_skin = False
    vert_offset = 0

    for mesh_idx, world_mat in mesh_instances:
        mesh_obj = gltf.meshes[mesh_idx]
        for prim in mesh_obj.primitives:
            if prim.mode not in {None, 4}:
                continue
            pos_idx = getattr(prim.attributes, "POSITION", None)
            if pos_idx is None:
                continue
            raw_pos = _read_accessor(gltf, pos_idx, extra_files).astype(np.float64)
            if raw_pos.ndim != 2 or raw_pos.shape[1] != 3 or raw_pos.shape[0] == 0:
                continue

            ones = np.ones((raw_pos.shape[0], 1), dtype=np.float64)
            transformed_pos = (np.hstack([raw_pos, ones]) @ world_mat.T)[:, :3]
            n_v = transformed_pos.shape[0]

            if prim.indices is not None:
                idx_arr = _read_accessor(gltf, prim.indices, extra_files).astype(np.int32)
                if idx_arr.size % 3 != 0 or idx_arr.size == 0:
                    raise MeshParseError("INVALID_GEOMETRY", "glTF triangle indices invalid.")
                prim_faces = idx_arr.reshape(-1, 3) + vert_offset
            else:
                if n_v % 3 != 0:
                    raise MeshParseError("INVALID_GEOMETRY", "Unindexed glTF vertices not % 3.")
                prim_faces = np.arange(n_v, dtype=np.int32).reshape(-1, 3) + vert_offset

            all_verts.append(transformed_pos)
            all_faces.append(prim_faces)

            uv_idx = getattr(prim.attributes, "TEXCOORD_0", None)
            if uv_idx is not None:
                has_any_uv = True
                uv_arr = _read_accessor(gltf, uv_idx, extra_files).astype(np.float32)
                all_uvs.append(uv_arr[:, :2])
            else:
                all_uvs.append(np.zeros((n_v, 2), dtype=np.float32))

            col_idx = getattr(prim.attributes, "COLOR_0", None)
            if col_idx is not None:
                has_any_colors = True
                col_arr = _read_accessor(gltf, col_idx, extra_files)
                if col_arr.dtype.kind == "f":
                    col_u8 = np.clip(col_arr * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    col_u8 = col_arr.astype(np.uint8)
                if col_u8.shape[1] == 3:
                    alpha = np.full((n_v, 1), 255, dtype=np.uint8)
                    col_u8 = np.hstack([col_u8, alpha])
                all_colors.append(col_u8[:, :4])
            else:
                all_colors.append(np.full((n_v, 4), 255, dtype=np.uint8))

            j_idx = getattr(prim.attributes, "JOINTS_0", None)
            w_idx = getattr(prim.attributes, "WEIGHTS_0", None)
            if j_idx is not None and w_idx is not None:
                has_any_skin = True
                j_arr = _read_accessor(gltf, j_idx, extra_files).astype(np.int32)
                w_arr = _read_accessor(gltf, w_idx, extra_files).astype(np.float32)
                all_skin_idx.append(j_arr[:, :4])
                all_skin_w.append(w_arr[:, :4])
            else:
                all_skin_idx.append(np.zeros((n_v, 4), dtype=np.int32))
                all_skin_w.append(np.zeros((n_v, 4), dtype=np.float32))

            vert_offset += n_v

    if not all_verts or not all_faces:
        raise MeshParseError("EMPTY_MESH", "glTF contained no triangle primitives.")

    verts_combined = np.vstack(all_verts)
    faces_combined = np.vstack(all_faces)
    uv = np.vstack(all_uvs).astype(np.float32) if has_any_uv else None
    loop_to_vertex = np.arange(verts_combined.shape[0], dtype=np.int32) if has_any_uv else None
    vertex_colors = np.vstack(all_colors).astype(np.uint8) if has_any_colors else None
    materials = _extract_gltf_materials(gltf)
    skeleton = (
        _extract_gltf_skeleton(
            gltf,
            all_skin_idx,
            all_skin_w,
            extra_files,
            mesh_world_mat=skinned_mesh_world_mat,
            node_transforms=node_transforms,
        )
        if has_any_skin
        else None
    )

    try:
        return build_canonical_mesh(
            vertices=verts_combined,
            faces=faces_combined,
            source_format=source_format.value,
            source_units=source_units,
            source_up=source_up,
            uv=uv,
            loop_to_vertex=loop_to_vertex,
            vertex_colors=vertex_colors,
            materials=materials,
            skeleton=skeleton,
        )
    except ValueError as exc:
        raise MeshParseError("INVALID_GEOMETRY", str(exc)) from exc


def _parse_mtl_bytes(mtl_bytes: bytes) -> list[MaterialInfo]:
    materials: list[MaterialInfo] = []
    current_name: str | None = None
    kd = (0.8, 0.8, 0.8, 1.0)
    roughness = 0.8
    map_kd: str | None = None

    def _flush() -> None:
        if current_name is not None:
            materials.append(
                MaterialInfo(
                    name=current_name,
                    base_color_factor=kd,
                    roughness_factor=roughness,
                    base_color_texture=map_kd,
                )
            )

    for raw_line in mtl_bytes.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "newmtl" and len(parts) >= 2:
            _flush()
            current_name = parts[1]
            kd = (0.8, 0.8, 0.8, 1.0)
            roughness = 0.8
            map_kd = None
        elif cmd == "Kd" and len(parts) >= 4:
            kd = (float(parts[1]), float(parts[2]), float(parts[3]), 1.0)
        elif cmd == "Ns" and len(parts) >= 2:
            ns = max(0.0, min(1000.0, float(parts[1])))
            roughness = max(0.05, min(1.0, 1.0 - (ns / 1000.0)))
        elif cmd == "map_Kd" and len(parts) >= 2:
            map_kd = parts[1]
    _flush()
    return materials


def _parse_obj(
    data: bytes,
    *,
    source_units: str,
    source_up: str,
    extra_files: dict[str, bytes] | None,
) -> CanonicalMesh:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MeshParseError("PARSE_FAILED", "OBJ file is not valid UTF-8.") from exc

    verts: list[tuple[float, float, float]] = []
    colors: list[tuple[int, int, int, int]] = []
    has_colors = False
    vt_coords: list[tuple[float, float]] = []
    polygons: list[list[int]] = []
    loop_uvs: list[tuple[float, float]] = []
    loop_verts: list[int] = []
    mtl_libs: list[str] = []
    used_mtls: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v":
            if len(parts) < 4:
                raise MeshParseError("INVALID_GEOMETRY", "Malformed OBJ vertex line.")
            try:
                vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError as exc:
                raise MeshParseError("INVALID_GEOMETRY", "Non-numeric OBJ vertex.") from exc
            verts.append((vx, vy, vz))
            if len(parts) >= 7:
                has_colors = True
                r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
                scale = 255.0 if max(r, g, b) <= 1.0 else 1.0
                colors.append(
                    (
                        int(max(0, min(255, round(r * scale)))),
                        int(max(0, min(255, round(g * scale)))),
                        int(max(0, min(255, round(b * scale)))),
                        255,
                    )
                )
            else:
                colors.append((255, 255, 255, 255))
        elif cmd == "vt" and len(parts) >= 3:
            vt_coords.append((float(parts[1]), float(parts[2])))
        elif cmd == "f":
            if len(parts) < 4:
                raise MeshParseError("INVALID_GEOMETRY", "OBJ face must have >= 3 vertices.")
            poly: list[int] = []
            for token in parts[1:]:
                comps = token.split("/")
                try:
                    raw_v = int(comps[0])
                except ValueError as exc:
                    raise MeshParseError("INVALID_GEOMETRY", "Invalid OBJ face index.") from exc
                v_idx = raw_v - 1 if raw_v > 0 else len(verts) + raw_v
                if not 0 <= v_idx < len(verts):
                    raise MeshParseError("INVALID_GEOMETRY", "OBJ vertex index out of range.")
                poly.append(v_idx)
                if len(comps) >= 2 and comps[1]:
                    raw_vt = int(comps[1])
                    vt_idx = raw_vt - 1 if raw_vt > 0 else len(vt_coords) + raw_vt
                    if 0 <= vt_idx < len(vt_coords):
                        loop_uvs.append(vt_coords[vt_idx])
                        loop_verts.append(v_idx)
            polygons.append(poly)
        elif cmd == "mtllib" and len(parts) >= 2:
            mtl_libs.append(parts[1])
        elif cmd == "usemtl" and len(parts) >= 2 and parts[1] not in used_mtls:
            used_mtls.append(parts[1])

    if not verts or not polygons:
        raise MeshParseError("EMPTY_MESH", "OBJ contains no vertices or faces.")

    try:
        faces, face_to_polygon = triangulate_polygons(polygons)
    except ValueError as exc:
        raise MeshParseError("INVALID_GEOMETRY", str(exc)) from exc

    materials: list[MaterialInfo] = []
    if extra_files:
        for mtl_ref in mtl_libs:
            base = posixpath.basename(mtl_ref)
            for key, payload in extra_files.items():
                if posixpath.basename(key) == base:
                    materials.extend(_parse_mtl_bytes(payload))
    if not materials and used_mtls:
        materials = [MaterialInfo(name=name) for name in used_mtls]

    uv_arr = np.asarray(loop_uvs, dtype=np.float32) if loop_uvs else None
    l2v_arr = np.asarray(loop_verts, dtype=np.int32) if loop_verts else None
    vcol_arr = np.asarray(colors, dtype=np.uint8) if has_colors else None

    try:
        return build_canonical_mesh(
            vertices=np.asarray(verts, dtype=np.float64),
            faces=faces,
            face_to_polygon=face_to_polygon,
            source_format="obj",
            source_units=source_units,
            source_up=source_up,
            uv=uv_arr,
            loop_to_vertex=l2v_arr,
            vertex_colors=vcol_arr,
            materials=materials,
        )
    except ValueError as exc:
        raise MeshParseError("INVALID_GEOMETRY", str(exc)) from exc


def _parse_trimesh_format(
    data: bytes,
    *,
    source_format: SupportedFormat,
    source_units: str,
    source_up: str,
) -> CanonicalMesh:
    try:
        loaded = trimesh.load(io.BytesIO(data), file_type=source_format.value, process=False)
    except Exception as exc:
        raise MeshParseError(
            "PARSE_FAILED", f"Failed to parse {source_format.value}: {exc}"
        ) from exc

    if isinstance(loaded, trimesh.Scene):
        dumped: object = loaded.dump(concatenate=True)
        if not isinstance(dumped, trimesh.Trimesh):
            raise MeshParseError("EMPTY_MESH", "Scene contains no triangle geometry.")
        mesh = dumped
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise MeshParseError("EMPTY_MESH", f"Unsupported geometry type for {source_format.value}.")

    if (
        mesh.vertices is None
        or len(mesh.vertices) == 0
        or mesh.faces is None
        or len(mesh.faces) == 0
    ):
        raise MeshParseError("EMPTY_MESH", "Mesh contains no vertices or faces.")

    uv_arr: NDArray[np.float32] | None = None
    l2v_arr: NDArray[np.int32] | None = None
    vcol_arr: NDArray[np.uint8] | None = None

    visual = getattr(mesh, "visual", None)
    if visual is not None:
        raw_uv = getattr(visual, "uv", None)
        if raw_uv is not None and len(raw_uv) == len(mesh.vertices):
            uv_arr = np.asarray(raw_uv, dtype=np.float32)[:, :2]
            l2v_arr = np.arange(len(mesh.vertices), dtype=np.int32)
        raw_vcol = getattr(visual, "vertex_colors", None)
        if raw_vcol is not None and len(raw_vcol) == len(mesh.vertices):
            vcol_arr = np.asarray(raw_vcol, dtype=np.uint8)[:, :4]

    try:
        return build_canonical_mesh(
            vertices=np.asarray(mesh.vertices, dtype=np.float64),
            faces=np.asarray(mesh.faces, dtype=np.int32),
            source_format=source_format.value,
            source_units=source_units,
            source_up=source_up,
            uv=uv_arr,
            loop_to_vertex=l2v_arr,
            vertex_colors=vcol_arr,
        )
    except ValueError as exc:
        raise MeshParseError("INVALID_GEOMETRY", str(exc)) from exc


def parse_mesh_bytes(
    data: bytes,
    *,
    source_format: SupportedFormat,
    source_units: str = "meters",
    source_up: str | None = None,
    extra_files: dict[str, bytes] | None = None,
) -> CanonicalMesh:
    """Parse raw bytes into a normalized CanonicalMesh, verifying format from content."""
    if source_format == SupportedFormat.ZIP:
        try:
            summary = validate_zip_bundle(data)
        except ZipValidationError as exc:
            raise MeshParseError(exc.code, str(exc)) from exc
        bundle_files: dict[str, bytes] = {}
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    norm = info.filename.replace("\\", "/").lstrip("./")
                    bundle_files[norm] = zf.read(info)
        return parse_mesh_bytes(
            bundle_files[summary.primary_entry],
            source_format=summary.primary_format,
            source_units=source_units,
            source_up=source_up,
            extra_files=bundle_files,
        )

    matched, sniff = verify_declared_format(data, source_format)
    if not matched:
        raise MeshParseError(
            "FORMAT_MISMATCH",
            f"Payload failed {source_format.value} magic-byte verification ({sniff.detail}).",
        )

    if source_format == SupportedFormat.FBX:
        raise MeshParseError(
            "FBX_REQUIRES_BLENDER",
            "FBX parsing must run in the GPL-isolated Blender worker.",
        )

    resolved_up = source_up or ("+Z" if source_format == SupportedFormat.STL else "+Y")

    if source_format in {SupportedFormat.GLB, SupportedFormat.GLTF}:
        return _parse_gltf_or_glb(
            data,
            source_format=source_format,
            source_units=source_units,
            source_up=resolved_up,
            extra_files=extra_files,
        )

    if source_format == SupportedFormat.OBJ:
        return _parse_obj(
            data,
            source_units=source_units,
            source_up=resolved_up,
            extra_files=extra_files,
        )

    return _parse_trimesh_format(
        data,
        source_format=source_format,
        source_units=source_units,
        source_up=resolved_up,
    )


def verify_glb_magic(data: bytes) -> bool:
    """Quick helper checking GLB header magic bytes."""
    return len(data) >= 12 and struct.unpack("<I", data[:4])[0] == 0x46546C67

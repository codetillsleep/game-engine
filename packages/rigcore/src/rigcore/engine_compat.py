"""Cross-engine (Blender, Unity, Unreal) rig import verification & axis checks (P3-11)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pygltflib
from numpy.typing import NDArray

from rigcore.hierarchy import gltf_quat_to_rotation_matrix
from rigcore.retarget.maps import RetargetTarget, canonical_to_target
from rigcore.schema import Rig, SparseSkinWeights

EngineTarget = Literal["blender", "unity", "unreal"]

_REQUIRED_CORE_CANONICAL: tuple[str, ...] = (
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    "upper_arm_L",
    "lower_arm_L",
    "hand_L",
    "upper_arm_R",
    "lower_arm_R",
    "hand_R",
    "upper_leg_L",
    "lower_leg_L",
    "foot_L",
    "upper_leg_R",
    "lower_leg_R",
    "foot_R",
)

_ENGINE_RETARGET_MAP: dict[EngineTarget, RetargetTarget] = {
    "blender": "rigify",
    "unity": "unity",
    "unreal": "unreal",
}


@dataclass(frozen=True)
class EngineImportReport:
    """Verification report checking bone axes, bind matrices, hierarchy, and skin weights."""

    engine: EngineTarget
    passed: bool
    bone_count: int
    scale_factor: float
    flipped_bones: list[str] = field(default_factory=list)
    hierarchy_errors: list[str] = field(default_factory=list)
    missing_required_bones: list[str] = field(default_factory=list)
    max_bind_identity_error: float = 0.0
    max_axis_alignment_error_deg: float = 0.0
    max_weight_error: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "passed": self.passed,
            "bone_count": self.bone_count,
            "scale_factor": self.scale_factor,
            "flipped_bones": self.flipped_bones,
            "hierarchy_errors": self.hierarchy_errors,
            "missing_required_bones": self.missing_required_bones,
            "max_bind_identity_error": self.max_bind_identity_error,
            "max_axis_alignment_error_deg": self.max_axis_alignment_error_deg,
            "max_weight_error": self.max_weight_error,
        }


def _engine_similarity_basis(engine: EngineTarget) -> tuple[NDArray[np.float64], float]:
    """Return (3x3 basis change P, translation scale) from glTF (+Y up, +Z fwd, m) to engine."""
    if engine == "blender":
        # Blender: RH +Z-up, -Y-forward, +X-right, meters
        p_mat = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        return p_mat, 1.0
    if engine == "unity":
        # Unity: LH +Y-up, +Z-forward, +X-right (reflection across X), meters
        p_mat = np.diag([-1.0, 1.0, 1.0]).astype(np.float64)
        return p_mat, 1.0
    if engine == "unreal":
        # Unreal: LH +Z-up, +X-forward, +Y-right, centimeters (100x)
        p_mat = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        return p_mat, 100.0
    raise ValueError(f"Unsupported engine '{engine}'.")


def _gltf_node_local_matrix(node: pygltflib.Node) -> NDArray[np.float64]:
    if node.matrix is not None and len(node.matrix) == 16:
        return np.asarray(node.matrix, dtype=np.float64).reshape(4, 4).T

    trans = np.asarray(
        node.translation if node.translation is not None else [0.0, 0.0, 0.0],
        dtype=np.float64,
    )
    rot = gltf_quat_to_rotation_matrix(
        node.rotation if node.rotation is not None else [0.0, 0.0, 0.0, 1.0]
    )
    scale = np.asarray(
        node.scale if node.scale is not None else [1.0, 1.0, 1.0],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot * scale[None, :]
    mat[:3, 3] = trans
    return mat


def _read_accessor_array(
    gltf: pygltflib.GLTF2,
    bin_blob: bytes,
    accessor_idx: int,
) -> NDArray[Any]:
    if gltf.accessors is None or gltf.bufferViews is None:
        raise ValueError("GLB document missing accessors or bufferViews.")
    acc = gltf.accessors[accessor_idx]
    if acc.bufferView is None:
        raise ValueError(f"Accessor {accessor_idx} missing bufferView.")
    bv = gltf.bufferViews[acc.bufferView]

    dtype_map: dict[int, Any] = {
        5121: np.dtype("<u1"),
        5123: np.dtype("<u2"),
        5125: np.dtype("<u4"),
        5126: np.dtype("<f4"),
    }
    comp_map: dict[str, int] = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
        "MAT4": 16,
    }
    dt = dtype_map[int(acc.componentType)]
    n_comp = comp_map[str(acc.type)]
    byte_off = int(bv.byteOffset or 0) + int(acc.byteOffset or 0)
    byte_len = int(acc.count) * n_comp * int(dt.itemsize)
    arr = np.frombuffer(bin_blob, dtype=dt, count=int(acc.count) * n_comp, offset=byte_off)
    if byte_len <= 0:
        return np.zeros((0, n_comp), dtype=dt)
    if acc.type == "MAT4":
        return np.asarray(arr.reshape(int(acc.count), 4, 4), dtype=np.float64).transpose(0, 2, 1)
    if n_comp == 1:
        return np.asarray(arr.reshape(int(acc.count)), dtype=dt)
    return np.asarray(arr.reshape(int(acc.count), n_comp), dtype=dt)


def verify_glb_engine_import(
    glb_bytes: bytes,
    rig: Rig,
    skin_weights: SparseSkinWeights | None = None,
    *,
    engine: EngineTarget,
    weight_tol: float = 1e-3,
) -> EngineImportReport:
    """Verify hierarchy, bone axes (det > 0), bind pose, and weights in Blender/Unity/Unreal."""
    gltf = pygltflib.GLTF2.load_from_bytes(glb_bytes)
    bin_blob = gltf.binary_blob() or b""
    nodes = gltf.nodes or []
    skins = gltf.skins or []

    if not skins or not nodes:
        return EngineImportReport(
            engine=engine,
            passed=False,
            bone_count=0,
            scale_factor=1.0,
            hierarchy_errors=["Missing skin or nodes in GLB document."],
        )

    skin = skins[0]
    joint_node_indices = [int(i) for i in (skin.joints or [])]
    if len(joint_node_indices) != len(rig.bones):
        return EngineImportReport(
            engine=engine,
            passed=False,
            bone_count=len(joint_node_indices),
            scale_factor=1.0,
            hierarchy_errors=[
                f"Expected {len(rig.bones)} joints in skin, found {len(joint_node_indices)}."
            ],
        )

    # Reconstruct parent map & world transforms via DFS from scene root nodes.
    parent_node_of: dict[int, int] = {}
    for p_idx, node in enumerate(nodes):
        for c_idx in node.children or []:
            parent_node_of[int(c_idx)] = p_idx

    world_gltf: dict[int, NDArray[np.float64]] = {}
    visiting: set[int] = set()

    def _compute_world(node_idx: int) -> NDArray[np.float64]:
        if node_idx in world_gltf:
            return world_gltf[node_idx]
        if node_idx in visiting:
            raise ValueError(f"Cycle detected in GLB node hierarchy at node {node_idx}.")
        visiting.add(node_idx)
        local_m = _gltf_node_local_matrix(nodes[node_idx])
        p_idx = parent_node_of.get(node_idx)
        w_mat = (
            local_m
            if p_idx is None
            else np.asarray(_compute_world(p_idx) @ local_m, np.float64)
        )
        visiting.remove(node_idx)
        world_gltf[node_idx] = w_mat
        return w_mat

    hierarchy_errors: list[str] = []
    for n_idx in joint_node_indices:
        try:
            _compute_world(n_idx)
        except ValueError as exc:
            hierarchy_errors.append(str(exc))

    # Parse inverseBindMatrices
    if skin.inverseBindMatrices is None:
        return EngineImportReport(
            engine=engine,
            passed=False,
            bone_count=len(joint_node_indices),
            scale_factor=1.0,
            hierarchy_errors=["Skin missing inverseBindMatrices accessor."],
        )
    ibms_gltf = _read_accessor_array(gltf, bin_blob, int(skin.inverseBindMatrices))

    p_mat, scale_factor = _engine_similarity_basis(engine)
    p_inv = np.linalg.inv(p_mat)
    sim_fwd = np.eye(4, dtype=np.float64)
    sim_fwd[:3, :3] = p_mat * scale_factor
    sim_inv = np.eye(4, dtype=np.float64)
    sim_inv[:3, :3] = p_inv / scale_factor

    retarget_target = _ENGINE_RETARGET_MAP[engine]
    node_to_bone = {n_idx: b_idx for b_idx, n_idx in enumerate(joint_node_indices)}

    flipped_bones: list[str] = []
    max_bind_err = 0.0
    max_axis_err_deg = 0.0

    # Check required bone naming coverage + hierarchy matching rig
    present_names: set[str] = set()
    for b_idx, n_idx in enumerate(joint_node_indices):
        bone = rig.bones[b_idx]
        node_name = nodes[n_idx].name or ""
        present_names.add(node_name)

        expected_name = canonical_to_target(bone.name, retarget_target) or bone.name
        if node_name != expected_name:
            hierarchy_errors.append(
                f"Joint {b_idx} named '{node_name}', expected '{expected_name}'."
            )

        p_node = parent_node_of.get(n_idx)
        if bone.parent is None:
            if p_node in node_to_bone:
                hierarchy_errors.append(f"Root bone '{node_name}' unexpectedly has bone parent.")
        else:
            if p_node is None or p_node not in node_to_bone:
                hierarchy_errors.append(f"Bone '{node_name}' missing parent joint node.")
            else:
                parent_bone_name = rig.bones[node_to_bone[p_node]].name
                if parent_bone_name != bone.parent:
                    hierarchy_errors.append(
                        f"Bone '{node_name}' parent '{parent_bone_name}' != '{bone.parent}'."
                    )

        if n_idx in world_gltf:
            m_gltf = world_gltf[n_idx]
            ibm_g = ibms_gltf[b_idx]

            # Engine similarity transform (preserves det == +1 for right/left-handed engines)
            m_eng = sim_fwd @ m_gltf @ sim_inv
            ibm_eng = sim_fwd @ ibm_g @ sim_inv

            det = float(np.linalg.det(m_eng[:3, :3]))
            if det <= 0.0 or not math.isclose(det, 1.0, abs_tol=1e-3):
                flipped_bones.append(node_name or bone.name)

            bind_err = float(np.max(np.abs((m_eng @ ibm_eng) - np.eye(4, dtype=np.float64))))
            max_bind_err = max(max_bind_err, bind_err)

            # Verify engine-space local bone +Y maps onto engine-space (tail - head)
            local_y_eng = p_mat @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
            bone_y_eng = m_eng[:3, :3] @ local_y_eng
            vec_gltf = np.asarray(bone.tail, dtype=np.float64) - np.asarray(
                bone.head, dtype=np.float64
            )
            vec_eng = p_mat @ vec_gltf
            v_norm = float(np.linalg.norm(vec_eng))
            b_norm = float(np.linalg.norm(bone_y_eng))
            if v_norm > 1e-6 and b_norm > 1e-6:
                cos_ang = float(
                    np.clip(np.dot(bone_y_eng / b_norm, vec_eng / v_norm), -1.0, 1.0)
                )
                axis_err = math.degrees(math.acos(cos_ang))
                max_axis_err_deg = max(max_axis_err_deg, axis_err)

    missing_required: list[str] = []
    for req_canon in _REQUIRED_CORE_CANONICAL:
        target_name = canonical_to_target(req_canon, retarget_target) or req_canon
        if target_name not in present_names:
            missing_required.append(target_name)

    max_weight_err = 0.0
    if skin_weights is not None and gltf.meshes:
        prim = gltf.meshes[0].primitives[0]
        if prim.attributes.JOINTS_0 is None or prim.attributes.WEIGHTS_0 is None:
            raise ValueError("Skinned primitive missing JOINTS_0 or WEIGHTS_0 attribute.")
        j_arr = _read_accessor_array(gltf, bin_blob, int(prim.attributes.JOINTS_0))
        w_arr = _read_accessor_array(gltf, bin_blob, int(prim.attributes.WEIGHTS_0)).astype(
            np.float64
        )
        expected_w = skin_weights.prepare_export_weights(max_influences=4, prune_threshold=0.01)
        n_v = int(expected_w.weights.shape[0])
        if j_arr.shape[0] != n_v or w_arr.shape[0] != n_v:
            hierarchy_errors.append(
                f"Weight vertex count mismatch: GLB={w_arr.shape[0]}, expected={n_v}."
            )
        else:
            dense_glb = np.zeros((n_v, len(rig.bones)), dtype=np.float64)
            dense_exp = np.zeros((n_v, len(rig.bones)), dtype=np.float64)
            for k in range(4):
                np.add.at(dense_glb, (np.arange(n_v), j_arr[:, k]), w_arr[:, k])
            for k in range(expected_w.max_influences):
                np.add.at(
                    dense_exp,
                    (np.arange(n_v), expected_w.indices[:, k]),
                    expected_w.weights[:, k],
                )
            max_weight_err = float(np.max(np.abs(dense_glb - dense_exp)))

    passed = (
        len(flipped_bones) == 0
        and len(hierarchy_errors) == 0
        and len(missing_required) == 0
        and max_bind_err <= 1e-3
        and max_axis_err_deg <= 0.5
        and max_weight_err <= weight_tol
    )
    return EngineImportReport(
        engine=engine,
        passed=passed,
        bone_count=len(joint_node_indices),
        scale_factor=scale_factor,
        flipped_bones=flipped_bones,
        hierarchy_errors=hierarchy_errors,
        missing_required_bones=missing_required,
        max_bind_identity_error=max_bind_err,
        max_axis_alignment_error_deg=max_axis_err_deg,
        max_weight_error=max_weight_err,
    )

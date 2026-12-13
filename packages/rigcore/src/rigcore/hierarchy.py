"""Template-driven skeleton hierarchy, bone frames, and rule-based roll math (P3-10)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rigcore.schema import BoneRecord, Rig, RigProvenance, SkinBindingRef, TemplateName
from rigcore.templates.humanoid import get_template

_Vec3 = tuple[float, float, float]


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap any angle in degrees into the canonical half-open interval [-180, 180)."""
    wrapped = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    if math.isclose(wrapped, 180.0, abs_tol=1e-9):
        return -180.0
    return wrapped


def circular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Signed minimal angular difference (a_deg - b_deg) wrapped into [-180, 180)."""
    return wrap_angle_deg(a_deg - b_deg)


def _unit_vec(vec: NDArray[np.float64], fallback: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return fallback.copy()
    return np.asarray(vec / norm, dtype=np.float64)


def swing_from_y_matrix(unit_y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return proper 3x3 rotation (det=+1) mapping local +Y (0,1,0) onto unit_y."""
    u = _unit_vec(unit_y, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    if uy > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if uy < -1.0 + 1e-8:
        # Antiparallel (-Y): 180 deg rotation around Z gives det=+1 and preserves +Z forward.
        return np.diag([-1.0, -1.0, 1.0]).astype(np.float64)

    # Skew-symmetric matrix for v = (0, 1, 0) x u = (uz, 0, -ux).
    k = np.array(
        [
            [0.0, ux, 0.0],
            [-ux, 0.0, -uz],
            [0.0, uz, 0.0],
        ],
        dtype=np.float64,
    )
    return np.asarray(np.eye(3, dtype=np.float64) + k + (k @ k) / (1.0 + uy), dtype=np.float64)


def bone_world_rotation(
    head: _Vec3 | NDArray[np.floating[Any]] | NDArray[np.float64] | Sequence[float],
    tail: _Vec3 | NDArray[np.floating[Any]] | NDArray[np.float64] | Sequence[float],
    roll_deg: float = 0.0,
) -> NDArray[np.float64]:
    """Build proper 3x3 world rotation [x, y, z] for a bone (+Y along head->tail)."""
    h = np.asarray(head, dtype=np.float64)
    t = np.asarray(tail, dtype=np.float64)
    unit_y = _unit_vec(t - h, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    swing = swing_from_y_matrix(unit_y)

    rad = math.radians(float(roll_deg))
    c = math.cos(rad)
    s = math.sin(rad)
    twist = np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )
    return np.asarray(swing @ twist, dtype=np.float64)


def roll_from_bone_frame(
    head: _Vec3 | NDArray[np.float64] | Sequence[float],
    tail: _Vec3 | NDArray[np.float64] | Sequence[float],
    rot_mat: NDArray[np.float64],
) -> float:
    """Recover canonical roll angle in [-180, 180) from a 3x3 bone world rotation matrix."""
    h = np.asarray(head, dtype=np.float64)
    t = np.asarray(tail, dtype=np.float64)
    unit_y = _unit_vec(t - h, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    swing = swing_from_y_matrix(unit_y)
    x0 = swing[:, 0]
    z0 = swing[:, 2]
    z_axis = np.asarray(rot_mat[:3, 2], dtype=np.float64)
    rad = math.atan2(float(np.dot(z_axis, x0)), float(np.dot(z_axis, z0)))
    return wrap_angle_deg(math.degrees(rad))


def rotation_matrix_to_gltf_quat(rot_mat: NDArray[np.float64]) -> tuple[float, float, float, float]:
    """Convert a proper 3x3 rotation matrix to glTF [x, y, z, w] unit quaternion."""
    m = np.asarray(rot_mat, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (float(x / norm), float(y / norm), float(z / norm), float(w / norm))


def gltf_quat_to_rotation_matrix(quat_xyzw: Sequence[float]) -> NDArray[np.float64]:
    """Convert a glTF [x, y, z, w] quaternion into a 3x3 rotation matrix."""
    x, y, z, w = (
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
        float(quat_xyzw[3]),
    )
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _pole_for_bone(bone_name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (primary_pole, fallback_pole) in +Y-up/+Z-forward canonical coordinates."""
    if bone_name.startswith(("foot_", "toe_", "eye_")):
        return (
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
    # Spine, neck, head, jaw, arms, shoulders, hands, fingers, upper/lower legs align local +Z ~ +Z.
    return (
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )


def compute_rule_based_roll_deg(
    bone_name: str,
    head: _Vec3 | NDArray[np.float64] | Sequence[float],
    tail: _Vec3 | NDArray[np.float64] | Sequence[float],
) -> float:
    """Compute anatomical rest roll angle in [-180, 180) keeping local +Z bilaterally consistent."""
    h = np.asarray(head, dtype=np.float64)
    t = np.asarray(tail, dtype=np.float64)
    unit_y = _unit_vec(t - h, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    swing = swing_from_y_matrix(unit_y)

    primary, fallback = _pole_for_bone(bone_name)
    z_proj = primary - float(np.dot(primary, unit_y)) * unit_y
    if float(np.linalg.norm(z_proj)) <= 1e-4:
        z_proj = fallback - float(np.dot(fallback, unit_y)) * unit_y
    z_target = _unit_vec(z_proj, swing[:, 2])

    x0 = swing[:, 0]
    z0 = swing[:, 2]
    rad = math.atan2(float(np.dot(z_target, x0)), float(np.dot(z_target, z0)))
    return wrap_angle_deg(math.degrees(rad))


def apply_rule_based_rolls(
    rig: Rig,
    *,
    roll_residuals_deg: Mapping[str, float] | None = None,
) -> Rig:
    """Recompute rule-based rolls for every bone, adding optional learned residuals."""
    residuals = roll_residuals_deg or {}
    updated: list[BoneRecord] = []
    for bone in rig.bones:
        rule_roll = compute_rule_based_roll_deg(bone.name, bone.head, bone.tail)
        total_roll = wrap_angle_deg(rule_roll + float(residuals.get(bone.name, 0.0)))
        updated.append(bone.model_copy(update={"roll_deg": total_roll}))
    return rig.model_copy(update={"bones": updated})


def _ensure_min_bone_len(
    head: _Vec3,
    tail: _Vec3,
    *,
    min_len: float,
    fallback_dir: _Vec3,
) -> _Vec3:
    if math.dist(head, tail) >= min_len:
        return tail
    dx, dy, dz = tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]
    norm = math.hypot(dx, dy, dz)
    if norm <= 1e-8:
        fdx, fdy, fdz = fallback_dir
        fnorm = math.hypot(fdx, fdy, fdz)
        ux, uy, uz = (fdx / fnorm, fdy / fnorm, fdz / fnorm) if fnorm > 1e-8 else (0.0, 1.0, 0.0)
    else:
        ux, uy, uz = dx / norm, dy / norm, dz / norm
    return (head[0] + ux * min_len, head[1] + uy * min_len, head[2] + uz * min_len)


def build_template_hierarchy_rig(
    heads_world: NDArray[np.float64] | NDArray[np.float32],
    tails_world: NDArray[np.float64] | NDArray[np.float32],
    *,
    template: TemplateName = "H-Core",
    confidences: Sequence[float] | NDArray[np.float64] | None = None,
    roll_residuals_deg: Mapping[str, float] | Sequence[float] | NDArray[np.float64] | None = None,
    model_name: str = "template_hierarchy_solver",
    model_version: str = "1.0.0",
    input_sha256: str = "",
    min_bone_len: float = 0.004,
) -> Rig:
    """Build a template-driven Rig with enforced hierarchy and rule+residual roll angles."""
    tmpl = get_template(template)
    n_bones = tmpl.bone_count
    heads64 = np.asarray(heads_world, dtype=np.float64)
    tails64 = np.asarray(tails_world, dtype=np.float64)
    if heads64.shape != (n_bones, 3) or tails64.shape != (n_bones, 3):
        raise ValueError(
            f"Expected head/tail shapes ({n_bones}, 3) for '{template}', "
            f"got {heads64.shape} and {tails64.shape}."
        )

    bones: list[BoneRecord] = []
    for idx, spec in enumerate(tmpl.specs):
        h_pt: _Vec3 = (float(heads64[idx, 0]), float(heads64[idx, 1]), float(heads64[idx, 2]))
        raw_t: _Vec3 = (float(tails64[idx, 0]), float(tails64[idx, 1]), float(tails64[idx, 2]))
        fallback = (
            spec.default_tail[0] - spec.default_head[0],
            spec.default_tail[1] - spec.default_head[1],
            spec.default_tail[2] - spec.default_head[2],
        )
        t_pt = _ensure_min_bone_len(h_pt, raw_t, min_len=min_bone_len, fallback_dir=fallback)

        rule_roll = compute_rule_based_roll_deg(spec.name, h_pt, t_pt)
        if roll_residuals_deg is None:
            res_deg = 0.0
        elif isinstance(roll_residuals_deg, Mapping):
            res_deg = float(roll_residuals_deg.get(spec.name, 0.0))
        else:
            res_deg = float(roll_residuals_deg[idx])
        total_roll = wrap_angle_deg(rule_roll + res_deg)

        conf = 1.0 if confidences is None else float(np.clip(float(confidences[idx]), 0.0, 1.0))
        bones.append(
            BoneRecord(
                id=idx,
                name=spec.name,
                parent=spec.parent,
                head=h_pt,
                tail=t_pt,
                roll_deg=total_roll,
                confidence=conf,
            )
        )

    return Rig(
        template=template,
        bones=bones,
        skin=SkinBindingRef(max_influences=8, file="weights.npz"),
        provenance=RigProvenance(
            model=model_name,
            model_version=model_version,
            input_sha256=input_sha256,
        ),
    )


def compute_bone_local_transforms(
    rig: Rig,
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Compute per-bone (world_mats, parent_local_mats, inverse_bind_mats) as 4x4 arrays."""
    name_to_idx = {bone.name: idx for idx, bone in enumerate(rig.bones)}
    world_mats: list[NDArray[np.float64]] = []
    inv_bind_mats: list[NDArray[np.float64]] = []

    for bone in rig.bones:
        rot = bone_world_rotation(bone.head, bone.tail, bone.roll_deg)
        w_mat = np.eye(4, dtype=np.float64)
        w_mat[:3, :3] = rot
        w_mat[:3, 3] = np.asarray(bone.head, dtype=np.float64)
        world_mats.append(w_mat)

        ibm = np.eye(4, dtype=np.float64)
        ibm[:3, :3] = rot.T
        ibm[:3, 3] = -(rot.T @ w_mat[:3, 3])
        inv_bind_mats.append(ibm)

    local_mats: list[NDArray[np.float64]] = []
    for idx, bone in enumerate(rig.bones):
        if bone.parent is None:
            local_mats.append(world_mats[idx].copy())
        else:
            p_idx = name_to_idx[bone.parent]
            local_mats.append(np.asarray(inv_bind_mats[p_idx] @ world_mats[idx], dtype=np.float64))

    return world_mats, local_mats, inv_bind_mats

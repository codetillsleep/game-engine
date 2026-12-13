"""Canonicalize heterogeneous ground-truth rigs onto H-Core / H-Full templates (P3-02)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from rigcore.retarget.maps import target_to_canonical
from rigcore.schema import (
    BoneRecord,
    Rig,
    RigProvenance,
    SkinBindingRef,
    SparseSkinWeights,
    TemplateName,
)
from rigcore.templates.humanoid import RigTemplate, get_template


class RejectionCode(StrEnum):
    """Machine-readable reason codes when an asset cannot canonicalize safely."""

    EMPTY_SKELETON = "EMPTY_SKELETON"
    CYCLIC_HIERARCHY = "CYCLIC_HIERARCHY"
    NON_FINITE_TRANSFORMS = "NON_FINITE_TRANSFORMS"
    UNMAPPABLE_NAMING = "UNMAPPABLE_NAMING"
    DUPLICATE_CANONICAL_CONFLICT = "DUPLICATE_CANONICAL_CONFLICT"
    INCONSISTENT_HIERARCHY = "INCONSISTENT_HIERARCHY"
    ASYMMETRIC_OR_BROKEN_SIDEDNESS = "ASYMMETRIC_OR_BROKEN_SIDEDNESS"
    INVALID_BONE_LENGTHS = "INVALID_BONE_LENGTHS"
    INVALID_SKIN_WEIGHTS = "INVALID_SKIN_WEIGHTS"


@dataclass(frozen=True)
class SourceRig:
    """Extracted raw skeleton + optional skin binding from an ingested ground-truth asset."""

    asset_id: str
    bone_names: list[str]
    bone_parents: NDArray[np.int32]
    rest_matrices: NDArray[np.float32]
    skin_idx: NDArray[np.int32] | None = None
    skin_w: NDArray[np.float32] | None = None
    input_sha256: str = ""
    source_convention: str = "auto"


@dataclass(frozen=True)
class CanonicalizationResult:
    """Outcome of canonicalizing one SourceRig onto H-Core or H-Full."""

    asset_id: str
    accepted: bool
    rig: Rig | None = None
    skin_weights: SparseSkinWeights | None = None
    rejection_code: RejectionCode | None = None
    rejection_reason: str | None = None
    source_to_canonical: dict[str, str] = field(default_factory=dict)
    synthesized_bones: list[str] = field(default_factory=list)
    unmapped_rolled_up: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchCanonicalizationReport:
    """Aggregate report over a batch of ground-truth rigs."""

    accepted: list[CanonicalizationResult]
    rejected: list[CanonicalizationResult]
    rejection_counts: dict[str, int]


def _reject(
    asset_id: str,
    code: RejectionCode,
    reason: str,
) -> CanonicalizationResult:
    return CanonicalizationResult(
        asset_id=asset_id,
        accepted=False,
        rejection_code=code,
        rejection_reason=reason,
    )


def _is_ancestor(ancestor: int, node: int, parents: NDArray[np.int32]) -> bool:
    curr = int(parents[node])
    while curr >= 0:
        if curr == ancestor:
            return True
        curr = int(parents[curr])
    return False


def _compute_roll_deg(
    rest_matrix: NDArray[np.float32] | None,
    head: tuple[float, float, float],
    tail: tuple[float, float, float],
) -> float:
    if rest_matrix is None:
        return 0.0
    axis = np.asarray(tail, dtype=np.float64) - np.asarray(head, dtype=np.float64)
    axis_len = float(np.linalg.norm(axis))
    if axis_len <= 1e-8:
        return 0.0
    y_axis = axis / axis_len

    ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(y_axis, ref_up))) > 0.98:
        ref_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_ref = np.cross(ref_up, y_axis)
    x_ref /= max(float(np.linalg.norm(x_ref)), 1e-8)
    z_ref = np.cross(y_axis, x_ref)

    mat_z = np.asarray(rest_matrix[:3, 2], dtype=np.float64)
    mat_z_proj = mat_z - float(np.dot(mat_z, y_axis)) * y_axis
    proj_len = float(np.linalg.norm(mat_z_proj))
    if proj_len <= 1e-6:
        return 0.0
    mat_z_proj /= proj_len
    angle_rad = math.atan2(float(np.dot(mat_z_proj, x_ref)), float(np.dot(mat_z_proj, z_ref)))
    return float(math.degrees(angle_rad))


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.dist(a, b)


def _add_vec(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    scale: float = 1.0,
) -> tuple[float, float, float]:
    return (a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale)


def _lerp(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _unit_dir(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    fallback: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[float, float, float]:
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    norm = math.hypot(dx, dy, dz)
    if norm <= 1e-8:
        return fallback
    return (dx / norm, dy / norm, dz / norm)


def canonicalize_ground_truth_rig(
    source: SourceRig,
    *,
    template: TemplateName = "H-Core",
    allow_template_fallback: bool = False,
) -> CanonicalizationResult:
    """Validate and canonicalize a raw source rig onto H-Core or H-Full (or reject with reason)."""
    num_src = len(source.bone_names)
    if num_src == 0:
        return _reject(
            source.asset_id, RejectionCode.EMPTY_SKELETON, "Source rig has zero bones."
        )

    parents = np.asarray(source.bone_parents, dtype=np.int32)
    rest = np.asarray(source.rest_matrices, dtype=np.float32)
    if parents.shape != (num_src,):
        return _reject(
            source.asset_id,
            RejectionCode.CYCLIC_HIERARCHY,
            f"bone_parents shape {parents.shape} != ({num_src},).",
        )
    if rest.shape != (num_src, 4, 4):
        return _reject(
            source.asset_id,
            RejectionCode.NON_FINITE_TRANSFORMS,
            f"rest_matrices shape {rest.shape} != ({num_src}, 4, 4).",
        )
    if not np.all(np.isfinite(rest)):
        return _reject(
            source.asset_id,
            RejectionCode.NON_FINITE_TRANSFORMS,
            "rest_matrices contain NaN or Inf values.",
        )

    for idx in range(num_src):
        p = int(parents[idx])
        if p < -1 or p >= num_src or p == idx:
            return _reject(
                source.asset_id,
                RejectionCode.CYCLIC_HIERARCHY,
                f"Invalid parent index {p} on source bone {idx} ('{source.bone_names[idx]}').",
            )
    for idx in range(num_src):
        curr = idx
        steps = 0
        while curr >= 0:
            steps += 1
            if steps > num_src:
                return _reject(
                    source.asset_id,
                    RejectionCode.CYCLIC_HIERARCHY,
                    f"Cycle detected in hierarchy reaching bone {idx}.",
                )
            curr = int(parents[curr])

    # Resolve source bone names onto canonical names.
    canon_to_src: dict[str, int] = {}
    src_to_canon: dict[int, str] = {}
    for idx, raw_name in enumerate(source.bone_names):
        canon = target_to_canonical(raw_name)
        if canon is None:
            continue
        existing = canon_to_src.get(canon)
        if existing is None:
            canon_to_src[canon] = idx
            src_to_canon[idx] = canon
        else:
            # Ancestor/descendant multi-bone segment chains keep closer-to-root parent;
            # independent unrelated branches claiming the same canonical bone are rejected.
            if _is_ancestor(existing, idx, parents):
                continue
            if _is_ancestor(idx, existing, parents):
                del src_to_canon[existing]
                canon_to_src[canon] = idx
                src_to_canon[idx] = canon
            else:
                return _reject(
                    source.asset_id,
                    RejectionCode.DUPLICATE_CANONICAL_CONFLICT,
                    f"Source bones '{source.bone_names[existing]}' and '{raw_name}' both map to "
                    f"'{canon}' without ancestor-descendant relation.",
                )

    chosen_template_name: TemplateName = template
    tmpl: RigTemplate = get_template(chosen_template_name)
    missing_req = [b for b in tmpl.required_bones if b not in canon_to_src]
    if missing_req and chosen_template_name == "H-Full" and allow_template_fallback:
        chosen_template_name = "H-Core"
        tmpl = get_template("H-Core")
        missing_req = [b for b in tmpl.required_bones if b not in canon_to_src]

    if missing_req:
        return _reject(
            source.asset_id,
            RejectionCode.UNMAPPABLE_NAMING,
            f"Missing required {chosen_template_name} bone(s): {', '.join(missing_req[:8])}.",
        )

    # Filter mapped bones down to chosen template (extra bones roll up via parent chain).
    tmpl_bone_set = set(tmpl.bone_names)
    src_to_tmpl_canon = {
        idx: cname for idx, cname in src_to_canon.items() if cname in tmpl_bone_set
    }
    tmpl_canon_to_src = {cname: idx for idx, cname in src_to_tmpl_canon.items()}

    # Validate parent-child consistency along the template ancestor chains.
    for src_idx, canon_name in src_to_tmpl_canon.items():
        curr_p = int(parents[src_idx])
        nearest_mapped_parent: str | None = None
        while curr_p >= 0:
            if curr_p in src_to_tmpl_canon:
                nearest_mapped_parent = src_to_tmpl_canon[curr_p]
                break
            curr_p = int(parents[curr_p])

        if canon_name == "hips":
            if nearest_mapped_parent is not None:
                return _reject(
                    source.asset_id,
                    RejectionCode.INCONSISTENT_HIERARCHY,
                    f"Root 'hips' cannot descend from '{nearest_mapped_parent}'.",
                )
        else:
            valid_ancestors = tmpl.ancestors_of(canon_name)
            if nearest_mapped_parent is None or nearest_mapped_parent not in valid_ancestors:
                return _reject(
                    source.asset_id,
                    RejectionCode.INCONSISTENT_HIERARCHY,
                    f"Bone '{canon_name}' has invalid mapped ancestor '{nearest_mapped_parent}'.",
                )

    def _head_pos(src_idx: int) -> tuple[float, float, float]:
        p = rest[src_idx, :3, 3]
        return (float(p[0]), float(p[1]), float(p[2]))

    # Bilateral L/R sidedness check around pelvis axis.
    hips_p = _head_pos(tmpl_canon_to_src["hips"])
    leg_l = _head_pos(tmpl_canon_to_src["upper_leg_L"])
    leg_r = _head_pos(tmpl_canon_to_src["upper_leg_R"])
    leg_lat = np.asarray(leg_l, dtype=np.float64) - np.asarray(leg_r, dtype=np.float64)
    leg_lat_norm = float(np.linalg.norm(leg_lat))
    if leg_lat_norm <= 1e-4:
        return _reject(
            source.asset_id,
            RejectionCode.ASYMMETRIC_OR_BROKEN_SIDEDNESS,
            "Left and right upper legs are coincident.",
        )
    lat_dir = leg_lat / leg_lat_norm

    hips_arr = np.asarray(hips_p, dtype=np.float64)
    if float(np.dot(np.asarray(leg_l) - hips_arr, lat_dir)) <= 0.0 or (
        float(np.dot(np.asarray(leg_r) - hips_arr, lat_dir)) >= 0.0
    ):
        return _reject(
            source.asset_id,
            RejectionCode.ASYMMETRIC_OR_BROKEN_SIDEDNESS,
            "Legs do not lie on opposite sides of hips.",
        )

    for left_name, right_name in tmpl.mirror_pairs():
        if left_name in tmpl_canon_to_src and right_name in tmpl_canon_to_src:
            pl = np.asarray(_head_pos(tmpl_canon_to_src[left_name]), dtype=np.float64)
            pr = np.asarray(_head_pos(tmpl_canon_to_src[right_name]), dtype=np.float64)
            pair_lat = float(np.dot(pl - pr, lat_dir))
            if left_name.startswith("eye_"):
                if pair_lat <= 1e-4:
                    return _reject(
                        source.asset_id,
                        RejectionCode.ASYMMETRIC_OR_BROKEN_SIDEDNESS,
                        "Eye L/R pair is swapped or coincident.",
                    )
            elif pair_lat <= 1e-4:
                return _reject(
                    source.asset_id,
                    RejectionCode.ASYMMETRIC_OR_BROKEN_SIDEDNESS,
                    f"Mirror pair '{left_name}' / '{right_name}' is swapped or collapsed.",
                )

    head_p = _head_pos(tmpl_canon_to_src["head"])
    char_up = _unit_dir(hips_p, head_p, (0.0, 1.0, 0.0))
    torso_len = max(_dist(hips_p, head_p), 0.1)
    # Derive character forward vector (+Z) orthogonal to lat_dir and char_up.
    lat_tup = (float(lat_dir[0]), float(lat_dir[1]), float(lat_dir[2]))
    fwd_arr = np.cross(np.asarray(lat_tup, dtype=np.float64), np.asarray(char_up, dtype=np.float64))
    fwd_norm = float(np.linalg.norm(fwd_arr))
    char_fwd = (
        (float(fwd_arr[0] / fwd_norm), float(fwd_arr[1] / fwd_norm), float(fwd_arr[2] / fwd_norm))
        if fwd_norm > 1e-6
        else (0.0, 0.0, 1.0)
    )
    if float(np.dot(char_fwd, (0.0, 0.0, 1.0))) < -0.5:
        char_fwd = (-char_fwd[0], -char_fwd[1], -char_fwd[2])

    # Compute heads for observed bones, then synthesize missing optional bones.
    heads: dict[str, tuple[float, float, float]] = {
        cname: _head_pos(sidx) for cname, sidx in tmpl_canon_to_src.items()
    }
    synthesized: list[str] = []

    if "upper_chest" not in heads:
        heads["upper_chest"] = _lerp(heads["chest"], heads["neck"], 0.55)
        synthesized.append("upper_chest")

    for side_tag in ("L", "R"):
        sh_name = f"shoulder_{side_tag}"
        ua_name = f"upper_arm_{side_tag}"
        la_name = f"lower_arm_{side_tag}"
        ha_name = f"hand_{side_tag}"
        ul_name = f"upper_leg_{side_tag}"
        ll_name = f"lower_leg_{side_tag}"
        ft_name = f"foot_{side_tag}"
        toe_name = f"toe_{side_tag}"
        eye_name = f"eye_{side_tag}"

        if sh_name not in heads:
            heads[sh_name] = _lerp(heads["upper_chest"], heads[ua_name], 0.35)
            synthesized.append(sh_name)
        if toe_name not in heads:
            leg_scale = max(_dist(heads[ll_name], heads[ft_name]), 0.1)
            foot_dir = _unit_dir(
                (heads[ft_name][0], heads[ft_name][1], heads[ft_name][2]),
                (
                    heads[ft_name][0] + char_fwd[0] * 0.12,
                    heads[ft_name][1] - leg_scale * 0.14,
                    heads[ft_name][2] + char_fwd[2] * 0.12,
                ),
                char_fwd,
            )
            heads[toe_name] = _add_vec(heads[ft_name], foot_dir, leg_scale * 0.30)
            synthesized.append(toe_name)
        if eye_name not in heads:
            sign = 1.0 if side_tag == "L" else -1.0
            eye_offset = _add_vec(
                _add_vec(heads["head"], char_up, torso_len * 0.14),
                lat_tup,
                sign * torso_len * 0.055,
            )
            heads[eye_name] = _add_vec(eye_offset, char_fwd, torso_len * 0.14)
            synthesized.append(eye_name)

        # H-Full optional twist bones & jaw if present in template
        if f"upper_arm_twist_{side_tag}" in tmpl_bone_set and (
            f"upper_arm_twist_{side_tag}" not in heads
        ):
            heads[f"upper_arm_twist_{side_tag}"] = _lerp(heads[ua_name], heads[la_name], 0.5)
            synthesized.append(f"upper_arm_twist_{side_tag}")
        if f"lower_arm_twist_{side_tag}" in tmpl_bone_set and (
            f"lower_arm_twist_{side_tag}" not in heads
        ):
            heads[f"lower_arm_twist_{side_tag}"] = _lerp(heads[la_name], heads[ha_name], 0.5)
            synthesized.append(f"lower_arm_twist_{side_tag}")
        if f"upper_leg_twist_{side_tag}" in tmpl_bone_set and (
            f"upper_leg_twist_{side_tag}" not in heads
        ):
            heads[f"upper_leg_twist_{side_tag}"] = _lerp(heads[ul_name], heads[ll_name], 0.5)
            synthesized.append(f"upper_leg_twist_{side_tag}")
        if f"lower_leg_twist_{side_tag}" in tmpl_bone_set and (
            f"lower_leg_twist_{side_tag}" not in heads
        ):
            heads[f"lower_leg_twist_{side_tag}"] = _lerp(heads[ll_name], heads[ft_name], 0.5)
            synthesized.append(f"lower_leg_twist_{side_tag}")

    if "jaw" in tmpl_bone_set and "jaw" not in heads:
        jaw_base = _add_vec(heads["head"], char_up, torso_len * 0.05)
        heads["jaw"] = _add_vec(jaw_base, char_fwd, torso_len * 0.05)
        synthesized.append("jaw")

    # Compute tails cleanly from primary children or anatomical extensions.
    primary_child_override: dict[str, str] = {
        "hips": "spine",
        "spine": "chest",
        "chest": "upper_chest",
        "upper_chest": "neck",
        "neck": "head",
        "shoulder_L": "upper_arm_L",
        "shoulder_R": "upper_arm_R",
        "upper_arm_L": "lower_arm_L",
        "upper_arm_R": "lower_arm_R",
        "lower_arm_L": "hand_L",
        "lower_arm_R": "hand_R",
        "upper_leg_L": "lower_leg_L",
        "upper_leg_R": "lower_leg_R",
        "lower_leg_L": "foot_L",
        "lower_leg_R": "foot_R",
        "foot_L": "toe_L",
        "foot_R": "toe_R",
    }

    tails: dict[str, tuple[float, float, float]] = {}
    for spec in tmpl.specs:
        cname = spec.name
        h = heads[cname]
        p_child = primary_child_override.get(cname)
        if p_child and p_child in heads:
            tails[cname] = heads[p_child]
            continue

        direct_children = [ch for ch in tmpl.children_of(cname) if ch in heads]
        if direct_children:
            mean_pt = tuple(
                sum(heads[ch][axis] for ch in direct_children) / len(direct_children)
                for axis in range(3)
            )
            tails[cname] = (mean_pt[0], mean_pt[1], mean_pt[2])
            continue

        # Leaf bone tail extrapolation.
        if cname == "head":
            tails[cname] = _add_vec(h, char_up, max(torso_len * 0.30, 0.05))
        elif cname in ("eye_L", "eye_R"):
            tails[cname] = _add_vec(h, char_fwd, max(torso_len * 0.06, 0.02))
        elif cname == "jaw":
            tails[cname] = _add_vec(
                _add_vec(h, char_fwd, max(torso_len * 0.10, 0.03)),
                char_up,
                -max(torso_len * 0.05, 0.015),
            )
        elif cname in ("hand_L", "hand_R"):
            parent_arm = "lower_arm_L" if cname.endswith("_L") else "lower_arm_R"
            arm_len = max(_dist(heads[parent_arm], h), 0.05)
            h_dir = _unit_dir(heads[parent_arm], h, lat_tup)
            tails[cname] = _add_vec(h, h_dir, arm_len * 0.32)
        elif cname in ("toe_L", "toe_R"):
            parent_ft = "foot_L" if cname.endswith("_L") else "foot_R"
            ft_len = max(_dist(heads[parent_ft], h), 0.03)
            t_dir = _unit_dir(heads[parent_ft], h, char_fwd)
            tails[cname] = _add_vec(h, t_dir, ft_len * 0.65)
        elif cname.startswith("upper_arm_twist_"):
            tails[cname] = heads[f"lower_arm_{cname[-1]}"]
        elif cname.startswith("lower_arm_twist_"):
            tails[cname] = heads[f"hand_{cname[-1]}"]
        elif cname.startswith("upper_leg_twist_"):
            tails[cname] = heads[f"lower_leg_{cname[-1]}"]
        elif cname.startswith("lower_leg_twist_"):
            tails[cname] = heads[f"foot_{cname[-1]}"]
        elif spec.parent and spec.parent in heads:
            p_head = heads[spec.parent]
            p_len = max(_dist(p_head, h), 0.015)
            f_dir = _unit_dir(p_head, h, lat_tup)
            tails[cname] = _add_vec(h, f_dir, p_len * 0.75)
        else:
            tails[cname] = _add_vec(h, char_up, 0.05)

    for spec in tmpl.specs:
        blen = _dist(heads[spec.name], tails[spec.name])
        if blen <= 1e-4:
            return _reject(
                source.asset_id,
                RejectionCode.INVALID_BONE_LENGTHS,
                f"Bone '{spec.name}' has degenerate length {blen:.6f}m.",
            )

    bone_records: list[BoneRecord] = []
    canon_to_id: dict[str, int] = {}
    for idx, spec in enumerate(tmpl.specs):
        cname = spec.name
        canon_to_id[cname] = idx
        src_idx_opt = tmpl_canon_to_src.get(cname)
        rest_mat = rest[src_idx_opt] if src_idx_opt is not None else None
        roll_deg = _compute_roll_deg(rest_mat, heads[cname], tails[cname])
        conf = 1.0 if src_idx_opt is not None else 0.8
        bone_records.append(
            BoneRecord(
                id=idx,
                name=cname,
                parent=spec.parent,
                head=heads[cname],
                tail=tails[cname],
                roll_deg=roll_deg,
                confidence=conf,
            )
        )

    # Remap and roll up sparse skin weights if provided.
    unmapped_rolled_up: dict[str, str] = {}
    src_to_canon_id: list[int] = [0] * num_src
    hips_id = canon_to_id["hips"]

    for idx, raw_name in enumerate(source.bone_names):
        if idx in src_to_tmpl_canon:
            src_to_canon_id[idx] = canon_to_id[src_to_tmpl_canon[idx]]
            continue
        curr_p = int(parents[idx])
        rolled_cname = "hips"
        while curr_p >= 0:
            if curr_p in src_to_tmpl_canon:
                rolled_cname = src_to_tmpl_canon[curr_p]
                break
            curr_p = int(parents[curr_p])
        src_to_canon_id[idx] = canon_to_id.get(rolled_cname, hips_id)
        unmapped_rolled_up[raw_name] = rolled_cname

    skin_weights_out: SparseSkinWeights | None = None
    skin_max_inf = 8
    if (source.skin_idx is None) != (source.skin_w is None):
        return _reject(
            source.asset_id,
            RejectionCode.INVALID_SKIN_WEIGHTS,
            "skin_idx and skin_w must both be provided or both None.",
        )

    if source.skin_idx is not None and source.skin_w is not None:
        s_idx = np.asarray(source.skin_idx, dtype=np.int32)
        s_w = np.asarray(source.skin_w, dtype=np.float32)
        if s_idx.ndim != 2 or s_idx.shape != s_w.shape or s_idx.shape[0] == 0:
            return _reject(
                source.asset_id,
                RejectionCode.INVALID_SKIN_WEIGHTS,
                f"Invalid skin array shapes idx={s_idx.shape}, w={s_w.shape}.",
            )
        if not np.all(np.isfinite(s_w)) or bool(np.any(s_w < -1e-7)):
            return _reject(
                source.asset_id,
                RejectionCode.INVALID_SKIN_WEIGHTS,
                "Skin weights contain NaN, Inf, or negative values.",
            )
        n_verts, k_in = s_idx.shape
        if np.any((s_w > 0.0) & ((s_idx < 0) | (s_idx >= num_src))):
            return _reject(
                source.asset_id,
                RejectionCode.INVALID_SKIN_WEIGHTS,
                "Skin weights reference out-of-range source bone index.",
            )

        k_out = min(8, max(1, k_in))
        skin_max_inf = k_out
        out_idx = np.zeros((n_verts, k_out), dtype=np.int32)
        out_w = np.zeros((n_verts, k_out), dtype=np.float32)

        for vi in range(n_verts):
            agg: dict[int, float] = {}
            for slot in range(k_in):
                w_val = float(s_w[vi, slot])
                if w_val <= 1e-8:
                    continue
                src_b = int(s_idx[vi, slot])
                c_id = src_to_canon_id[src_b]
                agg[c_id] = agg.get(c_id, 0.0) + w_val

            total = sum(agg.values())
            if total <= 1e-6:
                return _reject(
                    source.asset_id,
                    RejectionCode.INVALID_SKIN_WEIGHTS,
                    f"Vertex {vi} has zero total skin weight.",
                )

            ranked = sorted(agg.items(), key=lambda pair: (-pair[1], pair[0]))[:k_out]
            kept_total = sum(val for _, val in ranked)
            for slot, (c_id, val) in enumerate(ranked):
                out_idx[vi, slot] = c_id
                out_w[vi, slot] = float(val / kept_total)

        skin_weights_out = SparseSkinWeights(
            indices=np.ascontiguousarray(out_idx, dtype=np.int32),
            weights=np.ascontiguousarray(out_w, dtype=np.float32),
        )
        skin_weights_out.validate(len(bone_records))

    rig = Rig(
        template=chosen_template_name,
        bones=bone_records,
        skin=SkinBindingRef(max_influences=skin_max_inf),
        provenance=RigProvenance(
            model="ground_truth_canonicalizer",
            model_version="1.0.0",
            input_sha256=source.input_sha256,
        ),
    )

    return CanonicalizationResult(
        asset_id=source.asset_id,
        accepted=True,
        rig=rig,
        skin_weights=skin_weights_out,
        source_to_canonical={
            source.bone_names[idx]: cname for idx, cname in src_to_tmpl_canon.items()
        },
        synthesized_bones=synthesized,
        unmapped_rolled_up=unmapped_rolled_up,
    )


def canonicalize_rig_batch(
    sources: list[SourceRig],
    *,
    template: TemplateName = "H-Core",
    allow_template_fallback: bool = False,
) -> BatchCanonicalizationReport:
    """Canonicalize a batch of ground-truth rigs, returning accepted + itemized rejections."""
    accepted: list[CanonicalizationResult] = []
    rejected: list[CanonicalizationResult] = []
    counts: dict[str, int] = {}

    for src in sources:
        res = canonicalize_ground_truth_rig(
            src,
            template=template,
            allow_template_fallback=allow_template_fallback,
        )
        if res.accepted:
            accepted.append(res)
        else:
            rejected.append(res)
            code_key = str(res.rejection_code or "UNKNOWN")
            counts[code_key] = counts.get(code_key, 0) + 1

    return BatchCanonicalizationReport(
        accepted=accepted,
        rejected=rejected,
        rejection_counts=counts,
    )

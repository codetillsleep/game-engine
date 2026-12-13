"""Landmark-fitted humanoid template joint solver (P3-03, P3-M2 classical baseline)."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from rigcore.hierarchy import apply_rule_based_rolls
from rigcore.schema import BoneRecord, Rig, RigProvenance, SkinBindingRef, TemplateName
from rigcore.templates.humanoid import get_template

# Exact 22 canonical humanoid landmarks from AI_3D_PLATFORM.prd Section 5.3.
REQUIRED_LANDMARK_IDS: tuple[str, ...] = (
    "head_top",
    "chin",
    "neck_base",
    "shoulder_L",
    "shoulder_R",
    "elbow_L",
    "elbow_R",
    "wrist_L",
    "wrist_R",
    "hand_tip_L",
    "hand_tip_R",
    "chest",
    "mid_spine",
    "pelvis",
    "hip_L",
    "hip_R",
    "knee_L",
    "knee_R",
    "ankle_L",
    "ankle_R",
    "toe_L",
    "toe_R",
)

_Vec3 = tuple[float, float, float]


def _add(a: _Vec3, b: _Vec3, scale: float = 1.0) -> _Vec3:
    return (a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale)


def _lerp(a: _Vec3, b: _Vec3, t: float) -> _Vec3:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _sub(a: _Vec3, b: _Vec3) -> _Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _unit(v: _Vec3, fallback: _Vec3 = (0.0, 1.0, 0.0)) -> _Vec3:
    norm = math.hypot(v[0], v[1], v[2])
    if norm <= 1e-8:
        return fallback
    return (v[0] / norm, v[1] / norm, v[2] / norm)


def _ensure_min_length(head: _Vec3, tail: _Vec3, min_len: float, fallback_dir: _Vec3) -> _Vec3:
    if math.dist(head, tail) >= min_len:
        return tail
    direction = _unit(_sub(tail, head), fallback_dir)
    return _add(head, direction, min_len)


def _symmetrize_landmarks(pts: dict[str, _Vec3]) -> dict[str, _Vec3]:
    out = dict(pts)
    cx = out["pelvis"][0]
    for base in ("shoulder", "elbow", "wrist", "hand_tip", "hip", "knee", "ankle", "toe"):
        lid = f"{base}_L"
        rid = f"{base}_R"
        pl = out[lid]
        pr = out[rid]
        lx = pl[0] - cx
        rx = pr[0] - cx
        if lx * rx < 0.0:
            max_abs = max(abs(lx), abs(rx), 1e-4)
            if abs(abs(lx) - abs(rx)) / max_abs <= 0.15:
                sign_l = 1.0 if lx >= 0.0 else -1.0
                avg_abs_x = 0.5 * (abs(lx) + abs(rx))
                avg_y = 0.5 * (pl[1] + pr[1])
                avg_z = 0.5 * (pl[2] + pr[2])
                out[lid] = (cx + sign_l * avg_abs_x, avg_y, avg_z)
                out[rid] = (cx - sign_l * avg_abs_x, avg_y, avg_z)
    return out


def fit_template_joints_from_landmarks(
    landmarks: Mapping[str, tuple[float, float, float] | list[float]],
    *,
    landmark_confidences: Mapping[str, float] | None = None,
    vertices: NDArray[np.float32] | NDArray[np.float64] | None = None,
    template: TemplateName = "H-Core",
    enforce_symmetry: bool = True,
    input_sha256: str = "",
) -> Rig:
    """Fit canonical H-Core (24) or H-Full (63) joints from the 22 PRD landmarks."""
    missing = [lid for lid in REQUIRED_LANDMARK_IDS if lid not in landmarks]
    if missing:
        raise ValueError(f"Missing required landmarks: {', '.join(missing[:6])}.")

    pts: dict[str, _Vec3] = {}
    for lid in REQUIRED_LANDMARK_IDS:
        raw = landmarks[lid]
        if len(raw) != 3:
            raise ValueError(f"Landmark '{lid}' must have 3 coordinates.")
        coord = (float(raw[0]), float(raw[1]), float(raw[2]))
        if not all(math.isfinite(c) for c in coord):
            raise ValueError(f"Landmark '{lid}' contains non-finite coordinates.")
        pts[lid] = coord

    if enforce_symmetry:
        pts = _symmetrize_landmarks(pts)

    confs = dict(landmark_confidences or {})
    tmpl = get_template(template)

    pelvis = pts["pelvis"]
    mid_spine = pts["mid_spine"]
    chest = pts["chest"]
    neck_base = pts["neck_base"]
    chin = pts["chin"]
    head_top = pts["head_top"]

    char_height = max(
        head_top[1] - min(pts["ankle_L"][1], pts["ankle_R"][1], pts["toe_L"][1], pts["toe_R"][1]),
        0.25,
    )
    min_bone_len = max(char_height * 0.008, 0.004)
    up_dir = _unit(_sub(head_top, pelvis), (0.0, 1.0, 0.0))

    # Determine left (+X) vs front (+Z) orientation robustly from landmark frame.
    lat_dir = _unit(_sub(pts["hip_L"], pts["hip_R"]), (1.0, 0.0, 0.0))
    fwd_raw = (
        lat_dir[1] * up_dir[2] - lat_dir[2] * up_dir[1],
        lat_dir[2] * up_dir[0] - lat_dir[0] * up_dir[2],
        lat_dir[0] * up_dir[1] - lat_dir[1] * up_dir[0],
    )
    fwd_dir = _unit(fwd_raw, (0.0, 0.0, 1.0))
    if (
        fwd_dir[0] * 0.0 + fwd_dir[1] * 0.0 + fwd_dir[2] * 1.0
    ) < -0.5:
        fwd_dir = (-fwd_dir[0], -fwd_dir[1], -fwd_dir[2])

    # Spine chain
    hips_head = pelvis
    hips_tail = _ensure_min_length(
        hips_head, _lerp(pelvis, mid_spine, 0.45), min_bone_len, up_dir
    )
    spine_head = hips_tail
    spine_tail = _ensure_min_length(spine_head, mid_spine, min_bone_len, up_dir)
    chest_head = spine_tail
    chest_tail = _ensure_min_length(chest_head, chest, min_bone_len, up_dir)
    upper_chest_head = chest_tail
    upper_chest_tail = _ensure_min_length(upper_chest_head, neck_base, min_bone_len, up_dir)
    neck_head = upper_chest_tail
    head_center_base = _lerp(neck_base, chin, 0.45)
    head_base_est = (
        head_center_base[0],
        max(chin[1], neck_base[1] + char_height * 0.03),
        0.5 * (neck_base[2] + chin[2]),
    )
    neck_tail = _ensure_min_length(neck_head, head_base_est, min_bone_len, up_dir)
    head_head = neck_tail
    head_tail = _ensure_min_length(head_head, head_top, min_bone_len, up_dir)

    segments: dict[str, tuple[_Vec3, _Vec3]] = {
        "hips": (hips_head, hips_tail),
        "spine": (spine_head, spine_tail),
        "chest": (chest_head, chest_tail),
        "upper_chest": (upper_chest_head, upper_chest_tail),
        "neck": (neck_head, neck_tail),
        "head": (head_head, head_tail),
    }

    head_len = max(math.dist(head_head, head_tail), 0.05)
    for side in ("L", "R"):
        sign = 1.0 if side == "L" else -1.0
        eye_h = _add(
            _add(_lerp(head_head, head_tail, 0.52), lat_dir, sign * head_len * 0.22),
            fwd_dir,
            head_len * 0.35,
        )
        eye_t = _add(eye_h, fwd_dir, max(head_len * 0.16, min_bone_len))
        segments[f"eye_{side}"] = (eye_h, eye_t)

        # Arms
        sh_anchor = pts[f"shoulder_{side}"]
        elbow = pts[f"elbow_{side}"]
        wrist = pts[f"wrist_{side}"]
        hand_tip = pts[f"hand_tip_{side}"]

        sh_head = _lerp(upper_chest_head, sh_anchor, 0.28)
        sh_tail = _ensure_min_length(
            sh_head, sh_anchor, min_bone_len, (sign * lat_dir[0], lat_dir[1], lat_dir[2])
        )
        ua_head = sh_tail
        ua_tail = _ensure_min_length(ua_head, elbow, min_bone_len, _unit(_sub(hand_tip, sh_anchor)))
        la_head = ua_tail
        la_tail = _ensure_min_length(la_head, wrist, min_bone_len, _unit(_sub(hand_tip, elbow)))
        ha_head = la_tail
        ha_tail = _ensure_min_length(
            ha_head, _lerp(wrist, hand_tip, 0.55), min_bone_len, _unit(_sub(hand_tip, wrist))
        )
        segments[f"shoulder_{side}"] = (sh_head, sh_tail)
        segments[f"upper_arm_{side}"] = (ua_head, ua_tail)
        segments[f"lower_arm_{side}"] = (la_head, la_tail)
        segments[f"hand_{side}"] = (ha_head, ha_tail)

        # Legs
        hip = pts[f"hip_{side}"]
        knee = pts[f"knee_{side}"]
        ankle = pts[f"ankle_{side}"]
        toe = pts[f"toe_{side}"]

        down_dir = (-up_dir[0], -up_dir[1], -up_dir[2])
        ul_head = hip
        ul_tail = _ensure_min_length(ul_head, knee, min_bone_len, down_dir)
        ll_head = ul_tail
        ll_tail = _ensure_min_length(ll_head, ankle, min_bone_len, down_dir)
        ft_head = ll_tail
        ft_tail = _ensure_min_length(ft_head, _lerp(ankle, toe, 0.65), min_bone_len, fwd_dir)
        toe_head = ft_tail
        toe_tail = _ensure_min_length(toe_head, toe, min_bone_len, fwd_dir)
        segments[f"upper_leg_{side}"] = (ul_head, ul_tail)
        segments[f"lower_leg_{side}"] = (ll_head, ll_tail)
        segments[f"foot_{side}"] = (ft_head, ft_tail)
        segments[f"toe_{side}"] = (toe_head, toe_tail)

    if template == "H-Full":
        jaw_h = _add(_lerp(head_head, head_tail, 0.18), fwd_dir, head_len * 0.20)
        jaw_fwd = max(head_len * 0.28, min_bone_len)
        jaw_t = _add(_add(jaw_h, fwd_dir, jaw_fwd), up_dir, -head_len * 0.10)
        segments["jaw"] = (jaw_h, _ensure_min_length(jaw_h, jaw_t, min_bone_len, fwd_dir))

        for side in ("L", "R"):
            ua_h, ua_t = segments[f"upper_arm_{side}"]
            la_h, la_t = segments[f"lower_arm_{side}"]
            ul_h, ul_t = segments[f"upper_leg_{side}"]
            ll_h, ll_t = segments[f"lower_leg_{side}"]
            segments[f"upper_arm_twist_{side}"] = (_lerp(ua_h, ua_t, 0.5), ua_t)
            segments[f"lower_arm_twist_{side}"] = (_lerp(la_h, la_t, 0.5), la_t)
            segments[f"upper_leg_twist_{side}"] = (_lerp(ul_h, ul_t, 0.5), ul_t)
            segments[f"lower_leg_twist_{side}"] = (_lerp(ll_h, ll_t, 0.5), ll_t)

            hand_h, hand_t = segments[f"hand_{side}"]
            hand_tip = pts[f"hand_tip_{side}"]
            palm_len = max(math.dist(hand_h, hand_tip), 0.04)
            hand_dir = _unit(_sub(hand_tip, hand_h), lat_dir)
            splay_offsets: dict[str, tuple[float, float]] = {
                "thumb": (-0.08 * palm_len, 0.25 * palm_len),
                "index": (0.04 * palm_len, 0.14 * palm_len),
                "middle": (0.05 * palm_len, 0.03 * palm_len),
                "ring": (0.04 * palm_len, -0.08 * palm_len),
                "pinky": (0.02 * palm_len, -0.18 * palm_len),
            }
            for fname, (y_off, z_off) in splay_offsets.items():
                f_start = hand_t if fname != "thumb" else _lerp(hand_h, hand_t, 0.55)
                f_base = _add(_add(f_start, up_dir, y_off), fwd_dir, z_off)
                f_tip = _add(f_base, hand_dir, palm_len * 0.45)
                f_span = max(math.dist(f_base, f_tip), min_bone_len * 3.0)
                seg_l = max(f_span / 3.0, min_bone_len)
                for s_idx, s_name in enumerate(("01", "02", "03")):
                    sh = _add(f_base, hand_dir, s_idx * seg_l)
                    st = _add(sh, hand_dir, seg_l)
                    segments[f"{fname}_{s_name}_{side}"] = (sh, st)

    if vertices is not None and vertices.shape[0] > 0:
        vmin = np.min(vertices.astype(np.float64), axis=0)
        vmax = np.max(vertices.astype(np.float64), axis=0)
        diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))
        eps = diag * 0.002
        lo = vmin + eps
        hi = vmax - eps
        # Fallback if thin dimension would invert lo > hi
        lo = np.minimum(lo, vmax)
        hi = np.maximum(hi, vmin)

        def _clamp_pt(pt: _Vec3) -> _Vec3:
            return (
                float(min(max(pt[0], lo[0]), hi[0])),
                float(min(max(pt[1], lo[1]), hi[1])),
                float(min(max(pt[2], lo[2]), hi[2])),
            )

        clamped: dict[str, tuple[_Vec3, _Vec3]] = {}
        for bname, (bh, bt) in segments.items():
            ch = _clamp_pt(bh)
            ct = _clamp_pt(bt)
            ct = _ensure_min_length(ch, ct, min_bone_len * 0.5, _unit(_sub(bt, bh), up_dir))
            clamped[bname] = (ch, ct)
        segments = clamped

    bone_conf_sources: dict[str, tuple[str, ...]] = {
        "hips": ("pelvis",),
        "spine": ("mid_spine", "pelvis"),
        "chest": ("chest", "mid_spine"),
        "upper_chest": ("neck_base", "chest"),
        "neck": ("neck_base", "chin"),
        "head": ("head_top", "chin"),
        "shoulder_L": ("shoulder_L",),
        "shoulder_R": ("shoulder_R",),
        "upper_arm_L": ("shoulder_L", "elbow_L"),
        "upper_arm_R": ("shoulder_R", "elbow_R"),
        "lower_arm_L": ("elbow_L", "wrist_L"),
        "lower_arm_R": ("elbow_R", "wrist_R"),
        "hand_L": ("wrist_L", "hand_tip_L"),
        "hand_R": ("wrist_R", "hand_tip_R"),
        "upper_leg_L": ("hip_L", "knee_L"),
        "upper_leg_R": ("hip_R", "knee_R"),
        "lower_leg_L": ("knee_L", "ankle_L"),
        "lower_leg_R": ("knee_R", "ankle_R"),
        "foot_L": ("ankle_L", "toe_L"),
        "foot_R": ("ankle_R", "toe_R"),
        "toe_L": ("toe_L",),
        "toe_R": ("toe_R",),
    }

    bones: list[BoneRecord] = []
    for idx, spec in enumerate(tmpl.specs):
        h_pt, t_pt = segments[spec.name]
        src_lids = bone_conf_sources.get(spec.name)
        if src_lids:
            vals = [float(confs.get(lid, 0.95 if spec.required else 0.85)) for lid in src_lids]
            bone_conf = max(0.0, min(1.0, sum(vals) / len(vals)))
        else:
            bone_conf = 0.80
        bones.append(
            BoneRecord(
                id=idx,
                name=spec.name,
                parent=spec.parent,
                head=h_pt,
                tail=t_pt,
                roll_deg=0.0,
                confidence=bone_conf,
            )
        )

    rig = Rig(
        template=template,
        bones=bones,
        skin=SkinBindingRef(max_influences=8, file="weights.npz"),
        provenance=RigProvenance(
            model="classical_landmark_template",
            model_version="1.0.0",
            input_sha256=input_sha256,
        ),
    )
    return apply_rule_based_rolls(rig)

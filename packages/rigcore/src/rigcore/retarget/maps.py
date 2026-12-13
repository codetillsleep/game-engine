"""Bidirectional canonical <-> engine/DCC bone mapping tables (P3-01)."""

from __future__ import annotations

import re
from typing import Literal

from rigcore.templates.humanoid import H_CORE_TEMPLATE, H_FULL_TEMPLATE

RetargetTarget = Literal["canonical", "unity", "rigify", "mixamo", "unreal"]

_FINGER_BASES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
_UNITY_FINGER_NAMES: dict[str, str] = {
    "thumb": "Thumb",
    "index": "Index",
    "middle": "Middle",
    "ring": "Ring",
    "pinky": "Little",
}
_UNITY_SEG_NAMES: dict[str, str] = {
    "01": "Proximal",
    "02": "Intermediate",
    "03": "Distal",
}
_RIGIFY_FINGER_PREFIXES: dict[str, str] = {
    "thumb": "thumb",
    "index": "f_index",
    "middle": "f_middle",
    "ring": "f_ring",
    "pinky": "f_pinky",
}


def _build_unity_map() -> dict[str, str]:
    mapping: dict[str, str] = {
        "hips": "Hips",
        "spine": "Spine",
        "chest": "Chest",
        "upper_chest": "UpperChest",
        "neck": "Neck",
        "head": "Head",
        "eye_L": "LeftEye",
        "eye_R": "RightEye",
        "jaw": "Jaw",
        "shoulder_L": "LeftShoulder",
        "shoulder_R": "RightShoulder",
        "upper_arm_L": "LeftUpperArm",
        "upper_arm_R": "RightUpperArm",
        "lower_arm_L": "LeftLowerArm",
        "lower_arm_R": "RightLowerArm",
        "hand_L": "LeftHand",
        "hand_R": "RightHand",
        "upper_leg_L": "LeftUpperLeg",
        "upper_leg_R": "RightUpperLeg",
        "lower_leg_L": "LeftLowerLeg",
        "lower_leg_R": "RightLowerLeg",
        "foot_L": "LeftFoot",
        "foot_R": "RightFoot",
        "toe_L": "LeftToes",
        "toe_R": "RightToes",
    }
    for fname in _FINGER_BASES:
        uf = _UNITY_FINGER_NAMES[fname]
        for seg, useg in _UNITY_SEG_NAMES.items():
            mapping[f"{fname}_{seg}_L"] = f"Left{uf}{useg}"
            mapping[f"{fname}_{seg}_R"] = f"Right{uf}{useg}"
    return mapping


def _build_rigify_map() -> dict[str, str]:
    mapping: dict[str, str] = {
        "hips": "DEF-spine",
        "spine": "DEF-spine.001",
        "chest": "DEF-spine.002",
        "upper_chest": "DEF-spine.003",
        "neck": "DEF-spine.004",
        "head": "DEF-spine.006",
        "eye_L": "DEF-eye.L",
        "eye_R": "DEF-eye.R",
        "jaw": "DEF-jaw",
        "shoulder_L": "DEF-shoulder.L",
        "shoulder_R": "DEF-shoulder.R",
        "upper_arm_L": "DEF-upper_arm.L",
        "upper_arm_R": "DEF-upper_arm.R",
        "upper_arm_twist_L": "DEF-upper_arm.L.001",
        "upper_arm_twist_R": "DEF-upper_arm.R.001",
        "lower_arm_L": "DEF-forearm.L",
        "lower_arm_R": "DEF-forearm.R",
        "lower_arm_twist_L": "DEF-forearm.L.001",
        "lower_arm_twist_R": "DEF-forearm.R.001",
        "hand_L": "DEF-hand.L",
        "hand_R": "DEF-hand.R",
        "upper_leg_L": "DEF-thigh.L",
        "upper_leg_R": "DEF-thigh.R",
        "upper_leg_twist_L": "DEF-thigh.L.001",
        "upper_leg_twist_R": "DEF-thigh.R.001",
        "lower_leg_L": "DEF-shin.L",
        "lower_leg_R": "DEF-shin.R",
        "lower_leg_twist_L": "DEF-shin.L.001",
        "lower_leg_twist_R": "DEF-shin.R.001",
        "foot_L": "DEF-foot.L",
        "foot_R": "DEF-foot.R",
        "toe_L": "DEF-toe.L",
        "toe_R": "DEF-toe.R",
    }
    for fname in _FINGER_BASES:
        rf = _RIGIFY_FINGER_PREFIXES[fname]
        for seg in ("01", "02", "03"):
            mapping[f"{fname}_{seg}_L"] = f"DEF-{rf}.{seg}.L"
            mapping[f"{fname}_{seg}_R"] = f"DEF-{rf}.{seg}.R"
    return mapping


def _build_mixamo_map() -> dict[str, str]:
    mapping: dict[str, str] = {
        "hips": "mixamorig:Hips",
        "spine": "mixamorig:Spine",
        "chest": "mixamorig:Spine1",
        "upper_chest": "mixamorig:Spine2",
        "neck": "mixamorig:Neck",
        "head": "mixamorig:Head",
        "shoulder_L": "mixamorig:LeftShoulder",
        "shoulder_R": "mixamorig:RightShoulder",
        "upper_arm_L": "mixamorig:LeftArm",
        "upper_arm_R": "mixamorig:RightArm",
        "lower_arm_L": "mixamorig:LeftForeArm",
        "lower_arm_R": "mixamorig:RightForeArm",
        "hand_L": "mixamorig:LeftHand",
        "hand_R": "mixamorig:RightHand",
        "upper_leg_L": "mixamorig:LeftUpLeg",
        "upper_leg_R": "mixamorig:RightUpLeg",
        "lower_leg_L": "mixamorig:LeftLeg",
        "lower_leg_R": "mixamorig:RightLeg",
        "foot_L": "mixamorig:LeftFoot",
        "foot_R": "mixamorig:RightFoot",
        "toe_L": "mixamorig:LeftToeBase",
        "toe_R": "mixamorig:RightToeBase",
    }
    for fname in _FINGER_BASES:
        mf = fname.capitalize()
        for seg_idx, seg in enumerate(("01", "02", "03"), start=1):
            mapping[f"{fname}_{seg}_L"] = f"mixamorig:LeftHand{mf}{seg_idx}"
            mapping[f"{fname}_{seg}_R"] = f"mixamorig:RightHand{mf}{seg_idx}"
    return mapping


def _build_unreal_map() -> dict[str, str]:
    mapping: dict[str, str] = {
        "hips": "pelvis",
        "spine": "spine_01",
        "chest": "spine_03",
        "upper_chest": "spine_05",
        "neck": "neck_01",
        "head": "head",
        "shoulder_L": "clavicle_l",
        "shoulder_R": "clavicle_r",
        "upper_arm_L": "upperarm_l",
        "upper_arm_R": "upperarm_r",
        "upper_arm_twist_L": "upperarm_twist_01_l",
        "upper_arm_twist_R": "upperarm_twist_01_r",
        "lower_arm_L": "lowerarm_l",
        "lower_arm_R": "lowerarm_r",
        "lower_arm_twist_L": "lowerarm_twist_01_l",
        "lower_arm_twist_R": "lowerarm_twist_01_r",
        "hand_L": "hand_l",
        "hand_R": "hand_r",
        "upper_leg_L": "thigh_l",
        "upper_leg_R": "thigh_r",
        "upper_leg_twist_L": "thigh_twist_01_l",
        "upper_leg_twist_R": "thigh_twist_01_r",
        "lower_leg_L": "calf_l",
        "lower_leg_R": "calf_r",
        "lower_leg_twist_L": "calf_twist_01_l",
        "lower_leg_twist_R": "calf_twist_01_r",
        "foot_L": "foot_l",
        "foot_R": "foot_r",
        "toe_L": "ball_l",
        "toe_R": "ball_r",
    }
    for fname in _FINGER_BASES:
        for seg in ("01", "02", "03"):
            mapping[f"{fname}_{seg}_L"] = f"{fname}_{seg}_l"
            mapping[f"{fname}_{seg}_R"] = f"{fname}_{seg}_r"
    return mapping


UNITY_HUMANOID_MAP: dict[str, str] = _build_unity_map()
BLENDER_RIGIFY_MAP: dict[str, str] = _build_rigify_map()
MIXAMO_MAP: dict[str, str] = _build_mixamo_map()
UNREAL_MANNEQUIN_MAP: dict[str, str] = _build_unreal_map()

RETARGET_TABLES: dict[RetargetTarget, dict[str, str]] = {
    "canonical": {name: name for name in H_FULL_TEMPLATE.bone_names},
    "unity": UNITY_HUMANOID_MAP,
    "rigify": BLENDER_RIGIFY_MAP,
    "mixamo": MIXAMO_MAP,
    "unreal": UNREAL_MANNEQUIN_MAP,
}


def canonical_to_target(canonical_name: str, target: RetargetTarget) -> str | None:
    """Translate a canonical bone name to a target engine/DCC bone name."""
    table = RETARGET_TABLES.get(target)
    if table is None:
        raise ValueError(f"Unsupported retarget target '{target}'.")
    return table.get(canonical_name)


def validate_retarget_maps() -> list[str]:
    """Verify all retarget maps contain only valid H-Full keys and bijective targets."""
    errors: list[str] = []
    valid_bones = set(H_FULL_TEMPLATE.bone_names)
    core_bones = set(H_CORE_TEMPLATE.bone_names)

    for target, table in RETARGET_TABLES.items():
        unknown = sorted(set(table.keys()) - valid_bones)
        if unknown:
            errors.append(f"{target}: unknown canonical keys {unknown}")
        if len(set(table.values())) != len(table):
            errors.append(f"{target}: duplicate target bone names detected")

    for required_target in ("unity", "rigify"):
        missing_core = sorted(core_bones - set(RETARGET_TABLES[required_target].keys()))
        if missing_core:
            errors.append(f"{required_target}: missing H-Core bones {missing_core}")

    if set(BLENDER_RIGIFY_MAP.keys()) != valid_bones:
        errors.append("rigify: must cover all 63 H-Full bones")

    return errors


_PREFIX_RE = re.compile(
    r"^(?:mixamorig:|armature\|+|armature/|bip0*1_|valvebiped\.bip0*1_|"
    r"def-|org-|mch-|rig-|jnt_|bn_|sk_|cc_base_)",
    re.IGNORECASE,
)

# Exact normalized lower-case lookup built from all official maps + canonical names.
_EXACT_REVERSE_LOOKUP: dict[str, str] = {}


def _strip_prefixes(raw: str) -> str:
    cleaned = raw.strip()
    if ":" in cleaned and cleaned.lower().startswith("mixamorig"):
        cleaned = cleaned.split(":", 1)[1]
    elif ":" in cleaned:
        cleaned = cleaned.rsplit(":", 1)[1]
    if "|" in cleaned:
        cleaned = cleaned.rsplit("|", 1)[1]
    while True:
        updated = _PREFIX_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _init_reverse_lookup() -> None:
    if _EXACT_REVERSE_LOOKUP:
        return
    for table in RETARGET_TABLES.values():
        for canon, target_name in table.items():
            _EXACT_REVERSE_LOOKUP[target_name.lower()] = canon
            stripped = _strip_prefixes(target_name).lower()
            _EXACT_REVERSE_LOOKUP.setdefault(stripped, canon)
            compact = re.sub(r"[\s._-]+", "", stripped)
            _EXACT_REVERSE_LOOKUP.setdefault(compact, canon)


_init_reverse_lookup()


def _extract_side_and_stem(stripped_name: str) -> tuple[str | None, str]:
    """Detect bilateral side ('L'/'R'/None) without mangling interior letters."""
    s = stripped_name
    side: str | None = None

    # Suffixes: .L / _L / -L / .l / Left / Right
    suffix_match = re.search(r"(?:[._-](left|right|[lr]))$", s, flags=re.IGNORECASE)
    if suffix_match:
        tok = suffix_match.group(1).lower()
        side = "L" if tok.startswith("l") else "R"
        s = s[: suffix_match.start()]
    else:
        # Prefixes: Left... / Right... / L_... / R_...
        prefix_match = re.match(r"^(left|right)(?=[A-Z0-9_.-])|^(l|r)[._-]", s, flags=re.IGNORECASE)
        if prefix_match:
            tok = (prefix_match.group(1) or prefix_match.group(2) or "").lower()
            side = "L" if tok.startswith("l") else "R"
            s = s[prefix_match.end() :]
        else:
            # Word Left / Right anywhere (e.g. hand_left_01 or thumb_01_left)
            word_match = re.search(
                r"(?:^|[._-])(left|right)(?=[._-]|$|[A-Z0-9])", s, flags=re.IGNORECASE
            )
            if word_match:
                tok = word_match.group(1).lower()
                side = "L" if tok == "left" else "R"
                s = (s[: word_match.start()] + "_" + s[word_match.end() :]).strip("_")
            elif re.match(r"^(left|right)", s, flags=re.IGNORECASE):
                tok = s[:4].lower()
                side = "L" if tok == "left" else "R"
                s = s[4:] if side == "L" else s[5:]

    norm_stem = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()
    norm_stem = re.sub(r"[\s.-]+", "_", norm_stem).strip("_")
    return side, norm_stem


_CENTRAL_SYNONYMS: dict[str, str] = {
    "hips": "hips",
    "pelvis": "hips",
    "root_hips": "hips",
    "hip": "hips",
    "cog": "hips",
    "spine": "spine",
    "spine_01": "spine",
    "spine01": "spine",
    "spine1": "chest",
    "spine_1": "chest",
    "spine_02": "chest",
    "spine02": "chest",
    "spine_03": "chest",
    "spine03": "chest",
    "chest": "chest",
    "torso": "chest",
    "spine2": "upper_chest",
    "spine_2": "upper_chest",
    "spine_04": "upper_chest",
    "spine_05": "upper_chest",
    "spine3": "upper_chest",
    "upper_chest": "upper_chest",
    "upperchest": "upper_chest",
    "neck": "neck",
    "neck_01": "neck",
    "neck01": "neck",
    "head": "head",
    "head_01": "head",
    "jaw": "jaw",
}

_BILATERAL_SYNONYMS: dict[str, str] = {
    "eye": "eye",
    "shoulder": "shoulder",
    "clavicle": "shoulder",
    "collar": "shoulder",
    "upper_arm": "upper_arm",
    "upperarm": "upper_arm",
    "arm": "upper_arm",
    "upper_arm_twist": "upper_arm_twist",
    "upper_arm_twist_01": "upper_arm_twist",
    "upperarm_twist": "upper_arm_twist",
    "upperarm_twist_01": "upper_arm_twist",
    "upper_arm_001": "upper_arm_twist",
    "lower_arm": "lower_arm",
    "lowerarm": "lower_arm",
    "forearm": "lower_arm",
    "fore_arm": "lower_arm",
    "elbow": "lower_arm",
    "lower_arm_twist": "lower_arm_twist",
    "lower_arm_twist_01": "lower_arm_twist",
    "lowerarm_twist": "lower_arm_twist",
    "lowerarm_twist_01": "lower_arm_twist",
    "forearm_twist": "lower_arm_twist",
    "forearm_001": "lower_arm_twist",
    "hand": "hand",
    "wrist": "hand",
    "upper_leg": "upper_leg",
    "upperleg": "upper_leg",
    "up_leg": "upper_leg",
    "upleg": "upper_leg",
    "thigh": "upper_leg",
    "hip": "upper_leg",
    "upper_leg_twist": "upper_leg_twist",
    "upper_leg_twist_01": "upper_leg_twist",
    "thigh_twist": "upper_leg_twist",
    "thigh_twist_01": "upper_leg_twist",
    "thigh_001": "upper_leg_twist",
    "lower_leg": "lower_leg",
    "lowerleg": "lower_leg",
    "leg": "lower_leg",
    "shin": "lower_leg",
    "calf": "lower_leg",
    "knee": "lower_leg",
    "lower_leg_twist": "lower_leg_twist",
    "lower_leg_twist_01": "lower_leg_twist",
    "calf_twist": "lower_leg_twist",
    "calf_twist_01": "lower_leg_twist",
    "shin_001": "lower_leg_twist",
    "foot": "foot",
    "ankle": "foot",
    "toe": "toe",
    "toes": "toe",
    "toe_base": "toe",
    "toebase": "toe",
    "ball": "toe",
}

_FINGER_NAME_ALIASES: dict[str, str] = {
    "thumb": "thumb",
    "index": "index",
    "f_index": "index",
    "middle": "middle",
    "f_middle": "middle",
    "ring": "ring",
    "f_ring": "ring",
    "pinky": "pinky",
    "f_pinky": "pinky",
    "little": "pinky",
}

_FINGER_SEG_ALIASES: dict[str, str] = {
    "1": "01",
    "01": "01",
    "proximal": "01",
    "2": "02",
    "02": "02",
    "intermediate": "02",
    "middle": "02",
    "3": "03",
    "03": "03",
    "distal": "03",
}


def target_to_canonical(raw_name: str) -> str | None:
    """Resolve an arbitrary Unity/Rigify/Mixamo/UE/custom bone name to canonical name."""
    if not raw_name or not raw_name.strip():
        return None

    low = raw_name.strip().lower()
    if low in _EXACT_REVERSE_LOOKUP:
        return _EXACT_REVERSE_LOOKUP[low]

    stripped = _strip_prefixes(raw_name)
    stripped_low = stripped.lower()
    if stripped_low in _EXACT_REVERSE_LOOKUP:
        return _EXACT_REVERSE_LOOKUP[stripped_low]

    compact = re.sub(r"[\s._-]+", "", stripped_low)
    if compact in _EXACT_REVERSE_LOOKUP:
        return _EXACT_REVERSE_LOOKUP[compact]

    side, stem = _extract_side_and_stem(stripped)
    if not stem:
        return None

    if side is None:
        return _CENTRAL_SYNONYMS.get(stem)

    if stem in _BILATERAL_SYNONYMS:
        return f"{_BILATERAL_SYNONYMS[stem]}_{side}"

    # Strip optional leading hand_ before finger patterns (e.g. hand_index_01 -> index_01).
    finger_stem = re.sub(r"^hand_", "", stem)
    fmatch = re.match(
        r"^(thumb|f_index|index|f_middle|middle|f_ring|ring|f_pinky|pinky|little)"
        r"(?:_?)(01|02|03|1|2|3|proximal|intermediate|distal)$",
        finger_stem,
    )
    if fmatch:
        fname = _FINGER_NAME_ALIASES[fmatch.group(1)]
        seg = _FINGER_SEG_ALIASES[fmatch.group(2)]
        return f"{fname}_{seg}_{side}"

    return None

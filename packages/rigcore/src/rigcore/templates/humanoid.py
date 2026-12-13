"""Canonical humanoid rig templates: H-Core (24 bones) and H-Full (63 bones) (P3-01)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rigcore.schema import BoneRecord, TemplateName

SideType = Literal["C", "L", "R"]


@dataclass(frozen=True)
class BoneTemplateSpec:
    """Definition of a single canonical bone inside a humanoid rig template."""

    name: str
    parent: str | None
    side: SideType
    required: bool
    region: str
    default_head: tuple[float, float, float]
    default_tail: tuple[float, float, float]


def canonical_mirror_name(name: str) -> str:
    """Return opposite-side canonical name (_L <-> _R), or same name if central."""
    if name.endswith("_L"):
        return f"{name[:-2]}_R"
    if name.endswith("_R"):
        return f"{name[:-2]}_L"
    return name


def _mirror_x(pt: tuple[float, float, float]) -> tuple[float, float, float]:
    return (-pt[0], pt[1], pt[2])


@dataclass(frozen=True)
class RigTemplate:
    """Immutable humanoid template contract with hierarchy and mirror lookup helpers."""

    name: TemplateName
    specs: tuple[BoneTemplateSpec, ...]

    def __post_init__(self) -> None:
        names = [spec.name for spec in self.specs]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate bone specs in template '{self.name}'.")
        name_set = set(names)
        roots = [spec for spec in self.specs if spec.parent is None]
        if len(roots) != 1 or roots[0].name != "hips":
            raise ValueError(f"Template '{self.name}' must have single root named 'hips'.")
        for spec in self.specs:
            if spec.parent is not None and spec.parent not in name_set:
                raise ValueError(
                    f"Template '{self.name}' bone '{spec.name}' missing parent '{spec.parent}'."
                )

    @property
    def bone_count(self) -> int:
        return len(self.specs)

    @property
    def bone_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs)

    @property
    def required_bones(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs if spec.required)

    @property
    def optional_bones(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs if not spec.required)

    def spec_map(self) -> dict[str, BoneTemplateSpec]:
        return {spec.name: spec for spec in self.specs}

    def parent_of(self, bone_name: str) -> str | None:
        return self.spec_map()[bone_name].parent

    def children_of(self, bone_name: str) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs if spec.parent == bone_name)

    def ancestors_of(self, bone_name: str) -> tuple[str, ...]:
        """Return ordered ancestors from immediate parent up to root 'hips'."""
        specs = self.spec_map()
        chain: list[str] = []
        curr = specs[bone_name].parent
        while curr is not None:
            chain.append(curr)
            curr = specs[curr].parent
        return tuple(chain)

    def mirror_pairs(self) -> tuple[tuple[str, str], ...]:
        """Return all (left_bone, right_bone) bilateral symmetry pairs."""
        specs = self.spec_map()
        pairs: list[tuple[str, str]] = []
        for spec in self.specs:
            if spec.side == "L":
                mirrored = canonical_mirror_name(spec.name)
                if mirrored in specs:
                    pairs.append((spec.name, mirrored))
        return tuple(pairs)

    def default_bone_records(self) -> list[BoneRecord]:
        """Instantiate default rest-pose BoneRecord list for this template."""
        return [
            BoneRecord(
                id=idx,
                name=spec.name,
                parent=spec.parent,
                head=spec.default_head,
                tail=spec.default_tail,
                roll_deg=0.0,
                confidence=1.0,
            )
            for idx, spec in enumerate(self.specs)
        ]


def _make_side_pair(
    base_name: str,
    parent_l: str,
    required: bool,
    region: str,
    head_l: tuple[float, float, float],
    tail_l: tuple[float, float, float],
) -> tuple[BoneTemplateSpec, BoneTemplateSpec]:
    parent_r = canonical_mirror_name(parent_l)
    return (
        BoneTemplateSpec(
            name=f"{base_name}_L",
            parent=parent_l,
            side="L",
            required=required,
            region=region,
            default_head=head_l,
            default_tail=tail_l,
        ),
        BoneTemplateSpec(
            name=f"{base_name}_R",
            parent=parent_r,
            side="R",
            required=required,
            region=region,
            default_head=_mirror_x(head_l),
            default_tail=_mirror_x(tail_l),
        ),
    )


# Center spine / head (6 bones) + optional eyes (2 bones)
_CORE_CENTER_SPECS: tuple[BoneTemplateSpec, ...] = (
    BoneTemplateSpec("hips", None, "C", True, "torso", (0.0, 0.96, 0.0), (0.0, 1.07, 0.0)),
    BoneTemplateSpec("spine", "hips", "C", True, "torso", (0.0, 1.07, 0.0), (0.0, 1.21, 0.0)),
    BoneTemplateSpec("chest", "spine", "C", True, "torso", (0.0, 1.21, 0.0), (0.0, 1.34, 0.0)),
    BoneTemplateSpec(
        "upper_chest", "chest", "C", False, "torso", (0.0, 1.34, 0.0), (0.0, 1.44, 0.0)
    ),
    BoneTemplateSpec(
        "neck", "upper_chest", "C", True, "head", (0.0, 1.44, 0.0), (0.0, 1.53, 0.01)
    ),
    BoneTemplateSpec("head", "neck", "C", True, "head", (0.0, 1.53, 0.01), (0.0, 1.71, 0.02)),
    *_make_side_pair("eye", "head", False, "head", (0.032, 1.62, 0.09), (0.032, 1.62, 0.13)),
)

# Arms (4 left + 4 right = 8 bones)
_CORE_ARM_SPECS: tuple[BoneTemplateSpec, ...] = (
    *_make_side_pair(
        "shoulder", "upper_chest", False, "arm", (0.05, 1.41, 0.0), (0.17, 1.42, -0.01)
    ),
    *_make_side_pair(
        "upper_arm", "shoulder_L", True, "arm", (0.17, 1.42, -0.01), (0.43, 1.42, -0.01)
    ),
    *_make_side_pair(
        "lower_arm", "upper_arm_L", True, "arm", (0.43, 1.42, -0.01), (0.68, 1.42, 0.01)
    ),
    *_make_side_pair(
        "hand", "lower_arm_L", True, "hand", (0.68, 1.42, 0.01), (0.76, 1.42, 0.01)
    ),
)

# Legs (4 left + 4 right = 8 bones)
_CORE_LEG_SPECS: tuple[BoneTemplateSpec, ...] = (
    *_make_side_pair(
        "upper_leg", "hips", True, "leg", (0.10, 0.94, 0.0), (0.10, 0.51, 0.01)
    ),
    *_make_side_pair(
        "lower_leg", "upper_leg_L", True, "leg", (0.10, 0.51, 0.01), (0.10, 0.09, -0.01)
    ),
    *_make_side_pair(
        "foot", "lower_leg_L", True, "foot", (0.10, 0.09, -0.01), (0.10, 0.02, 0.11)
    ),
    *_make_side_pair(
        "toe", "foot_L", False, "foot", (0.10, 0.02, 0.11), (0.10, 0.01, 0.19)
    ),
)

# H-Core: 24 bones (6 center + 2 eyes + 8 arms + 8 legs)
H_CORE_SPECS: tuple[BoneTemplateSpec, ...] = (
    *_CORE_CENTER_SPECS,
    *_CORE_ARM_SPECS,
    *_CORE_LEG_SPECS,
)


def _make_finger_specs() -> tuple[BoneTemplateSpec, ...]:
    fingers: list[BoneTemplateSpec] = []
    finger_layouts: tuple[tuple[str, float, float], ...] = (
        ("thumb", 1.40, 0.045),
        ("index", 1.425, 0.028),
        ("middle", 1.428, 0.008),
        ("ring", 1.424, -0.012),
        ("pinky", 1.418, -0.030),
    )
    for fname, y_pos, z_pos in finger_layouts:
        base_x = 0.72 if fname == "thumb" else 0.76
        seg_len = 0.026 if fname != "pinky" else 0.020
        for seg_idx, seg_name in enumerate(("01", "02", "03")):
            parent_l = "hand_L" if seg_idx == 0 else f"{fname}_0{seg_idx}_L"
            x0 = base_x + seg_idx * seg_len
            x1 = x0 + seg_len
            fingers.extend(
                _make_side_pair(
                    f"{fname}_{seg_name}",
                    parent_l,
                    True,
                    "finger",
                    (x0, y_pos, z_pos),
                    (x1, y_pos, z_pos),
                )
            )
    return tuple(fingers)


_FULL_EXTRA_SPECS: tuple[BoneTemplateSpec, ...] = (
    BoneTemplateSpec("jaw", "head", "C", False, "head", (0.0, 1.56, 0.04), (0.0, 1.53, 0.11)),
    *_make_side_pair(
        "upper_arm_twist",
        "upper_arm_L",
        False,
        "arm",
        (0.30, 1.42, -0.01),
        (0.43, 1.42, -0.01),
    ),
    *_make_side_pair(
        "lower_arm_twist",
        "lower_arm_L",
        False,
        "arm",
        (0.555, 1.42, 0.0),
        (0.68, 1.42, 0.01),
    ),
    *_make_side_pair(
        "upper_leg_twist",
        "upper_leg_L",
        False,
        "leg",
        (0.10, 0.725, 0.005),
        (0.10, 0.51, 0.01),
    ),
    *_make_side_pair(
        "lower_leg_twist",
        "lower_leg_L",
        False,
        "leg",
        (0.10, 0.30, 0.0),
        (0.10, 0.09, -0.01),
    ),
    *_make_finger_specs(),
)

# H-Full: 63 bones (24 core + 1 jaw + 8 limb twists + 30 fingers)
H_FULL_SPECS: tuple[BoneTemplateSpec, ...] = (
    *H_CORE_SPECS,
    *_FULL_EXTRA_SPECS,
)

H_CORE_TEMPLATE = RigTemplate(name="H-Core", specs=H_CORE_SPECS)
H_FULL_TEMPLATE = RigTemplate(name="H-Full", specs=H_FULL_SPECS)


def get_template(name: TemplateName) -> RigTemplate:
    """Return canonical RigTemplate for 'H-Core' or 'H-Full'."""
    if name == "H-Core":
        return H_CORE_TEMPLATE
    if name == "H-Full":
        return H_FULL_TEMPLATE
    raise ValueError(f"Unsupported rig template '{name}'.")

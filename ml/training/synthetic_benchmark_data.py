"""Procedural CC0-1.0 synthetic 3D dataset generator with 8 classes, poses, and GT landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import trimesh
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.intelligence import ASSET_CLASSES, AXIS_DIRECTIONS, HUMANOID_LANDMARK_IDS
from meshcore.parsers import SupportedFormat

_AXIS_VECTORS: dict[str, NDArray[np.float64]] = {
    "+X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-X": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "+Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-Z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
}

ORTHOGONAL_ORIENTATIONS: tuple[tuple[str, str], ...] = (
    ("+Y", "+Z"),
    ("+Y", "-Z"),
    ("+Y", "+X"),
    ("+Y", "-X"),
    ("+Z", "-Y"),
    ("+Z", "+X"),
    ("+X", "+Z"),
    ("-Z", "+Y"),
)


@dataclass(frozen=True)
class SyntheticMeshSample:
    """Generated CC0 mesh sample with asset/artist grouping IDs and full ground truth."""

    item_id: str
    source_asset_id: str
    artist_id: str
    asset_class: str
    pose: str
    up_axis: str
    facing: str
    is_humanoid: bool
    mesh: CanonicalMesh
    landmarks_world: dict[str, tuple[float, float, float]]


def _concat_parts(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return cast(trimesh.Trimesh, trimesh.util.concatenate(parts))


def _box(
    extents: tuple[float, float, float], center: tuple[float, float, float]
) -> trimesh.Trimesh:
    part = trimesh.creation.box(extents=list(extents))
    part.apply_translation(list(center))
    return cast(trimesh.Trimesh, part)


def _rot_z(angle_rad: float, origin: tuple[float, float, float]) -> NDArray[np.float64]:
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    t0 = np.eye(4, dtype=np.float64)
    t0[:3, 3] = -np.array(origin, dtype=np.float64)
    rot = np.eye(4, dtype=np.float64)
    rot[0, 0], rot[0, 1] = c, -s
    rot[1, 0], rot[1, 1] = s, c
    t1 = np.eye(4, dtype=np.float64)
    t1[:3, 3] = np.array(origin, dtype=np.float64)
    return np.asarray(t1 @ rot @ t0, dtype=np.float64)


def _orientation_matrix(up_axis: str, facing: str) -> NDArray[np.float64]:
    target_y = _AXIS_VECTORS[up_axis]
    target_z = _AXIS_VECTORS[facing]
    target_x = np.cross(target_y, target_z)
    if float(np.linalg.norm(target_x)) < 0.5:
        raise ValueError(f"up_axis={up_axis!r} and facing={facing!r} are collinear.")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = target_x
    mat[:3, 1] = target_y
    mat[:3, 2] = target_z
    return mat


def _trimesh_to_canonical(tm: trimesh.Trimesh, item_id: str) -> CanonicalMesh:
    verts = np.asarray(tm.vertices, dtype=np.float32)
    faces = np.asarray(tm.faces, dtype=np.int32)
    v_norms = np.asarray(tm.vertex_normals, dtype=np.float32)
    f_norms = np.asarray(tm.face_normals, dtype=np.float32)
    face_to_poly = np.arange(faces.shape[0], dtype=np.int32)
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    meta = CanonicalMeta(
        source_format=SupportedFormat.GLB.value,
        units="meters",
        sha256="",
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        topology_stats={
            "vertex_count": int(verts.shape[0]),
            "face_count": int(faces.shape[0]),
        },
    )
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=face_to_poly,
        vertex_normals=v_norms,
        face_normals=f_norms,
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=meta,
    )
    digest = compute_canonical_hash(mesh)
    meta.sha256 = digest
    return mesh


def _build_humanoid(
    rng: np.random.Generator,
    *,
    stylized: bool,
    pose: str,
) -> tuple[trimesh.Trimesh, dict[str, tuple[float, float, float]]]:
    scale = float(rng.uniform(0.88, 1.12))
    shoulder_half = (0.24 if stylized else 0.19) * scale
    arm_len = (0.44 if stylized else 0.52) * scale
    head_r = (0.18 if stylized else 0.12) * scale
    torso_w = (0.40 if stylized else 0.32) * scale

    leg_h = 0.80 * scale
    pelvis_y = leg_h + 0.08 * scale
    mid_spine_y = pelvis_y + 0.20 * scale
    chest_y = pelvis_y + 0.36 * scale
    neck_y = pelvis_y + 0.48 * scale
    chin_y = neck_y + 0.08 * scale
    head_center_y = chin_y + head_r * 0.9
    head_top_y = head_center_y + head_r
    shoulder_y = chest_y + 0.06 * scale

    pelvis = _box((torso_w * 0.9, 0.16 * scale, 0.20 * scale), (0.0, pelvis_y, 0.0))
    torso = _box((torso_w, 0.38 * scale, 0.22 * scale), (0.0, mid_spine_y + 0.08 * scale, 0.0))
    head = trimesh.creation.icosphere(subdivisions=2, radius=head_r)
    head.apply_translation([0.0, head_center_y, 0.0])

    # Arms + pose angle
    if pose == "T_pose":
        arm_angle = 0.0
    elif pose == "A_pose":
        arm_angle = -0.58  # downward A-pose tilt
    else:
        arm_angle = 0.72  # arms raised / other

    def _make_arm(side: int) -> tuple[trimesh.Trimesh, dict[str, tuple[float, float, float]]]:
        sx = side * shoulder_half
        arm = _box(
            (arm_len, 0.09 * scale, 0.09 * scale),
            (sx + side * 0.5 * arm_len, shoulder_y, 0.0),
        )
        rot_m = _rot_z(side * arm_angle, (sx, shoulder_y, 0.0))
        arm.apply_transform(rot_m)

        def _xform(pt: tuple[float, float, float]) -> tuple[float, float, float]:
            vec = rot_m @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float64)
            return (float(vec[0]), float(vec[1]), float(vec[2]))

        suffix = "L" if side > 0 else "R"
        pts = {
            f"shoulder_{suffix}": _xform((sx, shoulder_y, 0.0)),
            f"elbow_{suffix}": _xform((sx + side * 0.45 * arm_len, shoulder_y, 0.0)),
            f"wrist_{suffix}": _xform((sx + side * 0.85 * arm_len, shoulder_y, 0.0)),
            f"hand_tip_{suffix}": _xform((sx + side * arm_len, shoulder_y, 0.0)),
        }
        return arm, pts

    arm_l, arm_pts_l = _make_arm(1)
    arm_r, arm_pts_r = _make_arm(-1)

    hip_x = 0.11 * scale
    leg_l = _box((0.12 * scale, leg_h, 0.13 * scale), (hip_x, 0.5 * leg_h, 0.0))
    leg_r = _box((0.12 * scale, leg_h, 0.13 * scale), (-hip_x, 0.5 * leg_h, 0.0))
    foot_l = _box((0.12 * scale, 0.07 * scale, 0.22 * scale), (hip_x, 0.035 * scale, 0.06 * scale))
    foot_r = _box((0.12 * scale, 0.07 * scale, 0.22 * scale), (-hip_x, 0.035 * scale, 0.06 * scale))

    lm: dict[str, tuple[float, float, float]] = {
        "head_top": (0.0, head_top_y, 0.0),
        "chin": (0.0, chin_y, 0.08 * scale),
        "neck_base": (0.0, neck_y, 0.0),
        "chest": (0.0, chest_y, 0.10 * scale),
        "mid_spine": (0.0, mid_spine_y, 0.0),
        "pelvis": (0.0, pelvis_y, 0.0),
        "hip_L": (hip_x, leg_h * 0.96, 0.0),
        "hip_R": (-hip_x, leg_h * 0.96, 0.0),
        "knee_L": (hip_x, leg_h * 0.50, 0.02 * scale),
        "knee_R": (-hip_x, leg_h * 0.50, 0.02 * scale),
        "ankle_L": (hip_x, 0.07 * scale, 0.0),
        "ankle_R": (-hip_x, 0.07 * scale, 0.0),
        "toe_L": (hip_x, 0.03 * scale, 0.16 * scale),
        "toe_R": (-hip_x, 0.03 * scale, 0.16 * scale),
    }
    lm.update(arm_pts_l)
    lm.update(arm_pts_r)

    combined = _concat_parts([pelvis, torso, head, arm_l, arm_r, leg_l, leg_r, foot_l, foot_r])
    return combined, lm


def _build_non_humanoid(asset_class: str, rng: np.random.Generator) -> trimesh.Trimesh:
    s = float(rng.uniform(0.85, 1.15))
    if asset_class == "quadruped":
        body = _box((0.40 * s, 0.35 * s, 1.05 * s), (0.0, 0.65 * s, 0.0))
        neck = _box((0.20 * s, 0.42 * s, 0.22 * s), (0.0, 0.92 * s, 0.48 * s))
        head = _box((0.22 * s, 0.20 * s, 0.32 * s), (0.0, 1.06 * s, 0.66 * s))
        tail = _box((0.08 * s, 0.08 * s, 0.45 * s), (0.0, 0.72 * s, -0.70 * s))
        legs = [
            _box((0.11 * s, 0.50 * s, 0.11 * s), (dx * 0.15 * s, 0.25 * s, dz * 0.40 * s))
            for dx in (-1.0, 1.0)
            for dz in (-1.0, 1.0)
        ]
        return _concat_parts([body, neck, head, tail, *legs])

    if asset_class == "creature":
        core = trimesh.creation.icosphere(subdivisions=2, radius=0.35 * s)
        core.apply_translation([0.0, 0.7 * s, 0.0])
        wing_l = _box((0.9 * s, 0.05 * s, 0.45 * s), (0.65 * s, 0.85 * s, -0.1 * s))
        wing_r = _box((0.9 * s, 0.05 * s, 0.45 * s), (-0.65 * s, 0.85 * s, -0.1 * s))
        horn_l = trimesh.creation.cone(radius=0.07 * s, height=0.35 * s)
        horn_l.apply_translation([0.16 * s, 1.12 * s, 0.1 * s])
        horn_r = trimesh.creation.cone(radius=0.07 * s, height=0.35 * s)
        horn_r.apply_translation([-0.16 * s, 1.12 * s, 0.1 * s])
        return _concat_parts([core, wing_l, wing_r, horn_l, horn_r])

    if asset_class == "prop":
        blade = _box((0.08 * s, 0.95 * s, 0.03 * s), (0.0, 0.70 * s, 0.0))
        guard = _box((0.36 * s, 0.06 * s, 0.09 * s), (0.0, 0.24 * s, 0.0))
        grip = _box((0.06 * s, 0.24 * s, 0.06 * s), (0.0, 0.12 * s, 0.0))
        return _concat_parts([blade, guard, grip])

    if asset_class == "vehicle":
        chassis = _box((1.2 * s, 0.42 * s, 2.2 * s), (0.0, 0.45 * s, 0.0))
        cabin = _box((0.95 * s, 0.38 * s, 1.0 * s), (0.0, 0.82 * s, -0.1 * s))
        wheels: list[trimesh.Trimesh] = []
        for dx in (-0.62 * s, 0.62 * s):
            for dz in (-0.72 * s, 0.72 * s):
                cyl = trimesh.creation.cylinder(radius=0.25 * s, height=0.16 * s, sections=16)
                cyl.apply_transform(_rot_z(np.pi / 2.0, (0.0, 0.0, 0.0)))
                cyl.apply_translation([dx, 0.25 * s, dz])
                wheels.append(cyl)
        return _concat_parts([chassis, cabin, *wheels])

    if asset_class == "environment":
        ground = _box((3.2 * s, 0.18 * s, 3.2 * s), (0.0, 0.09 * s, 0.0))
        p1 = _box((0.35 * s, 1.5 * s, 0.35 * s), (-1.0 * s, 0.85 * s, -0.9 * s))
        p2 = _box((0.35 * s, 1.5 * s, 0.35 * s), (1.0 * s, 0.85 * s, -0.9 * s))
        lintel = _box((2.4 * s, 0.28 * s, 0.42 * s), (0.0, 1.72 * s, -0.9 * s))
        return _concat_parts([ground, p1, p2, lintel])

    # 'unknown' class: abstract interlocking tori
    t1 = trimesh.creation.torus(major_radius=0.55 * s, minor_radius=0.18 * s)
    t2 = trimesh.creation.torus(major_radius=0.55 * s, minor_radius=0.18 * s)
    t2.apply_transform(_rot_z(np.pi / 2.0, (0.0, 0.0, 0.0)))
    t2.apply_translation([0.0, 0.2 * s, 0.0])
    return _concat_parts([t1, t2])


def build_ood_unseen_samples(count: int = 8, *, seed: int = 999) -> list[CanonicalMesh]:
    """Generate structurally distinct geometric outliers for OOD AUROC evaluation."""
    rng = np.random.default_rng(seed)
    samples: list[CanonicalMesh] = []
    for i in range(count):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=float(rng.uniform(0.5, 1.0)))
        verts = np.asarray(sphere.vertices, dtype=np.float64)
        # High-frequency radial spikes unseen in clean synthetic classes.
        noise = rng.normal(loc=0.0, scale=0.35, size=(verts.shape[0], 3))
        spiky = trimesh.Trimesh(vertices=verts + noise, faces=sphere.faces, process=True)
        samples.append(_trimesh_to_canonical(spiky, f"ood_spiky_{i:03d}"))
    return samples


def generate_synthetic_benchmark_dataset(
    *,
    samples_per_class: int = 6,
    seed: int = 42,
) -> list[SyntheticMeshSample]:
    """Generate leakage-grouped synthetic meshes covering all 8 classes, poses, and axes."""
    rng = np.random.default_rng(seed)
    dataset: list[SyntheticMeshSample] = []

    zero_lm = {lm_id: (0.0, 0.0, 0.0) for lm_id in HUMANOID_LANDMARK_IDS}
    pose_cycle = ("T_pose", "A_pose", "other")

    for asset_idx, asset_class in enumerate(ASSET_CLASSES):
        for idx in range(samples_per_class):
            artist_num = (asset_idx * samples_per_class + idx) % max(10, samples_per_class)
            artist_id = f"synth_artist_{artist_num:02d}"
            source_asset_id = f"src_{asset_class}_{idx:03d}"
            item_id = f"{asset_class}_{idx:03d}"

            is_humanoid = asset_class in ("humanoid", "stylized_humanoid")
            if is_humanoid:
                pose = pose_cycle[idx % len(pose_cycle)]
                up_axis, facing = ORTHOGONAL_ORIENTATIONS[idx % len(ORTHOGONAL_ORIENTATIONS)]
                tm, lm = _build_humanoid(
                    rng,
                    stylized=(asset_class == "stylized_humanoid"),
                    pose=pose,
                )
            else:
                pose = "other"
                up_axis, facing = ORTHOGONAL_ORIENTATIONS[idx % 2]
                tm = _build_non_humanoid(asset_class, rng)
                lm = dict(zero_lm)

            rot = _orientation_matrix(up_axis, facing)
            tm.apply_transform(rot)
            rotated_lm: dict[str, tuple[float, float, float]] = {}
            for lm_id, coord in lm.items():
                vec = rot @ np.array([coord[0], coord[1], coord[2], 1.0], dtype=np.float64)
                rotated_lm[lm_id] = (float(vec[0]), float(vec[1]), float(vec[2]))

            canon = _trimesh_to_canonical(tm, item_id)
            if up_axis not in AXIS_DIRECTIONS or facing not in AXIS_DIRECTIONS:
                raise ValueError("Invalid generated axis direction.")

            dataset.append(
                SyntheticMeshSample(
                    item_id=item_id,
                    source_asset_id=source_asset_id,
                    artist_id=artist_id,
                    asset_class=asset_class,
                    pose=pose,
                    up_axis=up_axis,
                    facing=facing,
                    is_humanoid=is_humanoid,
                    mesh=canon,
                    landmarks_world=rotated_lm,
                )
            )
    return dataset

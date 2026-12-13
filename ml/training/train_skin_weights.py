"""Training, 6-mode augmentation, AMP/DDP setup, and benchmark CLI for skin weights (P3-12..17)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import trimesh
from numpy.typing import NDArray
from torch.nn.parallel import DistributedDataParallel as DDP

from gpu_worker.models import (
    MeshGraphSkinWeightNet,
    PointMLPSkinBaseline,
    save_verified_safetensors,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.features import MeshGraphFeature, apply_affine_points, build_mesh_graph
from meshcore.parsers import SupportedFormat
from ml.eval.skin_metrics import compare_skin_against_baselines, evaluate_skin_predictions
from ml.training.skin_losses import compute_skin_weight_loss
from rigcore.baseline.geodesic_voxel import compute_geodesic_voxel_weights
from rigcore.baseline.weights import compute_classical_skin_weights
from rigcore.hierarchy import build_template_hierarchy_rig
from rigcore.schema import Rig
from rigcore.skin_refine import refine_skin_weights
from rigcore.templates.humanoid import H_CORE_TEMPLATE, canonical_mirror_name
from rigcore.validators.deformation import evaluate_lbs_pose

SkinModelKind = Literal["mesh_graph_gnn", "point_mlp_baseline"]
SkinAugmentMode = Literal[
    "random_pose",
    "scale_proportion_jitter",
    "noise",
    "remesh",
    "partial_occlusion",
    "mirror",
]
ALL_SKIN_AUGMENTATIONS: tuple[SkinAugmentMode, ...] = (
    "random_pose",
    "scale_proportion_jitter",
    "noise",
    "remesh",
    "partial_occlusion",
    "mirror",
)

_HCORE_NAMES: tuple[str, ...] = H_CORE_TEMPLATE.bone_names
_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(_HCORE_NAMES)}
_BONE_PARENTS: list[int] = [
    -1 if spec.parent is None else _NAME_TO_ID[spec.parent] for spec in H_CORE_TEMPLATE.specs
]
_MIRROR_PERM: list[int] = [_NAME_TO_ID[canonical_mirror_name(name)] for name in _HCORE_NAMES]


@dataclass(frozen=True)
class SkinningSample:
    """Articulated humanoid mesh + graph + rig + anatomical GT dense weights."""

    item_id: str
    artist_id: str
    split: str
    slice_tag: str
    mesh: CanonicalMesh
    graph: MeshGraphFeature
    face_edges: NDArray[np.int64]
    vertices_world: NDArray[np.float32]
    faces: NDArray[np.int32]
    rig: Rig
    bone_heads_norm: NDArray[np.float32]
    bone_tails_norm: NDArray[np.float32]
    bone_heads_world: NDArray[np.float32]
    bone_parents: list[int]
    bbox_diag_world: float
    gt_weights_dense: NDArray[np.float32]


def _trimesh_to_canonical(tm: trimesh.Trimesh) -> CanonicalMesh:
    verts = np.asarray(tm.vertices, dtype=np.float32)
    faces = np.asarray(tm.faces, dtype=np.int32)
    v_norms = np.asarray(tm.vertex_normals, dtype=np.float32)
    f_norms = np.asarray(tm.face_normals, dtype=np.float32)
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=np.arange(faces.shape[0], dtype=np.int32),
        vertex_normals=v_norms,
        face_normals=f_norms,
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=CanonicalMeta(
            source_format=SupportedFormat.GLB.value,
            units="meters",
            sha256="",
            bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            topology_stats={"vertex_count": int(verts.shape[0]), "face_count": int(faces.shape[0])},
        ),
    )
    meta_sha = compute_canonical_hash(mesh)
    mesh.meta.sha256 = meta_sha
    return mesh


def _extract_face_edges(graph: MeshGraphFeature) -> NDArray[np.int64]:
    face_mask = graph.edge_kind != 1
    edges = graph.edge_index[:, face_mask].astype(np.int64)
    return np.ascontiguousarray(edges, dtype=np.int64)


def _limb_box_with_weights(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    width: float,
    depth: float,
    *,
    primary_bone: str,
    prev_bone: str | None = None,
    next_bone: str | None = None,
    blend_zone: float = 0.22,
) -> tuple[trimesh.Trimesh, NDArray[np.float32]]:
    vec = p1 - p0
    length = max(float(np.linalg.norm(vec)), 0.02)
    mid = 0.5 * (p0 + p1)
    box = trimesh.creation.box(extents=[width, length, depth]).subdivide().subdivide()
    rot = trimesh.geometry.align_vectors(np.array([0.0, 1.0, 0.0]), vec / length)
    box.apply_transform(rot)
    box.apply_translation(mid)

    verts = np.asarray(box.vertices, dtype=np.float64)
    u = vec / length
    t = np.clip(np.sum((verts - p0[None, :]) * u[None, :], axis=1) / length, 0.0, 1.0)

    w = np.zeros((verts.shape[0], 24), dtype=np.float64)
    p_id = _NAME_TO_ID[primary_bone]
    w[:, p_id] = 1.0

    if prev_bone is not None:
        prev_id = _NAME_TO_ID[prev_bone]
        alpha = np.clip((blend_zone - t) / blend_zone, 0.0, 0.45)
        w[:, prev_id] += alpha
        w[:, p_id] -= alpha

    if next_bone is not None:
        next_id = _NAME_TO_ID[next_bone]
        alpha = np.clip((t - (1.0 - blend_zone)) / blend_zone, 0.0, 0.45)
        w[:, next_id] += alpha
        w[:, p_id] -= alpha

    w = np.maximum(w, 0.0)
    w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
    return cast(trimesh.Trimesh, box), w.astype(np.float32)


def _rodrigues(axis: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    u = axis / max(float(np.linalg.norm(axis)), 1e-8)
    k = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * k + (1.0 - math.cos(angle_rad)) * (
        k @ k
    )


def _build_skinning_humanoid(
    rng: np.random.Generator,
    *,
    pose: str,
    clothed: bool,
) -> tuple[trimesh.Trimesh, NDArray[np.float64], NDArray[np.float64], NDArray[np.float32]]:
    """Build articulated bare or clothed/armored humanoid mesh + H-Core bones + GT weights."""
    scale = float(rng.uniform(0.88, 1.14))
    torso_w = float(rng.uniform(0.28, 0.35)) * scale
    shoulder_half = 0.56 * torso_w
    hip_x = 0.28 * torso_w + 0.008 * scale  # tight thighs!
    leg_h = float(rng.uniform(0.76, 0.86)) * scale
    ua_len = float(rng.uniform(0.23, 0.27)) * scale
    la_len = float(rng.uniform(0.22, 0.26)) * scale
    hand_len = float(rng.uniform(0.08, 0.11)) * scale
    head_r = float(rng.uniform(0.105, 0.135)) * scale

    pelvis_y = leg_h + 0.06 * scale
    hips_t_y = pelvis_y + 0.10 * scale
    spine_y = hips_t_y + 0.12 * scale
    chest_y = spine_y + 0.14 * scale
    uchest_y = chest_y + 0.12 * scale
    neck_y = uchest_y + 0.09 * scale
    head_t_y = neck_y + 1.9 * head_r
    shoulder_y = chest_y + 0.05 * scale

    hips_h = np.array([0.0, pelvis_y, 0.0], dtype=np.float64)
    hips_t = np.array([0.0, hips_t_y, 0.0], dtype=np.float64)
    spine_t = np.array([0.0, spine_y, 0.0], dtype=np.float64)
    chest_t = np.array([0.0, chest_y, 0.0], dtype=np.float64)
    uchest_t = np.array([0.0, uchest_y, 0.0], dtype=np.float64)
    neck_t = np.array([0.0, neck_y, 0.0], dtype=np.float64)
    head_t = np.array([0.0, head_t_y, 0.0], dtype=np.float64)

    part_meshes: list[trimesh.Trimesh] = []
    part_weights: list[NDArray[np.float32]] = []

    def _append(m: trimesh.Trimesh, w: NDArray[np.float32]) -> None:
        part_meshes.append(m)
        part_weights.append(w)

    # Torso segments + Head
    _append(
        *_limb_box_with_weights(
            hips_h - np.array([0.0, 0.04 * scale, 0.0]),
            spine_t,
            torso_w * 0.94,
            0.19 * scale,
            primary_bone="hips",
            next_bone="spine",
        )
    )
    _append(
        *_limb_box_with_weights(
            spine_t,
            chest_t,
            torso_w * 0.98,
            0.20 * scale,
            primary_bone="spine",
            prev_bone="hips",
            next_bone="chest",
        )
    )
    _append(
        *_limb_box_with_weights(
            chest_t,
            uchest_t,
            torso_w,
            0.21 * scale,
            primary_bone="chest",
            prev_bone="spine",
            next_bone="upper_chest",
        )
    )
    _append(
        *_limb_box_with_weights(
            neck_t,
            head_t,
            head_r * 1.5,
            head_r * 1.6,
            primary_bone="head",
            prev_bone="neck",
        )
    )

    segments: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
        "hips": (hips_h, hips_t),
        "spine": (hips_t, spine_t),
        "chest": (spine_t, chest_t),
        "upper_chest": (chest_t, uchest_t),
        "neck": (uchest_t, neck_t),
        "head": (neck_t, head_t),
    }

    # Relaxed arms closer to torso pose challenges heat-diffusion weights cleanly!
    arm_drop = -0.10 if pose == "T_pose" else (-0.65 if pose == "A_pose" else -1.05)
    elbow_bend = float(rng.uniform(0.05, 0.28))

    for side_sign, suffix in ((1.0, "L"), (-1.0, "R")):
        eye_h = np.array(
            [side_sign * 0.30 * head_r, neck_y + 1.0 * head_r, 0.55 * head_r],
            dtype=np.float64,
        )
        segments[f"eye_{suffix}"] = (eye_h, eye_h + np.array([0.0, 0.0, 0.30 * head_r]))

        sh_head = chest_t + np.array([side_sign * 0.03 * scale, 0.03 * scale, 0.0])
        sh_tail = np.array([side_sign * shoulder_half, shoulder_y, 0.0], dtype=np.float64)
        arm_rot = _rodrigues(np.array([0.0, 0.0, 1.0]), side_sign * arm_drop)
        ua_dir = arm_rot @ np.array([side_sign, 0.0, 0.0], dtype=np.float64)
        elbow = sh_tail + ua_dir * ua_len
        fore_rot = _rodrigues(np.array([0.0, 1.0, 0.0]), -side_sign * elbow_bend)
        la_dir = fore_rot @ ua_dir
        wrist = elbow + la_dir * la_len
        hand_mid = wrist + la_dir * (0.55 * hand_len)
        hand_tip = wrist + la_dir * hand_len

        segments[f"shoulder_{suffix}"] = (sh_head, sh_tail)
        segments[f"upper_arm_{suffix}"] = (sh_tail, elbow)
        segments[f"lower_arm_{suffix}"] = (elbow, wrist)
        segments[f"hand_{suffix}"] = (wrist, hand_mid)

        _append(
            *_limb_box_with_weights(
                sh_tail,
                elbow,
                0.088 * scale,
                0.088 * scale,
                primary_bone=f"upper_arm_{suffix}",
                prev_bone=f"shoulder_{suffix}",
                next_bone=f"lower_arm_{suffix}",
            )
        )
        _append(
            *_limb_box_with_weights(
                elbow,
                wrist,
                0.075 * scale,
                0.075 * scale,
                primary_bone=f"lower_arm_{suffix}",
                prev_bone=f"upper_arm_{suffix}",
                next_bone=f"hand_{suffix}",
            )
        )
        _append(
            *_limb_box_with_weights(
                wrist,
                hand_tip,
                0.08 * scale,
                0.04 * scale,
                primary_bone=f"hand_{suffix}",
                prev_bone=f"lower_arm_{suffix}",
            )
        )

        # Legs (tight thighs near x = +-0.08m)
        hip_pos = np.array([side_sign * hip_x, leg_h * 0.96, 0.0], dtype=np.float64)
        knee_pos = np.array([side_sign * hip_x, leg_h * 0.50, 0.0], dtype=np.float64)
        ankle_pos = np.array([side_sign * hip_x, 0.07 * scale, 0.0], dtype=np.float64)
        foot_ball = ankle_pos + np.array([0.0, -0.04 * scale, 0.11 * scale], dtype=np.float64)
        toe_tip = ankle_pos + np.array([0.0, -0.045 * scale, 0.19 * scale], dtype=np.float64)

        segments[f"upper_leg_{suffix}"] = (hip_pos, knee_pos)
        segments[f"lower_leg_{suffix}"] = (knee_pos, ankle_pos)
        segments[f"foot_{suffix}"] = (ankle_pos, foot_ball)
        segments[f"toe_{suffix}"] = (foot_ball, toe_tip)

        _append(
            *_limb_box_with_weights(
                hip_pos,
                knee_pos,
                0.115 * scale,
                0.115 * scale,
                primary_bone=f"upper_leg_{suffix}",
                prev_bone="hips",
                next_bone=f"lower_leg_{suffix}",
            )
        )
        _append(
            *_limb_box_with_weights(
                knee_pos,
                ankle_pos,
                0.095 * scale,
                0.105 * scale,
                primary_bone=f"lower_leg_{suffix}",
                prev_bone=f"upper_leg_{suffix}",
                next_bone=f"foot_{suffix}",
            )
        )
        _append(
            *_limb_box_with_weights(
                ankle_pos,
                toe_tip,
                0.105 * scale,
                0.065 * scale,
                primary_bone=f"foot_{suffix}",
                prev_bone=f"lower_leg_{suffix}",
            )
        )

        if clothed:
            # Rigid shoulder pauldron floating outside deltoid -> follows shoulder/upper_arm ONLY
            pauldron = trimesh.creation.box(
                extents=[0.14 * scale, 0.09 * scale, 0.14 * scale]
            ).subdivide()
            pauldron_offset = (
                sh_tail + ua_dir * (0.18 * ua_len) + np.array([0.0, 0.05 * scale, 0.0])
            )
            pauldron.apply_translation(pauldron_offset)
            pw = np.zeros((len(pauldron.vertices), 24), dtype=np.float32)
            pw[:, _NAME_TO_ID[f"shoulder_{suffix}"]] = 0.65
            pw[:, _NAME_TO_ID[f"upper_arm_{suffix}"]] = 0.35
            _append(cast(trimesh.Trimesh, pauldron), pw)

    if clothed:
        # Draped hip tunic spanning hips down to mid-thigh with smooth L/R thigh weighting
        tunic = trimesh.creation.box(
            extents=[torso_w * 1.15, 0.28 * scale, 0.24 * scale]
        ).subdivide().subdivide()
        tunic_center = np.array([0.0, pelvis_y - 0.10 * scale, 0.0], dtype=np.float64)
        tunic.apply_translation(tunic_center)
        tv = np.asarray(tunic.vertices, dtype=np.float64)
        tw = np.zeros((tv.shape[0], 24), dtype=np.float64)
        h_frac = np.clip((tv[:, 1] - (pelvis_y - 0.24 * scale)) / (0.28 * scale), 0.15, 0.85)
        l_share = np.clip(0.5 + tv[:, 0] / max(0.18 * scale, 1e-4), 0.0, 1.0)
        tw[:, _NAME_TO_ID["hips"]] = h_frac
        tw[:, _NAME_TO_ID["upper_leg_L"]] = (1.0 - h_frac) * l_share
        tw[:, _NAME_TO_ID["upper_leg_R"]] = (1.0 - h_frac) * (1.0 - l_share)
        tw /= np.maximum(np.sum(tw, axis=1, keepdims=True), 1e-12)
        _append(cast(trimesh.Trimesh, tunic), tw.astype(np.float32))

    combined = cast(trimesh.Trimesh, trimesh.util.concatenate(part_meshes))
    gt_weights = np.vstack(part_weights).astype(np.float32)
    heads = np.stack([segments[name][0] for name in _HCORE_NAMES], axis=0)
    tails = np.stack([segments[name][1] for name in _HCORE_NAMES], axis=0)
    return combined, heads, tails, gt_weights


def _make_sample_from_geometry(
    *,
    item_id: str,
    artist_id: str,
    split: str,
    slice_tag: str,
    verts_world: NDArray[np.float32],
    faces: NDArray[np.int32],
    heads_world: NDArray[np.float64],
    tails_world: NDArray[np.float64],
    gt_weights_dense: NDArray[np.float32],
) -> SkinningSample:
    tm = trimesh.Trimesh(vertices=verts_world, faces=faces, process=False)
    canon = _trimesh_to_canonical(tm)
    graph = build_mesh_graph(canon, knn_k=6, seed=0)
    face_edges = _extract_face_edges(graph)
    rig = build_template_hierarchy_rig(
        heads_world,
        tails_world,
        template="H-Core",
        input_sha256=canon.meta.sha256,
    )
    heads_n = apply_affine_points(heads_world, graph.forward_transform).astype(np.float32)
    tails_n = apply_affine_points(tails_world, graph.forward_transform).astype(np.float32)
    bmin = np.asarray(canon.meta.bbox_min, dtype=np.float64)
    bmax = np.asarray(canon.meta.bbox_max, dtype=np.float64)
    bbox_diag = float(max(np.linalg.norm(bmax - bmin), 1e-6))

    return SkinningSample(
        item_id=item_id,
        artist_id=artist_id,
        split=split,
        slice_tag=slice_tag,
        mesh=canon,
        graph=graph,
        face_edges=face_edges,
        vertices_world=verts_world.astype(np.float32),
        faces=faces.astype(np.int32),
        rig=rig,
        bone_heads_norm=heads_n,
        bone_tails_norm=tails_n,
        bone_heads_world=heads_world.astype(np.float32),
        bone_parents=list(_BONE_PARENTS),
        bbox_diag_world=bbox_diag,
        gt_weights_dense=gt_weights_dense.astype(np.float32),
    )


def _assign_artist_splits(num_artists: int, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    artists = [f"skin-artist-{i:03d}" for i in range(num_artists)]
    ordered = [artists[int(i)] for i in rng.permutation(num_artists)]
    n_val = max(1, round(num_artists * 0.2))
    n_test = max(1, round(num_artists * 0.2))
    while len(ordered) - (n_val + n_test) < 1 and (n_val > 1 or n_test > 1):
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
    out: dict[str, str] = {}
    for idx, aid in enumerate(ordered):
        if idx < n_val:
            out[aid] = "val"
        elif idx < n_val + n_test:
            out[aid] = "test"
        else:
            out[aid] = "train"
    return out


def generate_synthetic_skin_dataset(
    *,
    num_samples: int = 48,
    seed: int = 42,
) -> dict[str, list[SkinningSample]]:
    """Generate leakage-free CC0 bare + clothed/armored humanoids with GT skin weights."""
    if num_samples < 6:
        raise ValueError("num_samples must be >= 6.")
    rng = np.random.default_rng(seed)
    num_artists = max(6, num_samples // 3)
    artist_splits = _assign_artist_splits(num_artists, seed + 77)
    poses = ("T_pose", "A_pose", "relaxed")

    splits: dict[str, list[SkinningSample]] = {"train": [], "val": [], "test": []}
    for idx in range(num_samples):
        artist_id = f"skin-artist-{idx % num_artists:03d}"
        split = artist_splits[artist_id]
        pose = poses[idx % len(poses)]
        clothed = (idx % 2) == 1
        slice_tag = "clothed_armored" if clothed else "bare"

        tm, heads_w, tails_w, gt_w = _build_skinning_humanoid(rng, pose=pose, clothed=clothed)
        sample = _make_sample_from_geometry(
            item_id=f"synth-skin-{idx:04d}",
            artist_id=artist_id,
            split=split,
            slice_tag=slice_tag,
            verts_world=np.asarray(tm.vertices, dtype=np.float32),
            faces=np.asarray(tm.faces, dtype=np.int32),
            heads_world=heads_w,
            tails_world=tails_w,
            gt_weights_dense=gt_w,
        )
        splits[split].append(sample)
    return splits


def augment_skinning_sample(
    sample: SkinningSample,
    *,
    mode: SkinAugmentMode,
    rng: np.random.Generator,
) -> SkinningSample:
    """Apply one of the 6 P3-17 augmentations cleanly while preserving valid GT weights."""
    verts = sample.vertices_world.copy().astype(np.float64)
    faces = sample.faces.copy()
    heads = np.asarray([b.head for b in sample.rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in sample.rig.bones], dtype=np.float64)
    gt_w = sample.gt_weights_dense.copy()

    if mode == "random_pose":
        pose_rots = {
            "upper_arm_L": (0.0, float(rng.uniform(-15, 15)), float(rng.uniform(-18, 18))),
            "upper_arm_R": (0.0, float(rng.uniform(-15, 15)), float(rng.uniform(-18, 18))),
            "lower_arm_L": (0.0, float(rng.uniform(-20, 20)), 0.0),
            "lower_arm_R": (0.0, float(rng.uniform(-20, 20)), 0.0),
            "upper_leg_L": (float(rng.uniform(-16, 16)), 0.0, 0.0),
            "upper_leg_R": (float(rng.uniform(-16, 16)), 0.0, 0.0),
            "spine": (float(rng.uniform(-10, 10)), float(rng.uniform(-10, 10)), 0.0),
        }
        gt_sparse = refine_skin_weights(gt_w, faces, max_influences=4, smooth_iters=0)
        verts = evaluate_lbs_pose(verts, sample.rig, gt_sparse, pose_rots).astype(np.float64)
        # Deform bone endpoints rigidly using one-hot bone weights
        eye_idx = np.arange(len(sample.rig.bones), dtype=np.int32)[:, None]
        eye_w = np.ones((len(sample.rig.bones), 1), dtype=np.float32)
        from rigcore.schema import SparseSkinWeights

        bone_sp = SparseSkinWeights(indices=eye_idx, weights=eye_w)
        heads = evaluate_lbs_pose(heads, sample.rig, bone_sp, pose_rots).astype(np.float64)
        tails = evaluate_lbs_pose(tails, sample.rig, bone_sp, pose_rots).astype(np.float64)

    elif mode == "scale_proportion_jitter":
        scale_xyz = rng.uniform(0.88, 1.14, size=(3,))
        verts *= scale_xyz[None, :]
        heads *= scale_xyz[None, :]
        tails *= scale_xyz[None, :]

    elif mode == "noise":
        sigma = 0.004 * sample.bbox_diag_world
        verts += rng.normal(loc=0.0, scale=sigma, size=verts.shape)

    elif mode == "remesh":
        # Loop-midpoint edge subdivision + averaged vertex weights -> topological remesh
        v0 = verts
        f0 = faces
        n0 = v0.shape[0]
        edge_to_mid: dict[tuple[int, int], int] = {}
        new_verts: list[NDArray[np.float64]] = [v0[i] for i in range(n0)]
        new_w: list[NDArray[np.float32]] = [gt_w[i] for i in range(n0)]

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            found = edge_to_mid.get(key)
            if found is not None:
                return found
            mid_idx = len(new_verts)
            new_verts.append(0.5 * (v0[a] + v0[b]))
            w_avg = (0.5 * (gt_w[a] + gt_w[b])).astype(np.float32)
            w_avg /= max(float(np.sum(w_avg)), 1e-12)
            new_w.append(w_avg)
            edge_to_mid[key] = mid_idx
            return mid_idx

        new_faces: list[tuple[int, int, int]] = []
        # Subdivide first ~35% faces or all if small to alter topology cleanly
        limit = min(int(f0.shape[0]), 600)
        for a_raw, b_raw, c_raw in f0[:limit]:
            a, b, c = int(a_raw), int(b_raw), int(c_raw)
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            new_faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        verts = np.asarray(new_verts, dtype=np.float64)
        gt_w = np.asarray(new_w, dtype=np.float32)
        faces = np.asarray(new_faces, dtype=np.int32)

    elif mode == "partial_occlusion":
        # Occlude faces within a small random sphere while keeping majority of character
        center = verts[int(rng.integers(0, verts.shape[0]))]
        rad = 0.14 * sample.bbox_diag_world
        tri_centers = np.mean(verts[faces], axis=1)
        keep_face_mask = np.linalg.norm(tri_centers - center[None, :], axis=1) > rad
        if int(np.sum(keep_face_mask)) >= max(16, int(0.5 * faces.shape[0])):
            kept_faces = faces[keep_face_mask]
            used_verts = np.unique(kept_faces.reshape(-1))
            remap = np.full((verts.shape[0],), -1, dtype=np.int32)
            remap[used_verts] = np.arange(used_verts.shape[0], dtype=np.int32)
            verts = verts[used_verts]
            gt_w = gt_w[used_verts]
            faces = remap[kept_faces]

    elif mode == "mirror":
        verts[:, 0] = -verts[:, 0]
        heads[:, 0] = -heads[:, 0]
        tails[:, 0] = -tails[:, 0]
        faces = faces[:, [0, 2, 1]].copy()
        gt_w = gt_w[:, _MIRROR_PERM].copy()

    return _make_sample_from_geometry(
        item_id=f"{sample.item_id}-{mode}",
        artist_id=sample.artist_id,
        split=sample.split,
        slice_tag=sample.slice_tag,
        verts_world=verts.astype(np.float32),
        faces=faces,
        heads_world=heads,
        tails_world=tails,
        gt_weights_dense=gt_w,
    )


def setup_ddp_if_available() -> tuple[int, int, bool]:
    """Initialize PyTorch DDP process group when launched via torchrun (WORLD_SIZE > 1)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() and os.name != "nt" else "gloo"
        dist.init_process_group(backend=backend)
        return rank, world_size, True
    return rank, world_size, dist.is_initialized()


def _build_skin_model(kind: SkinModelKind) -> nn.Module:
    if kind == "mesh_graph_gnn":
        return MeshGraphSkinWeightNet(num_bones=24, d_model=96, num_gnn_layers=3, nhead=4)
    return PointMLPSkinBaseline(num_bones=24, d_model=64)


def _eval_learned_model(
    model: nn.Module,
    samples: list[SkinningSample],
    device: torch.device,
) -> tuple[dict[str, Any], float]:
    model.eval()
    pred_sparse_list = []
    gt_list = []
    verts_list = []
    rigs_list = []
    diags_list = []
    slices_list = []
    total_ms = 0.0

    for s in samples:
        node_t = torch.from_numpy(s.graph.node_features).float().to(device)
        edge_idx_t = torch.from_numpy(s.graph.edge_index.astype(np.int64)).long().to(device)
        edge_feat_t = torch.from_numpy(s.graph.edge_features).float().to(device)
        heads_t = torch.from_numpy(s.bone_heads_norm).float().to(device)
        tails_t = torch.from_numpy(s.bone_tails_norm).float().to(device)
        parents_t = torch.tensor(s.bone_parents, dtype=torch.long, device=device)

        t0 = time.perf_counter()
        with torch.no_grad():
            pred_w, _ = model(node_t, edge_idx_t, edge_feat_t, heads_t, tails_t, parents_t)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_ms += (time.perf_counter() - t0) * 1000.0

        dense_np = pred_w.detach().cpu().numpy().astype(np.float64)
        pred_sp = refine_skin_weights(dense_np, s.faces, max_influences=4, smooth_iters=1)
        pred_sparse_list.append(pred_sp)
        gt_list.append(s.gt_weights_dense)
        verts_list.append(s.vertices_world)
        rigs_list.append(s.rig)
        diags_list.append(s.bbox_diag_world)
        slices_list.append(s.slice_tag)

    metrics = evaluate_skin_predictions(
        pred_sparse_list,
        gt_list,
        verts_list,
        rigs_list,
        diags_list,
        slice_tags=slices_list,
    )
    return metrics, total_ms / max(len(samples), 1)


def _train_single_skin_model(
    kind: SkinModelKind,
    *,
    train_samples: list[SkinningSample],
    val_samples: list[SkinningSample],
    test_samples: list[SkinningSample],
    epochs: int,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    _, _, is_ddp = setup_ddp_if_available()
    base_model = _build_skin_model(kind).to(device)
    train_model: nn.Module = DDP(base_model) if is_ddp else base_model

    optimizer = torch.optim.AdamW(train_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Pre-augment 1 lightweight copy per train item using mirror/scale so epoch runtime stays tight
    aug_pool: list[SkinningSample] = list(train_samples)
    for idx, s in enumerate(train_samples):
        aug_mode = ALL_SKIN_AUGMENTATIONS[idx % len(ALL_SKIN_AUGMENTATIONS)]
        aug_pool.append(augment_skinning_sample(s, mode=aug_mode, rng=rng))

    best_val_deform = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    start_t = time.perf_counter()

    for epoch in range(max(epochs, 1)):
        train_model.train()
        perm = rng.permutation(len(aug_pool))
        for s_idx in perm:
            s = aug_pool[int(s_idx)]
            node_t = torch.from_numpy(s.graph.node_features).float().to(device)
            edge_idx_t = torch.from_numpy(s.graph.edge_index.astype(np.int64)).long().to(device)
            edge_feat_t = torch.from_numpy(s.graph.edge_features).float().to(device)
            face_edge_t = torch.from_numpy(s.face_edges).long().to(device)
            heads_n_t = torch.from_numpy(s.bone_heads_norm).float().to(device)
            tails_n_t = torch.from_numpy(s.bone_tails_norm).float().to(device)
            heads_w_t = torch.from_numpy(s.bone_heads_world).float().to(device)
            verts_w_t = torch.from_numpy(s.vertices_world).float().to(device)
            gt_w_t = torch.from_numpy(s.gt_weights_dense).float().to(device)
            parents_t = torch.tensor(s.bone_parents, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_w, _ = train_model(
                    node_t, edge_idx_t, edge_feat_t, heads_n_t, tails_n_t, parents_t
                )
                loss, _ = compute_skin_weight_loss(
                    pred_w,
                    gt_w_t,
                    verts_w_t,
                    face_edge_t,
                    heads_w_t,
                    parents_t,
                    s.bbox_diag_world,
                    num_random_poses=2,
                    generator=gen,
                )
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        if (epoch + 1) % max(1, min(5, epochs)) == 0 or epoch == epochs - 1:
            val_rep, _ = _eval_learned_model(base_model, val_samples, device)
            if float(val_rep["deformation_error_mean"]) <= best_val_deform:
                best_val_deform = float(val_rep["deformation_error_mean"])
                best_state = {
                    k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()
                }

    train_seconds = time.perf_counter() - start_t
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    base_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_path = output_dir / f"{kind}.safetensors"
    sha256 = save_verified_safetensors(
        best_state,
        ckpt_path,
        metadata={"task": "P3-12", "kind": kind, "seed": str(seed)},
    )

    test_metrics, latency_ms = _eval_learned_model(base_model, test_samples, device)
    test_metrics["best_val_deformation_error"] = best_val_deform
    test_metrics["param_count"] = sum(int(p.numel()) for p in base_model.parameters())
    test_metrics["train_seconds"] = float(train_seconds)
    test_metrics["latency_ms_per_mesh"] = float(latency_ms)
    test_metrics["peak_vram_mb"] = float(peak_vram_mb)
    test_metrics["checkpoint_path"] = str(ckpt_path)
    test_metrics["sha256"] = sha256
    return test_metrics


def _eval_classical_baseline(
    method: Literal["heat_diffusion", "geodesic_voxel"],
    samples: list[SkinningSample],
) -> dict[str, Any]:
    pred_list = []
    start = time.perf_counter()
    for s in samples:
        if method == "heat_diffusion":
            sp = compute_classical_skin_weights(
                s.vertices_world, s.faces, s.rig, max_influences=4
            )
        else:
            sp = compute_geodesic_voxel_weights(
                s.vertices_world, s.faces, s.rig, resolution=88, max_influences=4
            )
        pred_list.append(sp)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    rep = evaluate_skin_predictions(
        pred_list,
        [s.gt_weights_dense for s in samples],
        [s.vertices_world for s in samples],
        [s.rig for s in samples],
        [s.bbox_diag_world for s in samples],
        slice_tags=[s.slice_tag for s in samples],
    )
    rep["latency_ms_per_mesh"] = elapsed_ms / max(len(samples), 1)
    return rep


def run_skin_weights_benchmark(
    *,
    output_dir: Path,
    num_samples: int = 48,
    epochs: int = 40,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    """Train MeshGraphSkinWeightNet & compare against heat, geodesic voxel, and PointMLP."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )

    splits = generate_synthetic_skin_dataset(num_samples=num_samples, seed=seed)
    train_s, val_s, test_s = splits["train"], splits["val"], splits["test"]

    heat_rep = _eval_classical_baseline("heat_diffusion", test_s)
    gvb_rep = _eval_classical_baseline("geodesic_voxel", test_s)

    point_rep = _train_single_skin_model(
        "point_mlp_baseline",
        train_samples=train_s,
        val_samples=val_s,
        test_samples=test_s,
        epochs=epochs,
        seed=seed,
        device=resolved_device,
        output_dir=output_dir,
    )
    gnn_rep = _train_single_skin_model(
        "mesh_graph_gnn",
        train_samples=train_s,
        val_samples=val_s,
        test_samples=test_s,
        epochs=epochs,
        seed=seed,
        device=resolved_device,
        output_dir=output_dir,
    )

    point_rep["comparison_vs_baselines"] = compare_skin_against_baselines(
        point_rep,
        {"heat_diffusion": heat_rep, "geodesic_voxel": gvb_rep},
    )
    gnn_rep["comparison_vs_baselines"] = compare_skin_against_baselines(
        gnn_rep,
        {
            "heat_diffusion": heat_rep,
            "geodesic_voxel": gvb_rep,
            "point_mlp_baseline": point_rep,
        },
    )

    report = {
        "device": str(resolved_device),
        "seed": seed,
        "epochs": epochs,
        "split_counts": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "methods": {
            "heat_diffusion": heat_rep,
            "geodesic_voxel": gvb_rep,
            "point_mlp_baseline": point_rep,
            "mesh_graph_gnn": gnn_rep,
        },
    }
    (output_dir / "skin_weights_benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark P3-12..P3-17 skin weights.")
    parser.add_argument("--output-dir", type=Path, default=Path("ml/runs/p3_m5_skin_benchmark"))
    parser.add_argument("--num-samples", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    report = run_skin_weights_benchmark(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

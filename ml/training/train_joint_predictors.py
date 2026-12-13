"""Training, calibration, and benchmark CLI for P3-07..P3-09 H-Core joint predictors."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from numpy.typing import NDArray

from gpu_worker.models import (
    ArchitectureName,
    OffsetVotingJointNet,
    PerJointConfidenceCalibrator,
    TransformerJointDecoderNet,
    compute_binary_calibration,
    save_verified_safetensors,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.features import apply_affine_points, build_point_cloud
from meshcore.parsers import SupportedFormat
from ml.eval.joint_metrics import compare_against_baseline, evaluate_joint_predictions
from rigcore.baseline.joints import fit_template_joints_from_landmarks
from rigcore.templates.humanoid import H_CORE_TEMPLATE

ModelKind = Literal["offset_voting", "transformer_decoder"]

_HCORE_SPEC_NAMES: tuple[str, ...] = H_CORE_TEMPLATE.bone_names


@dataclass(frozen=True)
class SyntheticHumanoidRigSample:
    """Synthetic articulated CC0 humanoid mesh with exact 24-bone H-Core GT and landmarks."""

    item_id: str
    source_asset_id: str
    artist_id: str
    split: str
    pose: str
    mesh: CanonicalMesh
    features_norm: NDArray[np.float32]  # [M, 8]
    forward_transform: NDArray[np.float64]
    inverse_transform: NDArray[np.float64]
    bbox_diag_world: float
    bbox_diag_norm: float
    gt_heads_world: NDArray[np.float64]  # [24, 3]
    gt_tails_world: NDArray[np.float64]  # [24, 3]
    gt_heads_norm: NDArray[np.float32]  # [24, 3]
    gt_tails_norm: NDArray[np.float32]  # [24, 3]
    landmarks_gt_world: dict[str, tuple[float, float, float]]
    landmarks_noisy_world: dict[str, tuple[float, float, float]]


def _concat_parts(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return cast(trimesh.Trimesh, trimesh.util.concatenate(parts))


def _box_part(
    extents: tuple[float, float, float],
    center: tuple[float, float, float],
) -> trimesh.Trimesh:
    part = trimesh.creation.box(extents=list(extents))
    part.apply_translation(list(center))
    return cast(trimesh.Trimesh, part)


def _limb_box_between(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    width: float,
    depth: float,
) -> trimesh.Trimesh:
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-4:
        return _box_part((width, 0.02, depth), (float(p0[0]), float(p0[1]), float(p0[2])))
    mid = 0.5 * (p0 + p1)
    box = trimesh.creation.box(extents=[width, length, depth])
    rot = trimesh.geometry.align_vectors(np.array([0.0, 1.0, 0.0]), vec / length)
    box.apply_transform(rot)
    box.apply_translation(mid)
    return cast(trimesh.Trimesh, box)


def _rodrigues(axis: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    u = axis / max(float(np.linalg.norm(axis)), 1e-8)
    k = np.array(
        [
            [0.0, -u[2], u[1]],
            [u[2], 0.0, -u[0]],
            [-u[1], u[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * k + (1.0 - math.cos(angle_rad)) * (
        k @ k
    )


def _trimesh_to_canonical(tm: trimesh.Trimesh) -> CanonicalMesh:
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
    meta.sha256 = compute_canonical_hash(mesh)
    return mesh


def _build_articulated_humanoid(
    rng: np.random.Generator,
    *,
    pose: str,
) -> tuple[
    trimesh.Trimesh,
    NDArray[np.float64],
    NDArray[np.float64],
    dict[str, tuple[float, float, float]],
]:
    """Build articulated CC0 humanoid mesh + exact 24 H-Core bone (head, tail) + 22 landmarks."""
    scale = float(rng.uniform(0.86, 1.16))
    torso_w = float(rng.uniform(0.28, 0.37)) * scale
    shoulder_half = 0.56 * torso_w + float(rng.uniform(0.0, 0.03)) * scale
    hip_x = 0.30 * torso_w + float(rng.uniform(0.005, 0.02)) * scale
    leg_h = float(rng.uniform(0.75, 0.88)) * scale
    upper_arm_len = float(rng.uniform(0.22, 0.27)) * scale
    lower_arm_len = float(rng.uniform(0.21, 0.26)) * scale
    hand_len = float(rng.uniform(0.08, 0.11)) * scale
    head_r = float(rng.uniform(0.105, 0.145)) * scale
    torso_lean_z = float(rng.uniform(-0.02, 0.03)) * scale

    pelvis_y = leg_h + 0.06 * scale
    hips_tail_y = pelvis_y + 0.10 * scale
    mid_spine_y = hips_tail_y + 0.12 * scale
    chest_y = mid_spine_y + 0.14 * scale
    neck_base_y = chest_y + 0.12 * scale
    head_base_y = neck_base_y + 0.09 * scale
    chin_y = head_base_y - 0.01 * scale
    head_center_y = head_base_y + head_r * 0.95
    head_top_y = head_center_y + head_r
    shoulder_y = chest_y + 0.05 * scale

    # Axial spine segments
    hips_h = np.array([0.0, pelvis_y, 0.0], dtype=np.float64)
    hips_t = np.array([0.0, hips_tail_y, torso_lean_z * 0.2], dtype=np.float64)
    spine_t = np.array([0.0, mid_spine_y, torso_lean_z * 0.5], dtype=np.float64)
    chest_t = np.array([0.0, chest_y, torso_lean_z * 0.8], dtype=np.float64)
    upper_chest_t = np.array([0.0, neck_base_y, torso_lean_z], dtype=np.float64)
    neck_t = np.array([0.0, head_base_y, torso_lean_z], dtype=np.float64)
    head_t = np.array([0.0, head_top_y, torso_lean_z], dtype=np.float64)

    parts: list[trimesh.Trimesh] = [
        _box_part((torso_w * 0.92, 0.16 * scale, 0.20 * scale), tuple(hips_h)),
        _limb_box_between(hips_t, upper_chest_t, torso_w, 0.22 * scale),
        _limb_box_between(upper_chest_t, neck_t, 0.10 * scale, 0.10 * scale),
    ]
    head_mesh = trimesh.creation.icosphere(subdivisions=2, radius=head_r)
    head_mesh.apply_translation([0.0, head_center_y, torso_lean_z])
    parts.append(head_mesh)

    segments: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
        "hips": (hips_h, hips_t),
        "spine": (hips_t, spine_t),
        "chest": (spine_t, chest_t),
        "upper_chest": (chest_t, upper_chest_t),
        "neck": (upper_chest_t, neck_t),
        "head": (neck_t, head_t),
    }

    landmarks: dict[str, tuple[float, float, float]] = {
        "head_top": (0.0, float(head_top_y), float(torso_lean_z)),
        "chin": (0.0, float(chin_y), float(torso_lean_z + 0.08 * scale)),
        "neck_base": (float(upper_chest_t[0]), float(upper_chest_t[1]), float(upper_chest_t[2])),
        "chest": (float(chest_t[0]), float(chest_t[1]), float(chest_t[2] + 0.09 * scale)),
        "mid_spine": (float(spine_t[0]), float(spine_t[1]), float(spine_t[2])),
        "pelvis": (float(hips_h[0]), float(hips_h[1]), float(hips_h[2])),
    }

    if pose == "T_pose":
        base_arm_drop = float(rng.uniform(-0.08, 0.08))
        elbow_bend = float(rng.uniform(0.02, 0.18))
    elif pose == "A_pose":
        base_arm_drop = float(rng.uniform(-0.68, -0.45))
        elbow_bend = float(rng.uniform(0.05, 0.25))
    elif pose == "relaxed":
        base_arm_drop = float(rng.uniform(-1.05, -0.78))
        elbow_bend = float(rng.uniform(0.15, 0.42))
    else:  # raised
        base_arm_drop = float(rng.uniform(0.35, 0.75))
        elbow_bend = float(rng.uniform(0.10, 0.35))

    knee_bend_z = float(rng.uniform(0.0, 0.04)) * scale
    leg_splay = float(rng.uniform(0.0, 0.04)) * scale

    for side_sign, suffix in ((1.0, "L"), (-1.0, "R")):
        # Eye bone inside head
        eye_h = np.array(
            [
                side_sign * 0.30 * head_r,
                head_center_y + 0.10 * head_r,
                torso_lean_z + 0.52 * head_r,
            ],
            dtype=np.float64,
        )
        eye_t = eye_h + np.array([0.0, 0.0, 0.35 * head_r], dtype=np.float64)
        segments[f"eye_{suffix}"] = (eye_h, eye_t)

        # Clavicle/shoulder + articulated upper_arm + lower_arm + hand
        sh_head = chest_t + np.array([side_sign * 0.03 * scale, 0.03 * scale, 0.0])
        sh_tail = np.array([side_sign * shoulder_half, shoulder_y, torso_lean_z], dtype=np.float64)

        arm_rot = _rodrigues(np.array([0.0, 0.0, 1.0]), side_sign * base_arm_drop)
        ua_dir = arm_rot @ np.array([side_sign, 0.0, 0.0], dtype=np.float64)
        elbow_pos = sh_tail + ua_dir * upper_arm_len

        forearm_rot = _rodrigues(np.array([0.0, 1.0, 0.0]), -side_sign * elbow_bend)
        la_dir = forearm_rot @ ua_dir
        wrist_pos = elbow_pos + la_dir * lower_arm_len
        hand_mid = wrist_pos + la_dir * (0.55 * hand_len)
        hand_tip = wrist_pos + la_dir * hand_len

        segments[f"shoulder_{suffix}"] = (sh_head, sh_tail)
        segments[f"upper_arm_{suffix}"] = (sh_tail, elbow_pos)
        segments[f"lower_arm_{suffix}"] = (elbow_pos, wrist_pos)
        segments[f"hand_{suffix}"] = (wrist_pos, hand_mid)

        parts.append(_limb_box_between(sh_tail, elbow_pos, 0.09 * scale, 0.09 * scale))
        parts.append(_limb_box_between(elbow_pos, wrist_pos, 0.075 * scale, 0.075 * scale))
        parts.append(_limb_box_between(wrist_pos, hand_tip, 0.08 * scale, 0.04 * scale))

        landmarks[f"shoulder_{suffix}"] = (float(sh_tail[0]), float(sh_tail[1]), float(sh_tail[2]))
        landmarks[f"elbow_{suffix}"] = (
            float(elbow_pos[0]),
            float(elbow_pos[1]),
            float(elbow_pos[2]),
        )
        landmarks[f"wrist_{suffix}"] = (
            float(wrist_pos[0]),
            float(wrist_pos[1]),
            float(wrist_pos[2]),
        )
        landmarks[f"hand_tip_{suffix}"] = (
            float(hand_tip[0]),
            float(hand_tip[1]),
            float(hand_tip[2]),
        )

        # Legs: hip -> knee -> ankle -> foot -> toe
        hip_pos = np.array([side_sign * hip_x, leg_h * 0.96, 0.0], dtype=np.float64)
        knee_pos = np.array(
            [side_sign * (hip_x + leg_splay * 0.4), leg_h * 0.50, knee_bend_z],
            dtype=np.float64,
        )
        ankle_pos = np.array(
            [side_sign * (hip_x + leg_splay), 0.07 * scale, 0.0],
            dtype=np.float64,
        )
        foot_ball = ankle_pos + np.array([0.0, -0.04 * scale, 0.11 * scale], dtype=np.float64)
        toe_tip = ankle_pos + np.array([0.0, -0.045 * scale, 0.19 * scale], dtype=np.float64)

        segments[f"upper_leg_{suffix}"] = (hip_pos, knee_pos)
        segments[f"lower_leg_{suffix}"] = (knee_pos, ankle_pos)
        segments[f"foot_{suffix}"] = (ankle_pos, foot_ball)
        segments[f"toe_{suffix}"] = (foot_ball, toe_tip)

        parts.append(_limb_box_between(hip_pos, knee_pos, 0.13 * scale, 0.13 * scale))
        parts.append(_limb_box_between(knee_pos, ankle_pos, 0.10 * scale, 0.11 * scale))
        parts.append(_limb_box_between(ankle_pos, toe_tip, 0.11 * scale, 0.07 * scale))

        landmarks[f"hip_{suffix}"] = (float(hip_pos[0]), float(hip_pos[1]), float(hip_pos[2]))
        landmarks[f"knee_{suffix}"] = (float(knee_pos[0]), float(knee_pos[1]), float(knee_pos[2]))
        landmarks[f"ankle_{suffix}"] = (
            float(ankle_pos[0]),
            float(ankle_pos[1]),
            float(ankle_pos[2]),
        )
        landmarks[f"toe_{suffix}"] = (float(toe_tip[0]), float(toe_tip[1]), float(toe_tip[2]))

    gt_heads = np.stack([segments[name][0] for name in _HCORE_SPEC_NAMES], axis=0)
    gt_tails = np.stack([segments[name][1] for name in _HCORE_SPEC_NAMES], axis=0)
    combined = _concat_parts(parts)
    return combined, gt_heads, gt_tails, landmarks


def _assign_artist_splits(num_artists: int, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    artist_ids = [f"synth-rig-artist-{i:03d}" for i in range(num_artists)]
    perm = rng.permutation(num_artists)
    ordered = [artist_ids[int(i)] for i in perm]

    n_val = max(1, round(num_artists * 0.2))
    n_test = max(1, round(num_artists * 0.2))
    while len(ordered) - (n_val + n_test) < 1 and (n_val > 1 or n_test > 1):
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1

    assignments: dict[str, str] = {}
    for idx, aid in enumerate(ordered):
        if idx < n_val:
            assignments[aid] = "val"
        elif idx < n_val + n_test:
            assignments[aid] = "test"
        else:
            assignments[aid] = "train"
    return assignments


def generate_synthetic_humanoid_rig_dataset(
    *,
    num_samples: int = 120,
    seed: int = 42,
    model_points: int = 512,
    landmark_noise_frac: float = 0.032,
) -> dict[str, list[SyntheticHumanoidRigSample]]:
    """Generate leakage-free CC0 articulated humanoids with GT 24-bone H-Core joints."""
    if num_samples < 6:
        raise ValueError("num_samples must be >= 6.")

    rng = np.random.default_rng(seed)
    num_artists = max(6, num_samples // 3)
    artist_splits = _assign_artist_splits(num_artists, seed + 101)
    poses = ("T_pose", "A_pose", "relaxed", "raised")

    splits: dict[str, list[SyntheticHumanoidRigSample]] = {"train": [], "val": [], "test": []}
    for idx in range(num_samples):
        artist_id = f"synth-rig-artist-{idx % num_artists:03d}"
        split = artist_splits[artist_id]
        pose = poses[idx % len(poses)]

        tm, gt_heads_w, gt_tails_w, lm_gt = _build_articulated_humanoid(rng, pose=pose)
        canon = _trimesh_to_canonical(tm)
        pc = build_point_cloud(canon, num_points=2048, seed=seed + idx * 17)

        sample_rng = np.random.default_rng(seed + idx * 31)
        choice = sample_rng.choice(pc.xyz.shape[0], size=model_points, replace=False)
        feat8 = np.concatenate([pc.xyz, pc.normals, pc.curvature], axis=1)[choice].astype(
            np.float32
        )

        bmin = np.asarray(canon.meta.bbox_min, dtype=np.float64)
        bmax = np.asarray(canon.meta.bbox_max, dtype=np.float64)
        bbox_diag_world = float(max(np.linalg.norm(bmax - bmin), 1e-6))

        verts_norm = apply_affine_points(canon.vertices, pc.forward_transform)
        bmin_n = np.min(verts_norm, axis=0)
        bmax_n = np.max(verts_norm, axis=0)
        bbox_diag_norm = float(max(np.linalg.norm(bmax_n - bmin_n), 1e-6))

        gt_heads_n = apply_affine_points(gt_heads_w, pc.forward_transform).astype(np.float32)
        gt_tails_n = apply_affine_points(gt_tails_w, pc.forward_transform).astype(np.float32)

        noise_sigma = landmark_noise_frac * bbox_diag_world
        lm_noisy: dict[str, tuple[float, float, float]] = {}
        for lid, coord in lm_gt.items():
            delta = sample_rng.normal(loc=0.0, scale=noise_sigma, size=(3,))
            lm_noisy[lid] = (
                float(coord[0] + delta[0]),
                float(coord[1] + delta[1]),
                float(coord[2] + delta[2]),
            )

        splits[split].append(
            SyntheticHumanoidRigSample(
                item_id=f"synth-rig-{idx:04d}",
                source_asset_id=f"asset-rig-{idx:04d}",
                artist_id=artist_id,
                split=split,
                pose=pose,
                mesh=canon,
                features_norm=feat8,
                forward_transform=pc.forward_transform,
                inverse_transform=pc.inverse_transform,
                bbox_diag_world=bbox_diag_world,
                bbox_diag_norm=bbox_diag_norm,
                gt_heads_world=gt_heads_w,
                gt_tails_world=gt_tails_w,
                gt_heads_norm=gt_heads_n,
                gt_tails_norm=gt_tails_n,
                landmarks_gt_world=lm_gt,
                landmarks_noisy_world=lm_noisy,
            )
        )
    return splits


def _build_joint_model(kind: ModelKind, *, architecture: ArchitectureName) -> nn.Module:
    if kind == "offset_voting":
        return OffsetVotingJointNet(backbone=architecture, emb_dim=128, hidden_dim=128, pair_dim=64)
    return TransformerJointDecoderNet(
        backbone=architecture,
        emb_dim=128,
        d_model=128,
        nhead=4,
        num_layers=3,
    )


def _collate_samples(
    samples: list[SyntheticHumanoidRigSample],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pts = torch.from_numpy(np.stack([s.features_norm for s in samples], axis=0)).float()
    heads = torch.from_numpy(np.stack([s.gt_heads_norm for s in samples], axis=0)).float()
    tails = torch.from_numpy(np.stack([s.gt_tails_norm for s in samples], axis=0)).float()
    diags = torch.tensor([s.bbox_diag_norm for s in samples], dtype=torch.float32)
    return pts, heads, tails, diags


def _predict_batch(
    model: nn.Module,
    samples: list[SyntheticHumanoidRigSample],
    device: torch.device,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    pts_t, _, _, _ = _collate_samples(samples)
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        pred_h_t, pred_t_t, conf_logits_t = model(pts_t.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    pred_h_norm = pred_h_t.cpu().numpy().astype(np.float64)
    pred_t_norm = pred_t_t.cpu().numpy().astype(np.float64)
    conf_logits = conf_logits_t.cpu().numpy().astype(np.float64)

    world_heads = np.stack(
        [
            apply_affine_points(pred_h_norm[i], samples[i].inverse_transform)
            for i in range(len(samples))
        ],
        axis=0,
    )
    world_tails = np.stack(
        [
            apply_affine_points(pred_t_norm[i], samples[i].inverse_transform)
            for i in range(len(samples))
        ],
        axis=0,
    )
    latency_ms = elapsed_ms / max(len(samples), 1)
    return world_heads, world_tails, conf_logits, latency_ms


def _eval_landmark_baseline(
    samples: list[SyntheticHumanoidRigSample],
    *,
    noisy: bool,
) -> dict[str, Any]:
    pred_heads: list[NDArray[np.float64]] = []
    pred_tails: list[NDArray[np.float64]] = []
    gt_heads: list[NDArray[np.float64]] = []
    gt_tails: list[NDArray[np.float64]] = []
    diags: list[float] = []

    for s in samples:
        lms = s.landmarks_noisy_world if noisy else s.landmarks_gt_world
        rig = fit_template_joints_from_landmarks(
            lms,
            vertices=s.mesh.vertices,
            template="H-Core",
            enforce_symmetry=True,
            input_sha256=s.mesh.meta.sha256,
        )
        pred_heads.append(np.asarray([b.head for b in rig.bones], dtype=np.float64))
        pred_tails.append(np.asarray([b.tail for b in rig.bones], dtype=np.float64))
        gt_heads.append(s.gt_heads_world)
        gt_tails.append(s.gt_tails_world)
        diags.append(s.bbox_diag_world)

    return evaluate_joint_predictions(
        np.stack(pred_heads, axis=0),
        np.stack(pred_tails, axis=0),
        np.stack(gt_heads, axis=0),
        np.stack(gt_tails, axis=0),
        np.asarray(diags, dtype=np.float64),
    )


def _train_and_evaluate_model(
    kind: ModelKind,
    *,
    architecture: ArchitectureName,
    train_samples: list[SyntheticHumanoidRigSample],
    val_samples: list[SyntheticHumanoidRigSample],
    test_samples: list[SyntheticHumanoidRigSample],
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    output_dir: Path,
    accuracy_threshold: float,
) -> dict[str, Any]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = _build_joint_model(kind, architecture=architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_pts, train_h, train_t, train_d = _collate_samples(train_samples)
    best_val_j2j = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)

    val_gt_h = np.stack([s.gt_heads_world for s in val_samples], axis=0)
    val_gt_t = np.stack([s.gt_tails_world for s in val_samples], axis=0)
    val_diags = np.asarray([s.bbox_diag_world for s in val_samples], dtype=np.float64)

    n_train = int(train_pts.shape[0])
    train_start = time.perf_counter()

    for _epoch in range(max(epochs, 1)):
        model.train()
        perm = rng.permutation(n_train)
        for start_idx in range(0, n_train, batch_size):
            idx_t = torch.from_numpy(perm[start_idx : start_idx + batch_size]).long()
            bx = train_pts[idx_t].to(device)
            bh = train_h[idx_t].to(device)
            bt = train_t[idx_t].to(device)
            bd = train_d[idx_t].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_h, pred_t, conf_logits = model(bx)
                loss_pos = F.smooth_l1_loss(pred_h, bh, beta=0.02) + F.smooth_l1_loss(
                    pred_t, bt, beta=0.02
                )
                pred_len = torch.norm(pred_t - pred_h, dim=-1)
                gt_len = torch.norm(bt - bh, dim=-1)
                loss_len = F.l1_loss(pred_len, gt_len)

                err_norm = torch.norm(pred_h.detach() - bh, dim=-1) / torch.clamp(
                    bd.unsqueeze(1), min=1e-6
                )
                conf_targets = (err_norm <= accuracy_threshold).float()
                loss_conf = F.binary_cross_entropy_with_logits(conf_logits, conf_targets)
                loss = loss_pos + 0.5 * loss_len + 0.15 * loss_conf

            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        vh_w, vt_w, _, _ = _predict_batch(model, val_samples, device)
        val_metrics = evaluate_joint_predictions(vh_w, vt_w, val_gt_h, val_gt_t, val_diags)
        if float(val_metrics["cd_j2j_mean"]) <= best_val_j2j:
            best_val_j2j = float(val_metrics["cd_j2j_mean"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Save verified safetensors checkpoint
    ckpt_path = output_dir / f"{kind}_{architecture}.safetensors"
    sha256 = save_verified_safetensors(
        best_state,
        ckpt_path,
        metadata={"model_kind": kind, "backbone": architecture, "seed": str(seed)},
    )

    # Fit post-hoc per-joint confidence calibrator on validation split (P3-09)
    val_pred_h, _, val_conf_logits, _ = _predict_batch(model, val_samples, device)
    val_err = np.linalg.norm(val_pred_h - val_gt_h, axis=2) / np.maximum(val_diags, 1e-6)[:, None]
    val_targets = (val_err <= accuracy_threshold).astype(np.float32)

    calibrator = PerJointConfidenceCalibrator.fit(
        torch.from_numpy(val_conf_logits).float(),
        torch.from_numpy(val_targets).float(),
        error_threshold=accuracy_threshold,
        joint_names=_HCORE_SPEC_NAMES,
    )
    calibrator_path = output_dir / f"{kind}_{architecture}_calibration.json"
    calibrator.save_json(calibrator_path)

    # Evaluate on held-out test split
    test_pred_h, test_pred_t, test_conf_logits, latency_ms = _predict_batch(
        model, test_samples, device
    )
    test_gt_h = np.stack([s.gt_heads_world for s in test_samples], axis=0)
    test_gt_t = np.stack([s.gt_tails_world for s in test_samples], axis=0)
    test_diags = np.asarray([s.bbox_diag_world for s in test_samples], dtype=np.float64)

    test_metrics = evaluate_joint_predictions(
        test_pred_h,
        test_pred_t,
        test_gt_h,
        test_gt_t,
        test_diags,
        accuracy_threshold=accuracy_threshold,
    )

    test_err = (
        np.linalg.norm(test_pred_h - test_gt_h, axis=2) / np.maximum(test_diags, 1e-6)[:, None]
    )
    test_targets = (test_err <= accuracy_threshold).astype(np.float64)
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(test_conf_logits, -40.0, 40.0)))
    cal_probs = calibrator.calibrate_numpy(test_conf_logits)

    uncal_rep = compute_binary_calibration(raw_probs, test_targets, joint_names=_HCORE_SPEC_NAMES)
    cal_rep = compute_binary_calibration(cal_probs, test_targets, joint_names=_HCORE_SPEC_NAMES)

    return {
        **test_metrics,
        "best_val_cd_j2j": best_val_j2j,
        "param_count": sum(int(p.numel()) for p in model.parameters()),
        "train_seconds": float(train_seconds),
        "latency_ms_per_mesh": float(latency_ms),
        "peak_vram_mb": float(peak_vram_mb),
        "checkpoint_path": str(ckpt_path),
        "sha256": sha256,
        "calibrator_path": str(calibrator_path),
        "calibration": {
            "ece_uncalibrated": uncal_rep.ece,
            "mce_uncalibrated": uncal_rep.mce,
            "brier_uncalibrated": uncal_rep.brier,
            "nll_uncalibrated": uncal_rep.nll,
            "ece_calibrated": cal_rep.ece,
            "mce_calibrated": cal_rep.mce,
            "brier_calibrated": cal_rep.brier,
            "nll_calibrated": cal_rep.nll,
            "accuracy": cal_rep.accuracy,
            "avg_confidence_calibrated": cal_rep.avg_confidence,
        },
    }


def run_joint_prediction_benchmark(
    *,
    output_dir: Path,
    num_samples: int = 120,
    model_points: int = 512,
    epochs: int = 60,
    batch_size: int = 8,
    seed: int = 42,
    backbone: ArchitectureName = "pointnet2",
    device: str | None = None,
    accuracy_threshold: float = 0.03,
) -> dict[str, Any]:
    """Train both P3-07 predictors, calibrate per-joint confidence, and compare to baselines."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )

    splits = generate_synthetic_humanoid_rig_dataset(
        num_samples=num_samples,
        seed=seed,
        model_points=model_points,
    )
    train_samples = splits["train"]
    val_samples = splits["val"]
    test_samples = splits["test"]

    noisy_baseline = _eval_landmark_baseline(test_samples, noisy=True)
    oracle_baseline = _eval_landmark_baseline(test_samples, noisy=False)

    offset_res = _train_and_evaluate_model(
        "offset_voting",
        architecture=backbone,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        device=resolved_device,
        output_dir=output_dir,
        accuracy_threshold=accuracy_threshold,
    )
    offset_res["comparison_vs_noisy_baseline"] = compare_against_baseline(
        offset_res, noisy_baseline
    )
    offset_res["comparison_vs_oracle_baseline"] = compare_against_baseline(
        offset_res, oracle_baseline
    )

    xfm_res = _train_and_evaluate_model(
        "transformer_decoder",
        architecture=backbone,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        device=resolved_device,
        output_dir=output_dir,
        accuracy_threshold=accuracy_threshold,
    )
    xfm_res["comparison_vs_noisy_baseline"] = compare_against_baseline(xfm_res, noisy_baseline)
    xfm_res["comparison_vs_oracle_baseline"] = compare_against_baseline(xfm_res, oracle_baseline)

    report = {
        "device": str(resolved_device),
        "backbone": backbone,
        "seed": seed,
        "epochs": epochs,
        "model_points": model_points,
        "accuracy_threshold": accuracy_threshold,
        "split_counts": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "methods": {
            "landmark_baseline_noisy": noisy_baseline,
            "landmark_baseline_oracle": oracle_baseline,
            "offset_voting": offset_res,
            "transformer_decoder": xfm_res,
        },
    }
    report_path = output_dir / "joint_prediction_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark P3-07..P3-09 joint predictors.")
    parser.add_argument("--output-dir", type=Path, default=Path("ml/runs/p3_m3_joint_benchmark"))
    parser.add_argument("--num-samples", type=int, default=120)
    parser.add_argument("--model-points", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default="pointnet2")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--accuracy-threshold", type=float, default=0.03)
    args = parser.parse_args()

    report = run_joint_prediction_benchmark(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        model_points=args.model_points,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        backbone=cast(ArchitectureName, args.backbone),
        device=args.device,
        accuracy_threshold=args.accuracy_threshold,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

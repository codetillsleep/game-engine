"""Training & GPU benchmark CLI for P3-10 RollResidualNet vs rule-based roll."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import trimesh
from numpy.typing import NDArray

from gpu_worker.models import (
    RollResidualNet,
    extract_bone_roll_features,
    save_verified_safetensors,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.features import apply_affine_points, build_point_cloud
from meshcore.parsers import SupportedFormat
from ml.eval.roll_metrics import (
    compare_roll_against_rule_baseline,
    evaluate_roll_predictions,
)
from rigcore.hierarchy import bone_world_rotation, compute_rule_based_roll_deg, wrap_angle_deg
from rigcore.templates.humanoid import H_CORE_TEMPLATE

_HCORE_NAMES: tuple[str, ...] = H_CORE_TEMPLATE.bone_names


@dataclass(frozen=True)
class SyntheticRollSample:
    """Articulated humanoid sample with ground-truth physical limb twist/roll angles."""

    item_id: str
    artist_id: str
    split: str
    heads_world: NDArray[np.float64]  # [24, 3]
    tails_world: NDArray[np.float64]  # [24, 3]
    rule_roll_deg: NDArray[np.float32]  # [24]
    gt_roll_deg: NDArray[np.float32]  # [24]
    bone_features: NDArray[np.float32]  # [24, 18]
    geo_features: NDArray[np.float32]  # [24, 6]


def _concat_parts(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return cast(trimesh.Trimesh, trimesh.util.concatenate(parts))


def _oriented_limb_box(
    head: NDArray[np.float64],
    tail: NDArray[np.float64],
    width: float,
    depth: float,
    roll_deg: float,
) -> trimesh.Trimesh:
    vec = tail - head
    length = max(float(np.linalg.norm(vec)), 0.02)
    rot3 = bone_world_rotation(head, tail, roll_deg)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot3
    mat[:3, 3] = 0.5 * (head + tail)

    box = trimesh.creation.box(extents=[width, length, depth])
    box.apply_transform(mat)
    return cast(trimesh.Trimesh, box)


def _rodrigues(axis: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    u = axis / max(float(np.linalg.norm(axis)), 1e-8)
    k = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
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


def _build_twisted_humanoid(
    rng: np.random.Generator,
    *,
    pose: str,
) -> tuple[
    trimesh.Trimesh,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Generate articulated humanoid with non-trivial physical cross-section roll twists."""
    scale = float(rng.uniform(0.88, 1.14))
    torso_w = float(rng.uniform(0.28, 0.36)) * scale
    shoulder_half = 0.56 * torso_w
    hip_x = 0.30 * torso_w
    leg_h = float(rng.uniform(0.76, 0.86)) * scale
    ua_len = float(rng.uniform(0.23, 0.27)) * scale
    la_len = float(rng.uniform(0.22, 0.26)) * scale
    hand_len = float(rng.uniform(0.09, 0.11)) * scale
    head_r = float(rng.uniform(0.11, 0.14)) * scale

    pelvis_y = leg_h + 0.06 * scale
    hips_tail_y = pelvis_y + 0.10 * scale
    mid_spine_y = hips_tail_y + 0.12 * scale
    chest_y = mid_spine_y + 0.14 * scale
    neck_base_y = chest_y + 0.12 * scale
    head_base_y = neck_base_y + 0.09 * scale
    head_top_y = head_base_y + 1.95 * head_r
    shoulder_y = chest_y + 0.05 * scale

    # Correlated anatomical roll residuals observed from surface geometry orientation
    spine_yaw = float(rng.uniform(-14.0, 14.0))
    head_yaw = spine_yaw + float(rng.uniform(-12.0, 12.0))
    arm_drop = -0.55 if pose == "A_pose" else (0.0 if pose == "T_pose" else -0.88)
    elbow_bend = float(rng.uniform(0.05, 0.30))

    hips_h = np.array([0.0, pelvis_y, 0.0], dtype=np.float64)
    hips_t = np.array([0.0, hips_tail_y, 0.0], dtype=np.float64)
    spine_t = np.array([0.0, mid_spine_y, 0.0], dtype=np.float64)
    chest_t = np.array([0.0, chest_y, 0.0], dtype=np.float64)
    uchest_t = np.array([0.0, neck_base_y, 0.0], dtype=np.float64)
    neck_t = np.array([0.0, head_base_y, 0.0], dtype=np.float64)
    head_t = np.array([0.0, head_top_y, 0.0], dtype=np.float64)

    segments: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
        "hips": (hips_h, hips_t),
        "spine": (hips_t, spine_t),
        "chest": (spine_t, chest_t),
        "upper_chest": (chest_t, uchest_t),
        "neck": (uchest_t, neck_t),
        "head": (neck_t, head_t),
    }
    residuals: dict[str, float] = {
        "hips": 0.3 * spine_yaw,
        "spine": 0.6 * spine_yaw,
        "chest": spine_yaw,
        "upper_chest": spine_yaw,
        "neck": 0.5 * (spine_yaw + head_yaw),
        "head": head_yaw,
    }

    torso_roll = compute_rule_based_roll_deg("chest", hips_h, uchest_t) + spine_yaw
    parts: list[trimesh.Trimesh] = [
        _oriented_limb_box(hips_h, uchest_t, torso_w, 0.17 * scale, torso_roll),
        _oriented_limb_box(
            neck_t,
            head_t,
            head_r * 1.45,
            head_r * 1.85,
            compute_rule_based_roll_deg("head", neck_t, head_t) + head_yaw,
        ),
    ]

    for side_sign, suffix in ((1.0, "L"), (-1.0, "R")):
        eye_h = np.array(
            [side_sign * 0.30 * head_r, head_base_y + 1.05 * head_r, 0.52 * head_r],
            dtype=np.float64,
        )
        eye_t = eye_h + np.array([0.0, 0.0, 0.35 * head_r], dtype=np.float64)
        segments[f"eye_{suffix}"] = (eye_h, eye_t)
        residuals[f"eye_{suffix}"] = head_yaw * 0.5

        sh_head = chest_t + np.array([side_sign * 0.03 * scale, 0.03 * scale, 0.0])
        sh_tail = np.array([side_sign * shoulder_half, shoulder_y, 0.0], dtype=np.float64)
        arm_rot = _rodrigues(np.array([0.0, 0.0, 1.0]), side_sign * arm_drop)
        ua_dir = arm_rot @ np.array([side_sign, 0.0, 0.0], dtype=np.float64)
        elbow = sh_tail + ua_dir * ua_len
        fore_rot = _rodrigues(np.array([0.0, 1.0, 0.0]), -side_sign * elbow_bend)
        la_dir = fore_rot @ ua_dir
        wrist = elbow + la_dir * la_len
        hand_tip = wrist + la_dir * hand_len

        hand_twist = side_sign * float(rng.uniform(-38.0, 38.0))
        forearm_twist = 0.65 * hand_twist
        upperarm_twist = 0.35 * hand_twist

        segments[f"shoulder_{suffix}"] = (sh_head, sh_tail)
        segments[f"upper_arm_{suffix}"] = (sh_tail, elbow)
        segments[f"lower_arm_{suffix}"] = (elbow, wrist)
        segments[f"hand_{suffix}"] = (wrist, hand_tip)
        residuals[f"shoulder_{suffix}"] = spine_yaw * 0.4
        residuals[f"upper_arm_{suffix}"] = upperarm_twist
        residuals[f"lower_arm_{suffix}"] = forearm_twist
        residuals[f"hand_{suffix}"] = hand_twist

        # Asymmetric cross-sections so point cloud & normals encode exact twist!
        ua_roll = (
            compute_rule_based_roll_deg(f"upper_arm_{suffix}", sh_tail, elbow) + upperarm_twist
        )
        la_roll = compute_rule_based_roll_deg(f"lower_arm_{suffix}", elbow, wrist) + forearm_twist
        ha_roll = compute_rule_based_roll_deg(f"hand_{suffix}", wrist, hand_tip) + hand_twist
        parts.append(_oriented_limb_box(sh_tail, elbow, 0.095 * scale, 0.060 * scale, ua_roll))
        parts.append(_oriented_limb_box(elbow, wrist, 0.085 * scale, 0.050 * scale, la_roll))
        parts.append(_oriented_limb_box(wrist, hand_tip, 0.095 * scale, 0.028 * scale, ha_roll))

        hip_pos = np.array([side_sign * hip_x, leg_h * 0.96, 0.0], dtype=np.float64)
        knee_pos = np.array([side_sign * hip_x, leg_h * 0.50, 0.02 * scale], dtype=np.float64)
        ankle_pos = np.array([side_sign * hip_x, 0.07 * scale, 0.0], dtype=np.float64)
        foot_ball = ankle_pos + np.array([0.0, -0.04 * scale, 0.11 * scale], dtype=np.float64)
        toe_tip = ankle_pos + np.array([0.0, -0.045 * scale, 0.19 * scale], dtype=np.float64)

        foot_turnout = side_sign * float(rng.uniform(-26.0, 26.0))
        shin_twist = 0.55 * foot_turnout
        thigh_twist = 0.30 * foot_turnout

        segments[f"upper_leg_{suffix}"] = (hip_pos, knee_pos)
        segments[f"lower_leg_{suffix}"] = (knee_pos, ankle_pos)
        segments[f"foot_{suffix}"] = (ankle_pos, foot_ball)
        segments[f"toe_{suffix}"] = (foot_ball, toe_tip)
        residuals[f"upper_leg_{suffix}"] = thigh_twist
        residuals[f"lower_leg_{suffix}"] = shin_twist
        residuals[f"foot_{suffix}"] = foot_turnout
        residuals[f"toe_{suffix}"] = foot_turnout

        ul_roll = (
            compute_rule_based_roll_deg(f"upper_leg_{suffix}", hip_pos, knee_pos) + thigh_twist
        )
        ll_roll = (
            compute_rule_based_roll_deg(f"lower_leg_{suffix}", knee_pos, ankle_pos) + shin_twist
        )
        ft_roll = compute_rule_based_roll_deg(f"foot_{suffix}", ankle_pos, toe_tip) + foot_turnout
        parts.append(_oriented_limb_box(hip_pos, knee_pos, 0.135 * scale, 0.095 * scale, ul_roll))
        parts.append(_oriented_limb_box(knee_pos, ankle_pos, 0.105 * scale, 0.070 * scale, ll_roll))
        parts.append(_oriented_limb_box(ankle_pos, toe_tip, 0.115 * scale, 0.055 * scale, ft_roll))

    heads = np.stack([segments[name][0] for name in _HCORE_NAMES], axis=0)
    tails = np.stack([segments[name][1] for name in _HCORE_NAMES], axis=0)
    rule_rolls = np.asarray(
        [
            compute_rule_based_roll_deg(name, heads[i], tails[i])
            for i, name in enumerate(_HCORE_NAMES)
        ],
        dtype=np.float64,
    )
    gt_rolls = np.asarray(
        [wrap_angle_deg(rule_rolls[i] + residuals[name]) for i, name in enumerate(_HCORE_NAMES)],
        dtype=np.float64,
    )
    return _concat_parts(parts), heads, tails, rule_rolls, gt_rolls


def _assign_artist_splits(num_artists: int, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    artists = [f"roll-artist-{i:03d}" for i in range(num_artists)]
    perm = rng.permutation(num_artists)
    ordered = [artists[int(i)] for i in perm]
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


def generate_synthetic_roll_dataset(
    *,
    num_samples: int = 160,
    seed: int = 42,
) -> dict[str, list[SyntheticRollSample]]:
    """Generate leakage-free synthetic articulated humanoids with physical roll twists."""
    rng = np.random.default_rng(seed)
    num_artists = max(6, num_samples // 3)
    artist_splits = _assign_artist_splits(num_artists, seed + 55)
    poses = ("T_pose", "A_pose", "relaxed")

    splits: dict[str, list[SyntheticRollSample]] = {"train": [], "val": [], "test": []}
    for idx in range(num_samples):
        artist_id = f"roll-artist-{idx % num_artists:03d}"
        split = artist_splits[artist_id]
        pose = poses[idx % len(poses)]

        tm, heads_w, tails_w, rule_deg, gt_deg = _build_twisted_humanoid(rng, pose=pose)
        canon = _trimesh_to_canonical(tm)
        pc = build_point_cloud(canon, num_points=2048, seed=seed + idx * 19)

        heads_n = apply_affine_points(heads_w, pc.forward_transform).astype(np.float32)
        tails_n = apply_affine_points(tails_w, pc.forward_transform).astype(np.float32)
        b_feat, g_feat = extract_bone_roll_features(
            heads_n,
            tails_n,
            rule_deg.astype(np.float32),
            points_xyz=pc.xyz,
            points_normals=pc.normals,
        )
        splits[split].append(
            SyntheticRollSample(
                item_id=f"synth-roll-{idx:04d}",
                artist_id=artist_id,
                split=split,
                heads_world=heads_w,
                tails_world=tails_w,
                rule_roll_deg=rule_deg.astype(np.float32),
                gt_roll_deg=gt_deg.astype(np.float32),
                bone_features=b_feat,
                geo_features=g_feat,
            )
        )
    return splits


def _collate(
    samples: list[SyntheticRollSample],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bf = torch.from_numpy(np.stack([s.bone_features for s in samples], axis=0)).float()
    gf = torch.from_numpy(np.stack([s.geo_features for s in samples], axis=0)).float()
    rr = torch.from_numpy(np.stack([s.rule_roll_deg for s in samples], axis=0)).float()
    gt = torch.from_numpy(np.stack([s.gt_roll_deg for s in samples], axis=0)).float()
    return bf, gf, rr, gt


def _predict_roll(
    model: RollResidualNet,
    samples: list[SyntheticRollSample],
    device: torch.device,
) -> tuple[NDArray[np.float64], float]:
    bf, gf, rr, _ = _collate(samples)
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        pred_deg, _, _ = model(bf.to(device), gf.to(device), rr.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return pred_deg.cpu().numpy().astype(np.float64), elapsed_ms / max(len(samples), 1)


def run_roll_residual_benchmark(
    *,
    output_dir: Path,
    num_samples: int = 160,
    epochs: int = 80,
    batch_size: int = 16,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    """Train RollResidualNet and compare angular error against rule-only roll baseline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    np.random.seed(seed)
    torch.manual_seed(seed)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(resolved_device)

    splits = generate_synthetic_roll_dataset(num_samples=num_samples, seed=seed)
    train_s, val_s, test_s = splits["train"], splits["val"], splits["test"]

    test_heads = np.stack([s.heads_world for s in test_s], axis=0)
    test_tails = np.stack([s.tails_world for s in test_s], axis=0)
    test_rule = np.stack([s.rule_roll_deg for s in test_s], axis=0)
    test_gt = np.stack([s.gt_roll_deg for s in test_s], axis=0)
    rule_metrics = evaluate_roll_predictions(test_rule, test_gt, test_heads, test_tails)

    model = RollResidualNet(num_bones=24, d_model=96, nhead=4, num_layers=2).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = resolved_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr_bf, tr_gf, tr_rr, tr_gt = _collate(train_s)
    val_heads = np.stack([s.heads_world for s in val_s], axis=0)
    val_tails = np.stack([s.tails_world for s in val_s], axis=0)
    val_gt = np.stack([s.gt_roll_deg for s in val_s], axis=0)

    best_val_err = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    n_train = int(tr_bf.shape[0])
    start_t = time.perf_counter()

    for _epoch in range(max(epochs, 1)):
        model.train()
        perm = rng.permutation(n_train)
        for s_idx in range(0, n_train, batch_size):
            idx_t = torch.from_numpy(perm[s_idx : s_idx + batch_size]).long()
            bx = tr_bf[idx_t].to(resolved_device)
            bg = tr_gf[idx_t].to(resolved_device)
            br = tr_rr[idx_t].to(resolved_device)
            bgt = tr_gt[idx_t].to(resolved_device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_deg, _, _ = model(bx, bg, br)
                diff_rad = torch.deg2rad(pred_deg - bgt)
                # Smooth circular cosine loss in [0, 2]
                loss = torch.mean(1.0 - torch.cos(diff_rad))
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_pred, _ = _predict_roll(model, val_s, resolved_device)
        val_rep = evaluate_roll_predictions(val_pred, val_gt, val_heads, val_tails)
        if float(val_rep["mean_abs_roll_err_deg"]) <= best_val_err:
            best_val_err = float(val_rep["mean_abs_roll_err_deg"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - start_t
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(resolved_device)) / (1024.0 * 1024.0)
        if resolved_device.type == "cuda"
        else 0.0
    )

    model.load_state_dict({k: v.to(resolved_device) for k, v in best_state.items()})
    ckpt_path = output_dir / "roll_residual_net.safetensors"
    sha256 = save_verified_safetensors(
        best_state,
        ckpt_path,
        metadata={"task": "P3-10", "seed": str(seed)},
    )

    test_pred, latency_ms = _predict_roll(model, test_s, resolved_device)
    learned_metrics = evaluate_roll_predictions(test_pred, test_gt, test_heads, test_tails)
    learned_metrics["best_val_roll_err_deg"] = best_val_err
    learned_metrics["param_count"] = sum(int(p.numel()) for p in model.parameters())
    learned_metrics["train_seconds"] = float(train_seconds)
    learned_metrics["latency_ms_per_mesh"] = float(latency_ms)
    learned_metrics["peak_vram_mb"] = float(peak_vram_mb)
    learned_metrics["checkpoint_path"] = str(ckpt_path)
    learned_metrics["sha256"] = sha256
    learned_metrics["comparison_vs_rule_baseline"] = compare_roll_against_rule_baseline(
        learned_metrics, rule_metrics
    )

    report = {
        "device": str(resolved_device),
        "seed": seed,
        "epochs": epochs,
        "split_counts": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "methods": {
            "rule_baseline": rule_metrics,
            "learned_residual": learned_metrics,
        },
    }
    (output_dir / "roll_benchmark_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate P3-10 RollResidualNet.")
    parser.add_argument("--output-dir", type=Path, default=Path("ml/runs/p3_m4_roll_benchmark"))
    parser.add_argument("--num-samples", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    report = run_roll_residual_benchmark(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

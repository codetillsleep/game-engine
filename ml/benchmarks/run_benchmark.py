"""4-architecture x >=3-seed benchmark harness with identical splits and slice analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from gpu_worker.models import (
    ALL_ARCHITECTURES,
    ArchitectureName,
    LandmarkDetectorV0,
    MeshClassifierModel,
    OODDetector,
    PoseOrientationModel,
    compute_ece,
    fit_temperature,
)
from meshcore.features import apply_affine_points, build_point_cloud
from meshcore.intelligence import ASSET_CLASSES, AXIS_DIRECTIONS, POSE_CLASSES
from ml.eval.baselines_eval import (
    compute_classification_metrics,
    compute_landmark_metrics,
    compute_ood_metrics,
    compute_pose_metrics,
)
from ml.training.synthetic_benchmark_data import (
    build_ood_unseen_samples,
    generate_synthetic_benchmark_dataset,
)
from ml.training.train_baselines import (
    PreparedItem,
    _prepare_dataset,
    _select_torch_device,
    _set_seed,
    _train_epoch,
)

LANDMARK_REGIONS: dict[str, tuple[str, ...]] = {
    "core_torso": ("head_top", "chin", "neck_base", "chest", "mid_spine", "pelvis"),
    "upper_limbs": (
        "shoulder_L",
        "shoulder_R",
        "elbow_L",
        "elbow_R",
        "wrist_L",
        "wrist_R",
        "hand_tip_L",
        "hand_tip_R",
    ),
    "lower_limbs": (
        "hip_L",
        "hip_R",
        "knee_L",
        "knee_R",
        "ankle_L",
        "ankle_R",
        "toe_L",
        "toe_R",
    ),
}

# Two-sided 95% Student-t critical values by degrees of freedom (df = n - 1).
_T_95_BY_DF: dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
}


def _t_critical_95(n: int) -> float:
    df = max(n - 1, 1)
    if df in _T_95_BY_DF:
        return _T_95_BY_DF[df]
    return 1.96 if df >= 30 else 2.093


def _aggregate_metric(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    mean = float(np.mean(arr)) if n > 0 else 0.0
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(float(n)) if n > 0 else 0.0
    ci95 = _t_critical_95(n) * se if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci95_half_width": ci95,
        "values": [float(v) for v in arr],
    }


def _count_params(*models: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for model in models:
        for param in model.parameters():
            pid = id(param)
            if pid not in seen:
                seen.add(pid)
                total += int(param.numel())
    return total


def _compute_slices(
    *,
    test_items: list[PreparedItem],
    cls_preds: NDArray[np.int64],
    cls_gt: NDArray[np.int64],
    hum_items: list[PreparedItem],
    pose_preds: NDArray[np.int64],
    pose_gt: NDArray[np.int64],
    up_preds: NDArray[np.int64],
    up_gt: NDArray[np.int64],
    facing_preds: NDArray[np.int64],
    facing_gt: NDArray[np.int64],
    pred_world: NDArray[np.float64],
    gt_world: NDArray[np.float64],
    bbox_diags: NDArray[np.float64],
    per_landmark_err: dict[str, float],
) -> dict[str, Any]:
    # 1. Classification accuracy per asset class
    by_class: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(ASSET_CLASSES):
        mask = cls_gt == idx
        count = int(np.sum(mask))
        if count > 0:
            by_class[cls_name] = {
                "count": count,
                "accuracy": float(np.mean(cls_preds[mask] == cls_gt[mask])),
            }

    # 2. Humanoid pose/landmark performance sliced by pose label
    lm_errs = np.linalg.norm(pred_world - gt_world, axis=2) / np.maximum(bbox_diags, 1e-6)[:, None]
    per_sample_lm_mean = np.mean(lm_errs, axis=1)
    by_pose: dict[str, dict[str, Any]] = {}
    for p_idx, pose_name in enumerate(POSE_CLASSES):
        mask = pose_gt == p_idx
        count = int(np.sum(mask))
        if count > 0:
            by_pose[pose_name] = {
                "count": count,
                "pose_accuracy": float(np.mean(pose_preds[mask] == pose_gt[mask])),
                "landmark_mean_norm_error": float(np.mean(per_sample_lm_mean[mask])),
            }

    # 3. Orientation slice: canonical +Y up vs rotated non-canonical axes
    canon_idx = AXIS_DIRECTIONS.index("+Y")
    is_canon = np.array([item.up_idx == canon_idx for item in hum_items], dtype=bool)
    by_orientation: dict[str, dict[str, Any]] = {}
    for label, mask in (
        ("canonical_plus_y", is_canon),
        ("non_canonical_up", ~is_canon),
    ):
        count = int(np.sum(mask))
        if count > 0:
            by_orientation[label] = {
                "count": count,
                "up_axis_accuracy": float(np.mean(up_preds[mask] == up_gt[mask])),
                "facing_accuracy": float(np.mean(facing_preds[mask] == facing_gt[mask])),
                "landmark_mean_norm_error": float(np.mean(per_sample_lm_mean[mask])),
            }

    # 4. Anatomical landmark region slice
    by_landmark_region: dict[str, float] = {}
    for region, lm_ids in LANDMARK_REGIONS.items():
        vals = [per_landmark_err[lm_id] for lm_id in lm_ids if lm_id in per_landmark_err]
        by_landmark_region[region] = float(np.mean(vals)) if vals else 0.0

    _ = test_items
    return {
        "by_class": by_class,
        "by_pose": by_pose,
        "by_orientation": by_orientation,
        "by_landmark_region": by_landmark_region,
    }


def _run_single_arch_seed(
    *,
    architecture: ArchitectureName,
    seed: int,
    train_items: list[PreparedItem],
    val_items: list[PreparedItem],
    test_items: list[PreparedItem],
    ood_tensor: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    torch_device: torch.device,
) -> dict[str, Any]:
    _set_seed(seed)
    t_start = time.perf_counter()
    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)

    classifier = MeshClassifierModel(architecture=architecture).to(torch_device)
    pose_model = PoseOrientationModel(architecture=architecture).to(torch_device)
    lm_model = LandmarkDetectorV0(architecture=architecture).to(torch_device)
    param_count = _count_params(classifier, pose_model, lm_model)

    # 1. Classifier
    cls_opt = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        classifier.train()
        for batch in _train_epoch(train_items, batch_size=batch_size, seed=seed, epoch=epoch):
            x = torch.from_numpy(np.stack([b.points_feat for b in batch])).to(torch_device)
            y = torch.tensor([b.class_idx for b in batch], dtype=torch.long, device=torch_device)
            cls_opt.zero_grad()
            logits, _ = classifier(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()  # type: ignore[no-untyped-call]
            cls_opt.step()

    def _eval_cls(subset: list[PreparedItem]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        classifier.eval()
        with torch.inference_mode():
            x = torch.from_numpy(np.stack([b.points_feat for b in subset])).to(torch_device)
            logits, emb = classifier(x)
            labels = torch.tensor([b.class_idx for b in subset], dtype=torch.long)
            return logits.cpu(), emb.cpu(), labels

    val_logits, _val_emb, val_labels = _eval_cls(val_items)
    val_ece_before = compute_ece(F.softmax(val_logits, dim=-1), val_labels).ece
    temperature = fit_temperature(val_logits, val_labels)
    classifier.set_temperature(temperature)
    val_ece_after = compute_ece(F.softmax(val_logits / temperature, dim=-1), val_labels).ece

    t_inf0 = time.perf_counter()
    test_logits, test_emb, test_labels = _eval_cls(test_items)
    test_probs_np = F.softmax(test_logits / temperature, dim=-1).numpy().astype(np.float64)
    test_labels_np = test_labels.numpy().astype(np.int64)
    cls_metrics = compute_classification_metrics(test_probs_np, test_labels_np)
    cls_metrics["temperature"] = temperature
    cls_metrics["val_ece_before_calibration"] = val_ece_before
    cls_metrics["val_ece_after_calibration"] = val_ece_after

    train_logits, train_emb, train_labels = _eval_cls(train_items)
    ood_detector = OODDetector.fit(
        train_emb.numpy(),
        train_logits.numpy(),
        train_labels.numpy(),
        num_classes=len(ASSET_CLASSES),
        temperature=temperature,
    )
    classifier.eval()
    with torch.inference_mode():
        ood_logits, ood_emb = classifier(ood_tensor)
    ood_metrics = compute_ood_metrics(
        ood_detector,
        test_emb.numpy().astype(np.float64),
        test_logits.numpy().astype(np.float64),
        ood_emb.cpu().numpy().astype(np.float64),
        ood_logits.cpu().numpy().astype(np.float64),
    )

    # 2. Pose & Orientation
    hum_train = [p for p in train_items if p.sample.is_humanoid] or train_items
    hum_test = [p for p in test_items if p.sample.is_humanoid] or test_items

    pose_opt = torch.optim.AdamW(pose_model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        pose_model.train()
        for batch in _train_epoch(hum_train, batch_size=batch_size, seed=seed + 100, epoch=epoch):
            x = torch.from_numpy(np.stack([b.points_feat for b in batch])).to(torch_device)
            y_pose = torch.tensor(
                [b.pose_idx for b in batch], dtype=torch.long, device=torch_device
            )
            y_up = torch.tensor([b.up_idx for b in batch], dtype=torch.long, device=torch_device)
            y_face = torch.tensor(
                [b.facing_idx for b in batch], dtype=torch.long, device=torch_device
            )
            pose_opt.zero_grad()
            p_log, u_log, f_log = pose_model(x)
            loss = (
                F.cross_entropy(p_log, y_pose)
                + F.cross_entropy(u_log, y_up)
                + F.cross_entropy(f_log, y_face)
            )
            loss.backward()  # type: ignore[no-untyped-call]
            pose_opt.step()

    pose_model.eval()
    with torch.inference_mode():
        x_pt = torch.from_numpy(np.stack([b.points_feat for b in hum_test])).to(torch_device)
        p_log, u_log, f_log = pose_model(x_pt)

    pose_preds = p_log.argmax(dim=-1).cpu().numpy().astype(np.int64)
    pose_gt = np.array([b.pose_idx for b in hum_test], dtype=np.int64)
    up_preds = u_log.argmax(dim=-1).cpu().numpy().astype(np.int64)
    up_gt = np.array([b.up_idx for b in hum_test], dtype=np.int64)
    facing_preds = f_log.argmax(dim=-1).cpu().numpy().astype(np.int64)
    facing_gt = np.array([b.facing_idx for b in hum_test], dtype=np.int64)
    pose_metrics = compute_pose_metrics(
        pose_preds,
        pose_gt,
        up_preds,
        up_gt,
        facing_preds,
        facing_gt,
    )

    # 3. Landmarks v0
    lm_opt = torch.optim.AdamW(lm_model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        lm_model.train()
        for batch in _train_epoch(hum_train, batch_size=batch_size, seed=seed + 200, epoch=epoch):
            x = torch.from_numpy(np.stack([b.points_feat for b in batch])).to(torch_device)
            y_lm = torch.from_numpy(np.stack([b.gt_landmarks_norm for b in batch])).to(torch_device)
            lm_opt.zero_grad()
            pred_norm, pred_conf = lm_model(x)
            loss = F.smooth_l1_loss(pred_norm, y_lm) + 0.05 * F.binary_cross_entropy(
                pred_conf, torch.ones_like(pred_conf)
            )
            loss.backward()  # type: ignore[no-untyped-call]
            lm_opt.step()

    lm_model.eval()
    with torch.inference_mode():
        x_lt = torch.from_numpy(np.stack([b.points_feat for b in hum_test])).to(torch_device)
        pred_norm_t, _ = lm_model(x_lt)
    t_inf_total_ms = (time.perf_counter() - t_inf0) * 1000.0
    _ = t_inf_total_ms  # Measure pure forward pass across all 3 models on test_items cleanly below.

    t_fwd0 = time.perf_counter()
    classifier.eval()
    pose_model.eval()
    lm_model.eval()
    with torch.inference_mode():
        x_all = torch.from_numpy(np.stack([b.points_feat for b in test_items])).to(torch_device)
        classifier(x_all)
        pose_model(x_all)
        lm_model(x_all)
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
    inf_ms_per_mesh = ((time.perf_counter() - t_fwd0) * 1000.0) / max(len(test_items), 1)

    pred_norm_np = pred_norm_t.cpu().numpy().astype(np.float64)
    pred_world_np = np.stack(
        [
            apply_affine_points(pred_norm_np[i], item.inverse_transform)
            for i, item in enumerate(hum_test)
        ]
    )
    gt_world_np = np.stack([item.gt_landmarks_world for item in hum_test])
    bbox_diags = np.array([item.bbox_diag for item in hum_test], dtype=np.float64)
    landmark_metrics = compute_landmark_metrics(pred_world_np, gt_world_np, bbox_diags)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(torch_device)) / (1024.0 * 1024.0)
        if torch_device.type == "cuda"
        else 0.0
    )

    slices = _compute_slices(
        test_items=test_items,
        cls_preds=np.argmax(test_probs_np, axis=1),
        cls_gt=test_labels_np,
        hum_items=hum_test,
        pose_preds=pose_preds,
        pose_gt=pose_gt,
        up_preds=up_preds,
        up_gt=up_gt,
        facing_preds=facing_preds,
        facing_gt=facing_gt,
        pred_world=pred_world_np,
        gt_world=gt_world_np,
        bbox_diags=bbox_diags,
        per_landmark_err=landmark_metrics["per_landmark_normalized_error"],
    )

    return {
        "seed": seed,
        "param_count": param_count,
        "train_time_s": time.perf_counter() - t_start,
        "inference_ms_per_mesh": inf_ms_per_mesh,
        "peak_vram_mb": peak_vram_mb,
        "classification": cls_metrics,
        "ood": ood_metrics,
        "pose": pose_metrics,
        "landmarks": landmark_metrics,
        "slices": slices,
    }


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 M6 Architecture Benchmark Summary",
        "",
        f"- Device: `{report['device']}`",
        f"- Dataset: `{report['dataset']['total_items']}` items "
        f"({report['dataset']['splits']['train']} train / "
        f"{report['dataset']['splits']['val']} val / "
        f"{report['dataset']['splits']['test']} test, "
        f"`humanoid_test={report['dataset']['splits']['humanoid_test']}`)",
        f"- Split manifest SHA-256: `{report['dataset']['split_manifest_sha256']}`",
        f"- Seeds (`n={len(report['seeds'])}`): `{report['seeds']}`",
        "",
        "| Architecture | Params | Cls Acc (mean+-std) | ECE (mean+-std) | OOD AUROC | "
        "Landmark Mean Err | Peak VRAM (MB) | Inf ms/mesh |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arch in report["architectures_order"]:
        agg = report["architectures"][arch]["aggregate"]
        params = report["architectures"][arch]["param_count"]
        cls_acc = agg["classification_accuracy"]
        cls_ece = agg["classification_ece"]
        ood_auc = agg["ood_auroc"]
        lm_err = agg["landmark_mean_norm_error"]
        lines.append(
            f"| `{arch}` | {params:,} | "
            f"{cls_acc['mean']:.3f} +- {cls_acc['std']:.3f} | "
            f"{cls_ece['mean']:.4f} +- {cls_ece['std']:.4f} | "
            f"{ood_auc['mean']:.3f} +- {ood_auc['std']:.3f} | "
            f"{lm_err['mean']:.4f} +- {lm_err['std']:.4f} | "
            f"{agg['peak_vram_mb']['mean']:.1f} | "
            f"{agg['inference_ms_per_mesh']['mean']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    output_dir: Path,
    architectures: Sequence[ArchitectureName] = ALL_ARCHITECTURES,
    seeds: Sequence[int] = (42, 137, 2026),
    dataset_seed: int = 42,
    samples_per_class: int = 14,
    epochs: int = 25,
    batch_size: int = 8,
    num_points: int = 2048,
    model_points: int = 512,
    lr: float = 2e-3,
    device: str = "auto",
) -> dict[str, Any]:
    """Run all 4 architecture families across >=3 seeds on identical leakage-free splits."""
    if len(seeds) < 3:
        raise ValueError(f"PRD P2-20 requires >= 3 seeds per architecture, got {list(seeds)}.")

    torch_device = _select_torch_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate & split dataset ONCE so every architecture and seed sees identical splits.
    samples = generate_synthetic_benchmark_dataset(
        samples_per_class=samples_per_class,
        seed=dataset_seed,
    )
    prepared, leakage = _prepare_dataset(
        samples,
        num_points=num_points,
        model_points=model_points,
        seed=dataset_seed,
    )
    split_sig_str = json.dumps(
        sorted((p.sample.item_id, p.split) for p in prepared),
        separators=(",", ":"),
    ).encode("utf-8")
    split_manifest_sha256 = hashlib.sha256(split_sig_str).hexdigest()

    train_items = [p for p in prepared if p.split == "train"]
    val_items = [p for p in prepared if p.split == "val"] or train_items
    test_items = [p for p in prepared if p.split == "test"] or val_items
    hum_test = [p for p in test_items if p.sample.is_humanoid] or test_items

    ood_meshes = build_ood_unseen_samples(
        count=max(8, samples_per_class),
        seed=dataset_seed + 500,
    )
    ood_arr = np.stack(
        [
            np.concatenate([pc.xyz, pc.normals, pc.curvature], axis=1)[
                :: max(1, num_points // model_points)
            ][:model_points]
            for m in ood_meshes
            for pc in [build_point_cloud(m, num_points=num_points, seed=dataset_seed)]
        ]
    ).astype(np.float32)
    ood_tensor = torch.from_numpy(ood_arr).to(torch_device)

    arch_results: dict[str, Any] = {}
    for arch in architectures:
        per_seed_runs: list[dict[str, Any]] = []
        for s in seeds:
            run_out = _run_single_arch_seed(
                architecture=arch,
                seed=int(s),
                train_items=train_items,
                val_items=val_items,
                test_items=test_items,
                ood_tensor=ood_tensor,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                torch_device=torch_device,
            )
            per_seed_runs.append(run_out)

        aggregate = {
            "classification_accuracy": _aggregate_metric(
                [r["classification"]["accuracy"] for r in per_seed_runs]
            ),
            "classification_macro_f1": _aggregate_metric(
                [r["classification"]["macro_f1"] for r in per_seed_runs]
            ),
            "classification_ece": _aggregate_metric(
                [r["classification"]["ece"] for r in per_seed_runs]
            ),
            "ood_auroc": _aggregate_metric([r["ood"]["auroc"] for r in per_seed_runs]),
            "ood_fpr_at_95_tpr": _aggregate_metric(
                [r["ood"]["fpr_at_95_tpr"] for r in per_seed_runs]
            ),
            "pose_accuracy": _aggregate_metric([r["pose"]["pose_accuracy"] for r in per_seed_runs]),
            "up_axis_accuracy": _aggregate_metric(
                [r["pose"]["up_axis_accuracy"] for r in per_seed_runs]
            ),
            "facing_accuracy": _aggregate_metric(
                [r["pose"]["facing_accuracy"] for r in per_seed_runs]
            ),
            "landmark_mean_norm_error": _aggregate_metric(
                [r["landmarks"]["mean_normalized_error"] for r in per_seed_runs]
            ),
            "landmark_median_norm_error": _aggregate_metric(
                [r["landmarks"]["median_normalized_error"] for r in per_seed_runs]
            ),
            "landmark_p95_norm_error": _aggregate_metric(
                [r["landmarks"]["p95_normalized_error"] for r in per_seed_runs]
            ),
            "train_time_s": _aggregate_metric([r["train_time_s"] for r in per_seed_runs]),
            "inference_ms_per_mesh": _aggregate_metric(
                [r["inference_ms_per_mesh"] for r in per_seed_runs]
            ),
            "peak_vram_mb": _aggregate_metric([r["peak_vram_mb"] for r in per_seed_runs]),
        }

        # Aggregate key slice metrics across seeds for diagnostics.
        first_slices = per_seed_runs[0]["slices"]
        region_agg = {
            region: _aggregate_metric(
                [r["slices"]["by_landmark_region"][region] for r in per_seed_runs]
            )
            for region in LANDMARK_REGIONS
        }
        orient_agg = {
            label: {
                "count": first_slices["by_orientation"][label]["count"],
                "up_axis_accuracy": _aggregate_metric(
                    [
                        r["slices"]["by_orientation"][label]["up_axis_accuracy"]
                        for r in per_seed_runs
                    ]
                ),
                "landmark_mean_norm_error": _aggregate_metric(
                    [
                        r["slices"]["by_orientation"][label]["landmark_mean_norm_error"]
                        for r in per_seed_runs
                    ]
                ),
            }
            for label in first_slices["by_orientation"]
        }
        pose_agg = {
            p_name: {
                "count": first_slices["by_pose"][p_name]["count"],
                "pose_accuracy": _aggregate_metric(
                    [r["slices"]["by_pose"][p_name]["pose_accuracy"] for r in per_seed_runs]
                ),
                "landmark_mean_norm_error": _aggregate_metric(
                    [
                        r["slices"]["by_pose"][p_name]["landmark_mean_norm_error"]
                        for r in per_seed_runs
                    ]
                ),
            }
            for p_name in first_slices["by_pose"]
        }
        class_agg = {
            cls_name: {
                "count": first_slices["by_class"][cls_name]["count"],
                "accuracy": _aggregate_metric(
                    [r["slices"]["by_class"][cls_name]["accuracy"] for r in per_seed_runs]
                ),
            }
            for cls_name in first_slices["by_class"]
        }

        arch_results[arch] = {
            "param_count": per_seed_runs[0]["param_count"],
            "aggregate": aggregate,
            "slices_aggregate": {
                "by_class": class_agg,
                "by_pose": pose_agg,
                "by_orientation": orient_agg,
                "by_landmark_region": region_agg,
            },
            "runs": per_seed_runs,
        }

    report: dict[str, Any] = {
        "schema_version": "0.1.0",
        "device": str(torch_device),
        "device_name": (
            torch.cuda.get_device_name(torch_device) if torch_device.type == "cuda" else "CPU"
        ),
        "architectures_order": [str(a) for a in architectures],
        "seeds": [int(s) for s in seeds],
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "num_points": num_points,
            "model_points": model_points,
            "lr": lr,
            "samples_per_class": samples_per_class,
        },
        "dataset": {
            "dataset_version": "synth-cc0-v0.1.0",
            "total_items": len(prepared),
            "split_manifest_sha256": split_manifest_sha256,
            "leakage": leakage,
            "splits": {
                "train": len(train_items),
                "val": len(val_items),
                "test": len(test_items),
                "humanoid_test": len(hum_test),
            },
        },
        "architectures": arch_results,
    }

    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "benchmark_summary.md").write_text(
        _format_markdown_report(report),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P2-20 4-architecture >=3-seed benchmark.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--samples-per-class", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-points", type=int, choices=[2048, 4096, 8192, 16384], default=2048)
    parser.add_argument("--model-points", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    report = run_benchmark(
        output_dir=Path(args.output_dir),
        seeds=args.seeds,
        samples_per_class=args.samples_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_points=args.num_points,
        model_points=args.model_points,
        lr=args.lr,
        device=args.device,
    )
    print(_format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

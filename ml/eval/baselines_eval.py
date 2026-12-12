"""Evaluation metrics for classification (ECE), pose/axes, 22 landmarks, and OOD (P2-16..P2-19)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from gpu_worker.models import (
    OODDetector,
    compute_auroc,
    compute_ece,
    compute_fpr_at_95_tpr,
)
from meshcore.intelligence import ASSET_CLASSES, HUMANOID_LANDMARK_IDS


def compute_classification_metrics(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    *,
    num_bins: int = 15,
) -> dict[str, Any]:
    """Compute top-1 accuracy, macro-F1, ECE, and MCE."""
    ece_report = compute_ece(probs, labels, num_bins=num_bins)
    preds = np.argmax(probs, axis=1)

    f1_scores: list[float] = []
    for cls_idx in range(len(ASSET_CLASSES)):
        tp = float(np.sum((preds == cls_idx) & (labels == cls_idx)))
        fp = float(np.sum((preds == cls_idx) & (labels != cls_idx)))
        fn = float(np.sum((preds != cls_idx) & (labels == cls_idx)))
        denom = (2.0 * tp) + fp + fn
        if denom > 0.0:
            f1_scores.append((2.0 * tp) / denom)

    return {
        "accuracy": ece_report.accuracy,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "ece": ece_report.ece,
        "mce": ece_report.mce,
        "avg_confidence": ece_report.avg_confidence,
        "num_samples": int(labels.shape[0]),
    }


def compute_pose_metrics(
    pose_preds: NDArray[np.int64],
    pose_gt: NDArray[np.int64],
    up_preds: NDArray[np.int64],
    up_gt: NDArray[np.int64],
    facing_preds: NDArray[np.int64],
    facing_gt: NDArray[np.int64],
) -> dict[str, float]:
    """Compute accuracies for pose, up-axis, and facing orientation."""
    return {
        "pose_accuracy": float(np.mean(pose_preds == pose_gt)) if pose_gt.size else 0.0,
        "up_axis_accuracy": float(np.mean(up_preds == up_gt)) if up_gt.size else 0.0,
        "facing_accuracy": float(np.mean(facing_preds == facing_gt)) if facing_gt.size else 0.0,
    }


def compute_landmark_metrics(
    pred_xyz_world: NDArray[np.float64],
    gt_xyz_world: NDArray[np.float64],
    bbox_diags: NDArray[np.float64],
) -> dict[str, Any]:
    """Compute bbox-normalized L2 error globally and per canonical landmark (P2-18)."""
    if pred_xyz_world.shape[0] == 0:
        return {
            "mean_normalized_error": 0.0,
            "median_normalized_error": 0.0,
            "p95_normalized_error": 0.0,
            "per_landmark_normalized_error": {lm_id: 0.0 for lm_id in HUMANOID_LANDMARK_IDS},
        }

    dists = np.linalg.norm(pred_xyz_world - gt_xyz_world, axis=2)  # [N, 22]
    safe_diags = np.maximum(bbox_diags, 1e-6)[:, None]
    norm_err = dists / safe_diags  # [N, 22]

    per_landmark = {
        lm_id: float(np.mean(norm_err[:, idx])) for idx, lm_id in enumerate(HUMANOID_LANDMARK_IDS)
    }
    flat = norm_err.reshape(-1)
    return {
        "mean_normalized_error": float(np.mean(flat)),
        "median_normalized_error": float(np.median(flat)),
        "p95_normalized_error": float(np.percentile(flat, 95.0)),
        "per_landmark_normalized_error": per_landmark,
    }


def compute_ood_metrics(
    detector: OODDetector,
    id_embeddings: NDArray[np.float64],
    id_logits: NDArray[np.float64],
    ood_embeddings: NDArray[np.float64],
    ood_logits: NDArray[np.float64],
) -> dict[str, float]:
    """Compute AUROC, FPR@95TPR, and threshold flag rates on ID vs OOD features."""
    id_scores, _, _, _ = detector.raw_scores(id_embeddings, id_logits)
    ood_scores, _, _, _ = detector.raw_scores(ood_embeddings, ood_logits)
    return {
        "auroc": compute_auroc(id_scores, ood_scores),
        "fpr_at_95_tpr": compute_fpr_at_95_tpr(id_scores, ood_scores),
        "id_flagged_rate": float(np.mean(id_scores > detector.threshold)),
        "ood_flagged_rate": float(np.mean(ood_scores > detector.threshold)),
    }

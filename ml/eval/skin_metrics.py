"""Evaluation metrics for skin weights: weight L1, precision/recall@0.05, LBS deform (P3-15)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rigcore.schema import Rig, SparseSkinWeights
from rigcore.validators.deformation import DEFORMATION_POSES_12, PoseRotations, evaluate_lbs_pose


def dense_from_sparse_weights(
    sparse: SparseSkinWeights,
    num_bones: int,
) -> NDArray[np.float64]:
    """Expand sparse [V, K] indices + weights into dense [V, J] float64 matrix."""
    n_verts = int(sparse.weights.shape[0])
    dense = np.zeros((n_verts, num_bones), dtype=np.float64)
    row_idx = np.arange(n_verts, dtype=np.int64)[:, None]
    np.add.at(dense, (row_idx, sparse.indices.astype(np.int64)), sparse.weights.astype(np.float64))
    return dense


def _sparse_from_dense_exact(dense: NDArray[np.float64]) -> SparseSkinWeights:
    """Lossless up-to-8 conversion for ground-truth LBS deformation evaluation."""
    n_verts, n_bones = int(dense.shape[0]), int(dense.shape[1])
    k_keep = min(8, n_bones)
    top_cols = np.argpartition(-dense, kth=k_keep - 1, axis=1)[:, :k_keep]
    row_idx = np.arange(n_verts)[:, None]
    top_w = dense[row_idx, top_cols]
    sums = np.maximum(np.sum(top_w, axis=1, keepdims=True), 1e-12)
    return SparseSkinWeights(
        indices=np.ascontiguousarray(top_cols, dtype=np.int32),
        weights=np.ascontiguousarray(top_w / sums, dtype=np.float32),
    )


def compute_single_skin_metrics(
    pred_sparse: SparseSkinWeights,
    gt_dense: NDArray[np.float64] | NDArray[np.float32],
    vertices: NDArray[np.float32] | NDArray[np.float64],
    rig: Rig,
    bbox_diag: float,
    *,
    support_threshold: float = 0.05,
    poses: Mapping[str, PoseRotations] = DEFORMATION_POSES_12,
) -> dict[str, float]:
    """Compute weight L1, influence precision/recall/F1 @0.05, and 12-pose LBS displacement."""
    n_bones = len(rig.bones)
    pred_dense = dense_from_sparse_weights(pred_sparse, n_bones)
    gt64 = np.asarray(gt_dense, dtype=np.float64)

    weight_l1 = float(np.mean(np.sum(np.abs(pred_dense - gt64), axis=1)))
    pred_support = pred_dense >= support_threshold
    gt_support = gt64 >= support_threshold

    tp = int(np.sum(pred_support & gt_support))
    fp = int(np.sum(pred_support & ~gt_support))
    fn = int(np.sum(~pred_support & gt_support))
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 1.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0.0 else 0.0

    gt_sparse = _sparse_from_dense_exact(gt64)
    scale = max(float(bbox_diag), 1e-6)
    displacements: list[NDArray[np.float64]] = []
    for pose_rots in poses.values():
        posed_pred = evaluate_lbs_pose(vertices, rig, pred_sparse, pose_rots).astype(np.float64)
        posed_gt = evaluate_lbs_pose(vertices, rig, gt_sparse, pose_rots).astype(np.float64)
        disp = np.linalg.norm(posed_pred - posed_gt, axis=1) / scale
        displacements.append(disp)

    all_disp = np.concatenate(displacements, axis=0) if displacements else np.zeros((1,))
    return {
        "weight_l1": weight_l1,
        "influence_precision_at_005": precision,
        "influence_recall_at_005": recall,
        "influence_f1_at_005": f1,
        "deformation_error_mean": float(np.mean(all_disp)),
        "deformation_error_p95": float(np.percentile(all_disp, 95.0)),
    }


def _aggregate_records(records: Sequence[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {
            "num_samples": 0,
            "weight_l1_mean": 0.0,
            "influence_precision_at_005": 0.0,
            "influence_recall_at_005": 0.0,
            "influence_f1_at_005": 0.0,
            "deformation_error_mean": 0.0,
            "deformation_error_p95": 0.0,
        }
    return {
        "num_samples": len(records),
        "weight_l1_mean": float(np.mean([r["weight_l1"] for r in records])),
        "influence_precision_at_005": float(
            np.mean([r["influence_precision_at_005"] for r in records])
        ),
        "influence_recall_at_005": float(
            np.mean([r["influence_recall_at_005"] for r in records])
        ),
        "influence_f1_at_005": float(np.mean([r["influence_f1_at_005"] for r in records])),
        "deformation_error_mean": float(np.mean([r["deformation_error_mean"] for r in records])),
        "deformation_error_p95": float(np.mean([r["deformation_error_p95"] for r in records])),
    }


def evaluate_skin_predictions(
    preds_sparse: Sequence[SparseSkinWeights],
    gts_dense: Sequence[NDArray[np.float64] | NDArray[np.float32]],
    vertices_list: Sequence[NDArray[np.float32] | NDArray[np.float64]],
    rigs: Sequence[Rig],
    bbox_diags: Sequence[float],
    *,
    slice_tags: Sequence[str] | None = None,
    support_threshold: float = 0.05,
) -> dict[str, Any]:
    """Evaluate predicted skin weights across all samples and break down per slice."""
    records: list[dict[str, float]] = []
    by_slice_rows: dict[str, list[dict[str, float]]] = {}

    for idx, pred_sp in enumerate(preds_sparse):
        rec = compute_single_skin_metrics(
            pred_sp,
            gts_dense[idx],
            vertices_list[idx],
            rigs[idx],
            bbox_diags[idx],
            support_threshold=support_threshold,
        )
        records.append(rec)
        if slice_tags is not None:
            tag = str(slice_tags[idx])
            by_slice_rows.setdefault(tag, []).append(rec)

    out = _aggregate_records(records)
    out["by_slice"] = {
        tag: _aggregate_records(rows) for tag, rows in sorted(by_slice_rows.items())
    }
    return out


def compare_skin_against_baselines(
    method_metrics: dict[str, Any],
    baselines: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare learned skin weight metrics against classical & point-MLP baselines."""
    comparisons: dict[str, Any] = {}
    m_def = float(method_metrics["deformation_error_mean"])
    m_l1 = float(method_metrics["weight_l1_mean"])
    all_beaten = True
    for b_name, b_rep in baselines.items():
        b_def = float(b_rep["deformation_error_mean"])
        b_l1 = float(b_rep["weight_l1_mean"])
        def_imp = ((b_def - m_def) / b_def * 100.0) if b_def > 1e-12 else 0.0
        l1_imp = ((b_l1 - m_l1) / b_l1 * 100.0) if b_l1 > 1e-12 else 0.0
        beats_def = m_def < b_def
        beats_l1 = m_l1 < b_l1
        all_beaten = all_beaten and beats_def and beats_l1
        comparisons[b_name] = {
            "delta_deformation_error": m_def - b_def,
            "improvement_pct_deformation_error": def_imp,
            "beats_deformation_error": beats_def,
            "delta_weight_l1": m_l1 - b_l1,
            "improvement_pct_weight_l1": l1_imp,
            "beats_weight_l1": beats_l1,
        }
    comparisons["beats_all_baselines"] = all_beaten
    return comparisons

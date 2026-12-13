"""Skeleton accuracy metrics: CD-J2J, CD-J2B, CD-B2B normalized by bbox diagonal (P3-08)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rigcore.templates.humanoid import H_CORE_TEMPLATE


@dataclass(frozen=True)
class SkeletonMetrics:
    """Normalized skeleton Chamfer distances and per-joint L2 errors for one sample."""

    cd_j2j: float
    cd_j2b: float
    cd_b2b: float
    mean_joint_l2: float
    per_joint_l2: NDArray[np.float64]


def _symmetric_chamfer(
    pts_a: NDArray[np.float64],
    pts_b: NDArray[np.float64],
) -> float:
    """Symmetric mean L2 nearest-neighbor distance between two 3D point sets [M, 3], [K, 3]."""
    if pts_a.shape[0] == 0 or pts_b.shape[0] == 0:
        return 0.0
    diff = pts_a[:, None, :] - pts_b[None, :, :]  # [M, K, 3]
    dists = np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))  # [M, K]
    a_to_b = float(np.mean(np.min(dists, axis=1)))
    b_to_a = float(np.mean(np.min(dists, axis=0)))
    return 0.5 * (a_to_b + b_to_a)


def point_to_segment_distances(
    points: NDArray[np.float64],
    seg_starts: NDArray[np.float64],
    seg_ends: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute exact Euclidean distances from [P, 3] points to [S, 3] line segments -> [P, S]."""
    if points.shape[0] == 0 or seg_starts.shape[0] == 0:
        return np.zeros((points.shape[0], seg_starts.shape[0]), dtype=np.float64)

    seg_vec = seg_ends - seg_starts  # [S, 3]
    seg_len_sq = np.sum(seg_vec * seg_vec, axis=1)  # [S]
    safe_len_sq = np.where(seg_len_sq > 1e-12, seg_len_sq, 1.0)

    rel = points[:, None, :] - seg_starts[None, :, :]  # [P, S, 3]
    proj = np.sum(rel * seg_vec[None, :, :], axis=2) / safe_len_sq[None, :]  # [P, S]
    t = np.where(seg_len_sq[None, :] > 1e-12, np.clip(proj, 0.0, 1.0), 0.0)
    closest = seg_starts[None, :, :] + t[:, :, None] * seg_vec[None, :, :]  # [P, S, 3]
    diff = points[:, None, :] - closest
    return np.asarray(np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0)), dtype=np.float64)


def sample_bone_segments(
    starts: NDArray[np.float64],
    ends: NDArray[np.float64],
    *,
    samples_per_bone: int = 16,
) -> NDArray[np.float64]:
    """Deterministically sample points along every [B, 3] bone segment -> [B * K, 3]."""
    if starts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    ts = np.linspace(0.0, 1.0, max(samples_per_bone, 2), dtype=np.float64)  # [K]
    pts = starts[:, None, :] + ts[None, :, None] * (ends - starts)[:, None, :]  # [B, K, 3]
    return np.asarray(pts.reshape(-1, 3), dtype=np.float64)


def compute_skeleton_chamfer_metrics(
    pred_heads: NDArray[np.float64] | NDArray[np.float32],
    pred_tails: NDArray[np.float64] | NDArray[np.float32],
    gt_heads: NDArray[np.float64] | NDArray[np.float32],
    gt_tails: NDArray[np.float64] | NDArray[np.float32],
    bbox_diag: float,
    *,
    samples_per_bone: int = 16,
) -> SkeletonMetrics:
    """Compute bbox-diag-normalized CD-J2J, CD-J2B, CD-B2B, and matched per-joint L2."""
    ph = np.asarray(pred_heads, dtype=np.float64)
    pt = np.asarray(pred_tails, dtype=np.float64)
    gh = np.asarray(gt_heads, dtype=np.float64)
    gt = np.asarray(gt_tails, dtype=np.float64)
    if ph.shape != gh.shape or pt.shape != gt.shape:
        raise ValueError("Predicted and GT joint arrays must share identical shapes.")

    scale = max(float(bbox_diag), 1e-6)

    # CD-J2J: symmetric Chamfer distance between predicted and GT joint positions (bone heads)
    cd_j2j = _symmetric_chamfer(ph, gh) / scale

    # CD-J2B: symmetric Joint-to-Bone distance (pred joints->GT bones & GT joints->pred bones)
    p2gt_b = np.min(point_to_segment_distances(ph, gh, gt), axis=1)
    g2p_b = np.min(point_to_segment_distances(gh, ph, pt), axis=1)
    cd_j2b = (0.5 * (float(np.mean(p2gt_b)) + float(np.mean(g2p_b)))) / scale

    # CD-B2B: symmetric Bone-to-Bone Chamfer distance on uniformly sampled bone segments
    pred_bone_pts = sample_bone_segments(ph, pt, samples_per_bone=samples_per_bone)
    gt_bone_pts = sample_bone_segments(gh, gt, samples_per_bone=samples_per_bone)
    cd_b2b = _symmetric_chamfer(pred_bone_pts, gt_bone_pts) / scale

    per_joint_l2 = np.linalg.norm(ph - gh, axis=1) / scale
    mean_joint_l2 = float(np.mean(per_joint_l2)) if per_joint_l2.size else 0.0

    return SkeletonMetrics(
        cd_j2j=float(cd_j2j),
        cd_j2b=float(cd_j2b),
        cd_b2b=float(cd_b2b),
        mean_joint_l2=mean_joint_l2,
        per_joint_l2=per_joint_l2,
    )


def evaluate_joint_predictions(
    pred_heads_batch: NDArray[np.float64] | NDArray[np.float32],
    pred_tails_batch: NDArray[np.float64] | NDArray[np.float32],
    gt_heads_batch: NDArray[np.float64] | NDArray[np.float32],
    gt_tails_batch: NDArray[np.float64] | NDArray[np.float32],
    bbox_diags: NDArray[np.float64] | NDArray[np.float32],
    *,
    bone_names: Sequence[str] = H_CORE_TEMPLATE.bone_names,
    accuracy_threshold: float = 0.03,
    samples_per_bone: int = 16,
) -> dict[str, Any]:
    """Aggregate normalized CD-J2J, CD-J2B, CD-B2B, and per-joint error across a dataset."""
    ph_b = np.asarray(pred_heads_batch, dtype=np.float64)
    pt_b = np.asarray(pred_tails_batch, dtype=np.float64)
    gh_b = np.asarray(gt_heads_batch, dtype=np.float64)
    gt_b = np.asarray(gt_tails_batch, dtype=np.float64)
    diags = np.asarray(bbox_diags, dtype=np.float64)

    n = int(ph_b.shape[0])
    if n == 0:
        return {
            "num_samples": 0,
            "cd_j2j_mean": 0.0,
            "cd_j2b_mean": 0.0,
            "cd_b2b_mean": 0.0,
            "mean_joint_l2": 0.0,
            "accuracy_at_threshold": 0.0,
            "per_joint_mean_l2": {},
        }

    j2j_vals: list[float] = []
    j2b_vals: list[float] = []
    b2b_vals: list[float] = []
    per_joint_rows: list[NDArray[np.float64]] = []
    for idx in range(n):
        m = compute_skeleton_chamfer_metrics(
            ph_b[idx],
            pt_b[idx],
            gh_b[idx],
            gt_b[idx],
            float(diags[idx]),
            samples_per_bone=samples_per_bone,
        )
        j2j_vals.append(m.cd_j2j)
        j2b_vals.append(m.cd_j2b)
        b2b_vals.append(m.cd_b2b)
        per_joint_rows.append(m.per_joint_l2)

    per_joint_mat = np.stack(per_joint_rows, axis=0)  # [N, J]
    names = (
        list(bone_names)
        if len(bone_names) == int(per_joint_mat.shape[1])
        else [f"joint_{idx}" for idx in range(int(per_joint_mat.shape[1]))]
    )
    per_joint_mean = {
        name: float(np.mean(per_joint_mat[:, j_idx])) for j_idx, name in enumerate(names)
    }

    return {
        "num_samples": n,
        "cd_j2j_mean": float(np.mean(j2j_vals)),
        "cd_j2j_median": float(np.median(j2j_vals)),
        "cd_j2j_p95": float(np.percentile(j2j_vals, 95.0)),
        "cd_j2b_mean": float(np.mean(j2b_vals)),
        "cd_j2b_median": float(np.median(j2b_vals)),
        "cd_j2b_p95": float(np.percentile(j2b_vals, 95.0)),
        "cd_b2b_mean": float(np.mean(b2b_vals)),
        "cd_b2b_median": float(np.median(b2b_vals)),
        "cd_b2b_p95": float(np.percentile(b2b_vals, 95.0)),
        "mean_joint_l2": float(np.mean(per_joint_mat)),
        "median_joint_l2": float(np.median(per_joint_mat)),
        "p95_joint_l2": float(np.percentile(per_joint_mat, 95.0)),
        "accuracy_threshold": float(accuracy_threshold),
        "accuracy_at_threshold": float(np.mean(per_joint_mat <= accuracy_threshold)),
        "per_joint_mean_l2": per_joint_mean,
    }


def compare_against_baseline(
    method_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compare one joint predictor against the landmark-template baseline."""
    keys = ("cd_j2j_mean", "cd_j2b_mean", "cd_b2b_mean", "mean_joint_l2")
    comparison: dict[str, Any] = {}
    for key in keys:
        m_val = float(method_metrics[key])
        b_val = float(baseline_metrics[key])
        delta = m_val - b_val
        rel_pct = ((b_val - m_val) / b_val * 100.0) if b_val > 1e-12 else 0.0
        short = key.replace("_mean", "")
        comparison[f"delta_{short}"] = delta
        comparison[f"improvement_pct_{short}"] = rel_pct
        comparison[f"beats_{short}"] = m_val < b_val

    comparison["beats_all_chamfer"] = bool(
        comparison["beats_cd_j2j"] and comparison["beats_cd_j2b"] and comparison["beats_cd_b2b"]
    )
    return comparison

"""Angular error metrics for bone roll and SO(3) orientation frames (P3-10)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rigcore.hierarchy import bone_world_rotation
from rigcore.templates.humanoid import H_CORE_TEMPLATE


def circular_angular_error_deg(
    pred_deg: NDArray[np.float64] | NDArray[np.float32] | float,
    gt_deg: NDArray[np.float64] | NDArray[np.float32] | float,
) -> NDArray[np.float64]:
    """Absolute minimal circular difference in [0, 180] degrees."""
    p = np.asarray(pred_deg, dtype=np.float64)
    g = np.asarray(gt_deg, dtype=np.float64)
    diff = ((p - g + 180.0) % 360.0) - 180.0
    return np.asarray(np.abs(diff), dtype=np.float64)


def frame_geodesic_error_deg(
    pred_mats: NDArray[np.float64] | NDArray[np.float32],
    gt_mats: NDArray[np.float64] | NDArray[np.float32],
) -> NDArray[np.float64]:
    """Compute geodesic SO(3) angular error in degrees for [..., 3, 3] rotation matrices."""
    p = np.asarray(pred_mats, dtype=np.float64)
    g = np.asarray(gt_mats, dtype=np.float64)
    rel = np.matmul(np.swapaxes(p, -1, -2), g)
    trace = np.trace(rel, axis1=-2, axis2=-1)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.asarray(np.degrees(np.arccos(cos_theta)), dtype=np.float64)


def evaluate_roll_predictions(
    pred_roll_deg: NDArray[np.float64] | NDArray[np.float32],
    gt_roll_deg: NDArray[np.float64] | NDArray[np.float32],
    heads: NDArray[np.float64] | NDArray[np.float32],
    tails: NDArray[np.float64] | NDArray[np.float32],
    *,
    bone_names: Sequence[str] = H_CORE_TEMPLATE.bone_names,
) -> dict[str, Any]:
    """Compute circular roll angular error & SO(3) geodesic error across [N, J] predictions."""
    pred_arr = np.asarray(pred_roll_deg, dtype=np.float64)
    gt_arr = np.asarray(gt_roll_deg, dtype=np.float64)
    h_arr = np.asarray(heads, dtype=np.float64)
    t_arr = np.asarray(tails, dtype=np.float64)

    n_samples, n_bones = pred_arr.shape
    if n_samples == 0:
        return {
            "num_samples": 0,
            "mean_abs_roll_err_deg": 0.0,
            "median_roll_err_deg": 0.0,
            "p95_roll_err_deg": 0.0,
            "within_5deg_rate": 0.0,
            "within_10deg_rate": 0.0,
            "mean_frame_geodesic_deg": 0.0,
            "per_bone_roll_err_deg": {},
        }

    abs_err = circular_angular_error_deg(pred_arr, gt_arr)  # [N, J]
    pred_mats = np.zeros((n_samples, n_bones, 3, 3), dtype=np.float64)
    gt_mats = np.zeros((n_samples, n_bones, 3, 3), dtype=np.float64)
    for i in range(n_samples):
        for j in range(n_bones):
            pred_mats[i, j] = bone_world_rotation(h_arr[i, j], t_arr[i, j], float(pred_arr[i, j]))
            gt_mats[i, j] = bone_world_rotation(h_arr[i, j], t_arr[i, j], float(gt_arr[i, j]))
    geo_err = frame_geodesic_error_deg(pred_mats, gt_mats)

    names = (
        list(bone_names)
        if len(bone_names) == n_bones
        else [f"bone_{j}" for j in range(n_bones)]
    )
    per_bone = {name: float(np.mean(abs_err[:, j])) for j, name in enumerate(names)}
    flat = abs_err.reshape(-1)
    return {
        "num_samples": n_samples,
        "mean_abs_roll_err_deg": float(np.mean(flat)),
        "median_roll_err_deg": float(np.median(flat)),
        "p95_roll_err_deg": float(np.percentile(flat, 95.0)),
        "rmse_roll_err_deg": float(math.sqrt(float(np.mean(flat * flat)))),
        "within_5deg_rate": float(np.mean(flat <= 5.0)),
        "within_10deg_rate": float(np.mean(flat <= 10.0)),
        "mean_frame_geodesic_deg": float(np.mean(geo_err)),
        "per_bone_roll_err_deg": per_bone,
    }


def compare_roll_against_rule_baseline(
    learned_metrics: dict[str, Any],
    rule_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compare learned roll residual predictions against rule-only baseline."""
    l_mean = float(learned_metrics["mean_abs_roll_err_deg"])
    r_mean = float(rule_metrics["mean_abs_roll_err_deg"])
    l_geo = float(learned_metrics["mean_frame_geodesic_deg"])
    r_geo = float(rule_metrics["mean_frame_geodesic_deg"])
    rel_pct = ((r_mean - l_mean) / r_mean * 100.0) if r_mean > 1e-12 else 0.0
    return {
        "delta_mean_abs_roll_err_deg": l_mean - r_mean,
        "improvement_pct_roll_err": rel_pct,
        "delta_frame_geodesic_deg": l_geo - r_geo,
        "beats_mean_abs_roll_err": l_mean < r_mean,
        "beats_frame_geodesic": l_geo < r_geo,
    }

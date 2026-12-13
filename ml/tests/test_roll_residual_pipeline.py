"""Tests for P3-10 angular error metrics and roll residual training pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ml.eval.roll_metrics import (
    circular_angular_error_deg,
    compare_roll_against_rule_baseline,
    evaluate_roll_predictions,
    frame_geodesic_error_deg,
)
from ml.training.train_roll_residual import run_roll_residual_benchmark

from rigcore.hierarchy import bone_world_rotation
from rigcore.templates.humanoid import H_CORE_TEMPLATE


def test_angular_error_metrics_exactness() -> None:
    errs = circular_angular_error_deg(
        np.array([-179.0, 0.0, 45.0, 10.0]),
        np.array([179.0, 180.0, 45.0, -5.0]),
    )
    assert np.allclose(errs, np.array([2.0, 180.0, 0.0, 15.0]), atol=1e-6)

    head = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    tail = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r_0 = bone_world_rotation(head, tail, roll_deg=0.0)
    r_25 = bone_world_rotation(head, tail, roll_deg=25.0)
    geo = frame_geodesic_error_deg(r_0[None, ...], r_25[None, ...])
    assert float(geo[0]) == pytest.approx(25.0, abs=1e-4)

    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    gt_roll = np.zeros((2, 24), dtype=np.float64)
    pred_roll = np.full((2, 24), 4.0, dtype=np.float64)
    rep = evaluate_roll_predictions(
        pred_roll,
        gt_roll,
        np.stack([heads, heads], axis=0),
        np.stack([tails, tails], axis=0),
    )
    assert rep["mean_abs_roll_err_deg"] == pytest.approx(4.0, abs=1e-4)
    assert rep["mean_frame_geodesic_deg"] == pytest.approx(4.0, abs=1e-4)
    assert rep["within_5deg_rate"] == 1.0

    baseline_rep = {
        "mean_abs_roll_err_deg": 12.0,
        "median_roll_err_deg": 10.0,
        "p95_roll_err_deg": 30.0,
        "mean_frame_geodesic_deg": 12.0,
    }
    cmp = compare_roll_against_rule_baseline(rep, baseline_rep)
    assert cmp["beats_mean_abs_roll_err"] is True
    assert cmp["beats_frame_geodesic"] is True


def test_mini_roll_residual_training_end_to_end(tmp_path: Path) -> None:
    report = run_roll_residual_benchmark(
        output_dir=tmp_path,
        num_samples=18,
        epochs=3,
        batch_size=4,
        seed=42,
        device="cpu",
    )
    assert "methods" in report
    assert "rule_baseline" in report["methods"]
    assert "learned_residual" in report["methods"]

    learned = report["methods"]["learned_residual"]
    assert learned["mean_abs_roll_err_deg"] >= 0.0
    assert learned["mean_frame_geodesic_deg"] >= 0.0
    assert "comparison_vs_rule_baseline" in learned
    ckpt = Path(learned["checkpoint_path"])
    assert ckpt.exists()
    assert ckpt.with_suffix(".safetensors.sha256").exists()

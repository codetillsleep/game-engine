"""Tests for P3-07..P3-09 skeleton Chamfer metrics and joint prediction training pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ml.eval.joint_metrics import (
    compare_against_baseline,
    compute_skeleton_chamfer_metrics,
    evaluate_joint_predictions,
)
from ml.training.train_joint_predictors import (
    generate_synthetic_humanoid_rig_dataset,
    run_joint_prediction_benchmark,
)


def test_chamfer_skeleton_metrics_exactness() -> None:
    gt_heads = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    gt_tails = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)

    identical = compute_skeleton_chamfer_metrics(
        gt_heads, gt_tails, gt_heads, gt_tails, bbox_diag=2.0
    )
    assert identical.cd_j2j == 0.0
    assert identical.cd_j2b == 0.0
    assert identical.cd_b2b == 0.0
    assert identical.mean_joint_l2 == 0.0

    shifted_heads = gt_heads + np.array([[0.1, 0.0, 0.0]], dtype=np.float64)
    shifted_tails = gt_tails + np.array([[0.1, 0.0, 0.0]], dtype=np.float64)
    shifted = compute_skeleton_chamfer_metrics(
        shifted_heads, shifted_tails, gt_heads, gt_tails, bbox_diag=2.0
    )
    assert shifted.cd_j2j == pytest.approx(0.05, abs=1e-5)
    assert shifted.cd_j2b == pytest.approx(0.05, abs=1e-5)
    assert shifted.cd_b2b == pytest.approx(0.05, abs=1e-5)
    assert shifted.mean_joint_l2 == pytest.approx(0.05, abs=1e-5)

    # Analytical joint-to-bone distance: joint at (0.2, 0.5, 0.0) to segment (0,0,0)->(0,1,0)
    one_gt_h = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    one_gt_t = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    one_pred_h = np.array([[0.2, 0.5, 0.0]], dtype=np.float64)
    one_pred_t = np.array([[0.2, 1.5, 0.0]], dtype=np.float64)
    seg_case = compute_skeleton_chamfer_metrics(
        one_pred_h, one_pred_t, one_gt_h, one_gt_t, bbox_diag=1.0
    )
    # Closest point from (0.2, 0.5, 0) to GT seg [0..1] is 0.2.
    # Closest point from (0, 0, 0) to pred seg [(0.2,0.5,0)->(0.2,1.5,0)] is hypot(0.2, 0.5).
    expected_cd_j2b = 0.5 * (0.2 + float(np.hypot(0.2, 0.5)))
    assert seg_case.cd_j2b == pytest.approx(expected_cd_j2b, abs=1e-6)

    batch_eval = evaluate_joint_predictions(
        np.stack([shifted_heads, gt_heads], axis=0),
        np.stack([shifted_tails, gt_tails], axis=0),
        np.stack([gt_heads, gt_heads], axis=0),
        np.stack([gt_tails, gt_tails], axis=0),
        np.array([2.0, 2.0], dtype=np.float64),
        bone_names=("b0", "b1"),
        accuracy_threshold=0.03,
    )
    assert batch_eval["cd_j2j_mean"] == pytest.approx(0.025, abs=1e-5)
    assert batch_eval["accuracy_at_threshold"] == pytest.approx(0.5, abs=1e-5)

    baseline_eval = {
        "cd_j2j_mean": 0.05,
        "cd_j2b_mean": 0.04,
        "cd_b2b_mean": 0.04,
        "mean_joint_l2": 0.05,
    }
    cmp = compare_against_baseline(batch_eval, baseline_eval)
    assert cmp["beats_cd_j2j"] is True
    assert cmp["beats_all_chamfer"] is True


def test_synthetic_humanoid_rig_dataset_splits_and_leakage_free() -> None:
    dataset = generate_synthetic_humanoid_rig_dataset(
        num_samples=18,
        seed=42,
        model_points=128,
    )
    assert set(dataset.keys()) == {"train", "val", "test"}
    assert len(dataset["train"]) > 0
    assert len(dataset["val"]) > 0
    assert len(dataset["test"]) > 0
    assert len(dataset["train"]) + len(dataset["val"]) + len(dataset["test"]) == 18

    train_artists = {s.artist_id for s in dataset["train"]}
    val_artists = {s.artist_id for s in dataset["val"]}
    test_artists = {s.artist_id for s in dataset["test"]}
    assert train_artists.isdisjoint(val_artists)
    assert train_artists.isdisjoint(test_artists)
    assert val_artists.isdisjoint(test_artists)

    sample = dataset["test"][0]
    assert sample.gt_heads_world.shape == (24, 3)
    assert sample.gt_tails_world.shape == (24, 3)
    assert sample.features_norm.shape == (128, 8)
    assert len(sample.landmarks_gt_world) == 22
    assert len(sample.landmarks_noisy_world) == 22
    assert sample.bbox_diag_world > 0.5


def test_mini_joint_training_and_calibration_end_to_end(tmp_path: Path) -> None:
    report = run_joint_prediction_benchmark(
        output_dir=tmp_path,
        num_samples=18,
        model_points=128,
        epochs=2,
        batch_size=4,
        seed=42,
        device="cpu",
    )
    assert "methods" in report
    methods = report["methods"]
    for key in (
        "landmark_baseline_noisy",
        "landmark_baseline_oracle",
        "offset_voting",
        "transformer_decoder",
    ):
        assert key in methods
        assert methods[key]["cd_j2j_mean"] >= 0.0
        assert methods[key]["cd_j2b_mean"] >= 0.0
        assert methods[key]["cd_b2b_mean"] >= 0.0

    for arch_key in ("offset_voting", "transformer_decoder"):
        arch_report = methods[arch_key]
        assert "calibration" in arch_report
        assert "ece_uncalibrated" in arch_report["calibration"]
        assert "ece_calibrated" in arch_report["calibration"]
        assert "brier_calibrated" in arch_report["calibration"]
        ckpt = Path(arch_report["checkpoint_path"])
        assert ckpt.exists()
        assert ckpt.with_suffix(".safetensors.sha256").exists()
        assert Path(arch_report["calibrator_path"]).exists()

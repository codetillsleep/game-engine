"""Tests for the 4-architecture >=3-seed benchmark harness and slice analysis (P2-20, P2-21)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml.benchmarks.run_benchmark import run_benchmark


def test_benchmark_harness_rejects_fewer_than_three_seeds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=">= 3 seeds"):
        run_benchmark(output_dir=tmp_path, seeds=(1, 2), epochs=1, device="cpu")


def test_benchmark_harness_four_architectures_three_seeds_and_slices(tmp_path: Path) -> None:
    report = run_benchmark(
        output_dir=tmp_path,
        seeds=(42, 137, 2026),
        samples_per_class=4,
        epochs=1,
        batch_size=8,
        num_points=2048,
        model_points=64,
        device="cpu",
    )

    assert report["dataset"]["leakage"]["is_clean"] is True
    assert len(report["dataset"]["split_manifest_sha256"]) == 64
    assert report["architectures_order"] == [
        "pointnet2",
        "dgcnn",
        "point_transformer",
        "sparse_conv",
    ]
    assert report["seeds"] == [42, 137, 2026]

    for arch in report["architectures_order"]:
        arch_block = report["architectures"][arch]
        assert arch_block["param_count"] > 0
        assert len(arch_block["runs"]) == 3
        agg = arch_block["aggregate"]
        for metric_key in (
            "classification_accuracy",
            "classification_ece",
            "ood_auroc",
            "pose_accuracy",
            "up_axis_accuracy",
            "facing_accuracy",
            "landmark_mean_norm_error",
            "inference_ms_per_mesh",
        ):
            stat = agg[metric_key]
            assert set(stat.keys()) == {"mean", "std", "ci95_half_width", "values"}
            assert len(stat["values"]) == 3

        slices = arch_block["slices_aggregate"]
        assert "by_class" in slices and len(slices["by_class"]) > 0
        assert "by_pose" in slices and len(slices["by_pose"]) > 0
        assert "by_orientation" in slices and len(slices["by_orientation"]) > 0
        assert set(slices["by_landmark_region"].keys()) == {
            "core_torso",
            "upper_limbs",
            "lower_limbs",
        }

    report_path = tmp_path / "benchmark_report.json"
    summary_path = tmp_path / "benchmark_summary.md"
    assert report_path.exists()
    assert summary_path.exists()
    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["dataset"]["split_manifest_sha256"] == report["dataset"]["split_manifest_sha256"]

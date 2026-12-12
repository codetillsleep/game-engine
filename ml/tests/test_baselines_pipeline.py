"""End-to-end training, calibration, OOD, landmark eval, and registry tests (P2-16..P2-19)."""

from __future__ import annotations

from pathlib import Path

import pytest
from ml.training.train_baselines import train_and_evaluate_baselines

from gpu_worker.models import ModelRegistry
from meshcore.intelligence import HUMANOID_LANDMARK_IDS


@pytest.mark.parametrize("arch", ["pointnet2", "dgcnn"])
def test_baseline_training_eval_and_registry(tmp_path: Path, arch: str) -> None:
    out_dir = tmp_path / arch
    summary = train_and_evaluate_baselines(
        output_dir=out_dir,
        architecture=arch,  # type: ignore[arg-type]
        samples_per_class=4,
        epochs=2,
        batch_size=8,
        num_points=2048,
        model_points=128,
        seed=42,
        device="cpu",
    )

    assert summary["splits"]["leakage"]["is_clean"] is True
    assert 0.0 <= summary["classification"]["ece"] <= 1.0
    assert summary["classification"]["temperature"] > 0.0
    assert 0.0 <= summary["ood"]["auroc"] <= 1.0
    assert 0.0 <= summary["pose"]["pose_accuracy"] <= 1.0
    assert 0.0 <= summary["pose"]["up_axis_accuracy"] <= 1.0
    assert 0.0 <= summary["pose"]["facing_accuracy"] <= 1.0

    per_lm = summary["landmarks"]["per_landmark_normalized_error"]
    assert set(per_lm.keys()) == set(HUMANOID_LANDMARK_IDS)
    assert all(val >= 0.0 for val in per_lm.values())

    registry = ModelRegistry(out_dir / "registry.json")
    entries = registry.list_entries()
    assert {e.model_name for e in entries} == {
        "mesh_classifier_v0",
        "pose_orientation_v0",
        "landmark_detector_v0",
    }
    for entry in entries:
        assert entry.weights_path.endswith(".safetensors")
        assert entry.license_notes
        assert entry.dataset_version
        assert entry.git_commit
        loaded = registry.load_weights(entry, device="cpu")
        assert len(loaded) > 0

"""Tests for PointNet++/DGCNN models, safetensors checksums, calibration, OOD, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cpu_worker.tasks.canonicalize import canonicalize_asset_bytes
from gpu_worker.models import (
    ALL_ARCHITECTURES,
    LandmarkDetectorV0,
    MeshClassifierModel,
    ModelRegistry,
    ModelRegistryEntry,
    OODDetector,
    PoseOrientationModel,
    compute_auroc,
    compute_config_hash,
    compute_ece,
    fit_temperature,
    load_verified_safetensors,
    save_verified_safetensors,
    voxel_grid_to_sparse_tensor,
)
from gpu_worker.tasks.inference import run_intelligence_inference
from meshcore.features import build_voxel_grid
from meshcore.intelligence import (
    ASSET_CLASSES,
    AXIS_DIRECTIONS,
    HUMANOID_LANDMARK_IDS,
    POSE_CLASSES,
)
from meshcore.parsers import SupportedFormat, parse_mesh_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_HUMANOID = REPO_ROOT / "tests" / "golden_meshes" / "humanoid_proxy.glb"


@pytest.mark.parametrize("arch", ALL_ARCHITECTURES)
def test_model_forward_shapes_for_all_backbones(arch: str) -> None:
    torch.manual_seed(0)
    x = torch.randn((2, 128, 8), dtype=torch.float32)

    cls_model = MeshClassifierModel(architecture=arch)  # type: ignore[arg-type]
    cls_model.eval()
    probs, logits, emb = cls_model.predict_calibrated(x)
    assert logits.shape == (2, len(ASSET_CLASSES))
    assert probs.shape == (2, len(ASSET_CLASSES))
    assert emb.shape == (2, 128)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)

    pose_model = PoseOrientationModel(architecture=arch)  # type: ignore[arg-type]
    pose_model.eval()
    p_log, u_log, f_log = pose_model(x)
    assert p_log.shape == (2, len(POSE_CLASSES))
    assert u_log.shape == (2, len(AXIS_DIRECTIONS))
    assert f_log.shape == (2, len(AXIS_DIRECTIONS))

    lm_model = LandmarkDetectorV0(architecture=arch)  # type: ignore[arg-type]
    lm_model.eval()
    lm_xyz, lm_conf = lm_model(x)
    assert lm_xyz.shape == (2, len(HUMANOID_LANDMARK_IDS), 3)
    assert lm_conf.shape == (2, len(HUMANOID_LANDMARK_IDS))
    assert torch.all((lm_conf >= 0.0) & (lm_conf <= 1.0))


def test_sparse_voxel_grid_tensor_interop() -> None:
    mesh = parse_mesh_bytes(GOLDEN_HUMANOID.read_bytes(), source_format=SupportedFormat.GLB)
    vox = build_voxel_grid(mesh, resolution=64, mode="occupancy", seed=0)
    sparse = voxel_grid_to_sparse_tensor(vox, device="cpu")
    assert sparse.is_sparse
    assert tuple(sparse.shape) == (64, 64, 64)
    assert int(sparse._nnz()) == int(vox.coords.shape[0])


def test_safetensors_checksum_and_pickle_rejection(tmp_path: Path) -> None:
    model = MeshClassifierModel(architecture="pointnet2")
    ckpt_path = tmp_path / "classifier.safetensors"
    sha = save_verified_safetensors(
        dict(model.state_dict()),
        ckpt_path,
        metadata={"model_name": "test"},
    )
    assert ckpt_path.exists()
    assert ckpt_path.with_suffix(".safetensors.sha256").exists()

    loaded = load_verified_safetensors(ckpt_path, expected_sha256=sha)
    assert set(loaded.keys()) == set(model.state_dict().keys())

    # Corrupted SHA must fail.
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_verified_safetensors(ckpt_path, expected_sha256="0" * 64)

    # Non-safetensors extensions (e.g., .pt/.pkl) must fail immediately.
    bad_pt = tmp_path / "weights.pt"
    bad_pt.write_bytes(b"fake pickle")
    with pytest.raises(ValueError, match="untrusted pickle prohibited"):
        load_verified_safetensors(bad_pt, expected_sha256="0" * 64)

    with pytest.raises(ValueError, match=r"must use '\.safetensors'"):
        save_verified_safetensors(dict(model.state_dict()), tmp_path / "bad.pt")


def test_temperature_scaling_ece_and_ood_separation() -> None:
    rng = np.random.default_rng(7)
    n = 120
    labels_np = rng.integers(0, len(ASSET_CLASSES), size=n, dtype=np.int64)
    # Overconfident logits (large temperature optimal > 1).
    logits_np = rng.normal(loc=0.0, scale=0.8, size=(n, len(ASSET_CLASSES))).astype(np.float32)
    logits_np[np.arange(n), labels_np] += 4.5

    logits_t = torch.from_numpy(logits_np)
    labels_t = torch.from_numpy(labels_np)
    probs_before = torch.softmax(logits_t, dim=-1)
    ece_before = compute_ece(probs_before, labels_t)
    assert 0.0 <= ece_before.ece <= 1.0

    temp = fit_temperature(logits_t, labels_t)
    assert 0.05 <= temp <= 20.0
    ece_after = compute_ece(torch.softmax(logits_t / temp, dim=-1), labels_t)
    assert 0.0 <= ece_after.ece <= 1.0

    # OOD separation check: ID embeddings centered near class prototypes vs far shifted OOD.
    emb_id = np.zeros((n, 16), dtype=np.float64)
    for i, c in enumerate(labels_np):
        emb_id[i, int(c)] = 4.0
        emb_id[i] += rng.normal(0.0, 0.2, size=16)

    detector = OODDetector.fit(emb_id, logits_np, labels_np, temperature=temp)
    emb_ood = rng.normal(loc=10.0, scale=0.5, size=(30, 16))
    logits_ood = rng.normal(loc=0.0, scale=0.2, size=(30, len(ASSET_CLASSES)))

    id_scores, _, _, _ = detector.raw_scores(emb_id, logits_np)
    ood_scores, _, _, _ = detector.raw_scores(emb_ood, logits_ood)
    assert compute_auroc(id_scores, ood_scores) > 0.99

    sample_ood = detector.score_one(emb_ood[0], logits_ood[0])
    assert sample_ood.is_ood is True


def test_registry_provenance_enforcement_and_gpu_inference_pipeline(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")
    ckpt_dir = tmp_path / "checkpoints"

    cls_model = MeshClassifierModel(architecture="pointnet2")
    pose_model = PoseOrientationModel(architecture="pointnet2")
    lm_model = LandmarkDetectorV0(architecture="pointnet2")

    cls_sha = save_verified_safetensors(dict(cls_model.state_dict()), ckpt_dir / "cls.safetensors")
    pose_sha = save_verified_safetensors(
        dict(pose_model.state_dict()), ckpt_dir / "pose.safetensors"
    )
    lm_sha = save_verified_safetensors(dict(lm_model.state_dict()), ckpt_dir / "lm.safetensors")

    cfg = {"model_points": 256}
    # Empty license_notes must be rejected.
    with pytest.raises(ValueError, match="license_notes"):
        registry.register(
            ModelRegistryEntry(
                model_name="mesh_classifier_v0",
                model_version="0.1.0",
                task="classifier",
                architecture="pointnet2",
                weights_path="checkpoints/cls.safetensors",
                weights_sha256=cls_sha,
                dataset_version="synth-cc0-v0.1.0",
                config=cfg,
                config_hash=compute_config_hash(cfg),
                git_commit="abc1234",
                metrics={"ece": 0.05},
                license_notes="",
            )
        )

    ood = OODDetector.fit(
        np.random.default_rng(1).normal(size=(16, 128)),
        np.random.default_rng(1).normal(size=(16, len(ASSET_CLASSES))),
        np.arange(16) % len(ASSET_CLASSES),
    )

    for name, task, rel, sha, ood_dict in (
        ("mesh_classifier_v0", "classifier", "checkpoints/cls.safetensors", cls_sha, ood.to_dict()),
        ("pose_orientation_v0", "pose", "checkpoints/pose.safetensors", pose_sha, None),
        ("landmark_detector_v0", "landmarks", "checkpoints/lm.safetensors", lm_sha, None),
    ):
        registry.register(
            ModelRegistryEntry(
                model_name=name,
                model_version="0.1.0",
                task=task,
                architecture="pointnet2",
                weights_path=rel,
                weights_sha256=sha,
                dataset_version="synth-cc0-v0.1.0",
                config=cfg,
                config_hash=compute_config_hash(cfg),
                git_commit="abc1234",
                metrics={"ok": True},
                license_notes="Synthetic CC0-1.0 test checkpoint",
                ood_state=ood_dict,
            )
        )

    canon = canonicalize_asset_bytes(GOLDEN_HUMANOID.read_bytes(), source_format="glb")
    out = run_intelligence_inference(
        canon.canonical_npz,
        canon.canonical_json,
        registry_path=registry.registry_path,
        num_points=2048,
        seed=0,
        device="cpu",
    )

    assert out["classification"]["predicted_class"] in ASSET_CLASSES
    assert out["pose"]["pose"] in POSE_CLASSES
    assert out["pose"]["up_axis"] in AXIS_DIRECTIONS
    assert out["pose"]["facing"] in AXIS_DIRECTIONS
    assert len(out["landmarks"]["landmarks"]) == len(HUMANOID_LANDMARK_IDS)
    assert [p["id"] for p in out["landmarks"]["landmarks"]] == list(HUMANOID_LANDMARK_IDS)

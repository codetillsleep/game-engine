"""Tests for P3-12..P3-17 skin weights loss, metrics, 6 augmentations, and benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from ml.eval.skin_metrics import evaluate_skin_predictions
from ml.training.skin_losses import compute_skin_weight_loss
from ml.training.train_skin_weights import (
    ALL_SKIN_AUGMENTATIONS,
    augment_skinning_sample,
    generate_synthetic_skin_dataset,
    run_skin_weights_benchmark,
)

from rigcore.schema import SparseSkinWeights
from rigcore.skin_refine import refine_skin_weights


def test_multi_term_deformation_aware_loss_and_gradients() -> None:
    ds = generate_synthetic_skin_dataset(num_samples=6, seed=42)
    sample = ds["train"][0]

    verts_t = torch.from_numpy(sample.vertices_world).float()
    gt_w_t = torch.from_numpy(sample.gt_weights_dense).float()
    face_edge_t = torch.from_numpy(sample.face_edges).long()
    heads_t = torch.from_numpy(sample.bone_heads_world).float()
    parents_t = torch.tensor(sample.bone_parents, dtype=torch.long)

    # Identical weights must give zero weight error & zero deformation error.
    zero_loss, zero_parts = compute_skin_weight_loss(
        gt_w_t,
        gt_w_t,
        verts_t,
        face_edge_t,
        heads_t,
        parents_t,
        sample.bbox_diag_world,
        num_random_poses=2,
        generator=torch.Generator().manual_seed(1),
    )
    assert zero_parts["weight_error"] < 1e-5
    assert zero_parts["deformation_error"] < 1e-6
    assert torch.isfinite(zero_loss)

    # Differentiable logits produce non-zero gradients across all terms.
    rng = np.random.default_rng(123)
    logits = torch.nn.Parameter(
        torch.from_numpy(rng.normal(scale=0.5, size=gt_w_t.shape)).float()
    )
    pred_w = torch.softmax(logits, dim=-1)
    loss, parts = compute_skin_weight_loss(
        pred_w,
        gt_w_t,
        verts_t,
        face_edge_t,
        heads_t,
        parents_t,
        sample.bbox_diag_world,
        num_random_poses=2,
        generator=torch.Generator().manual_seed(2),
    )
    for k in ("weight_error", "sparsity", "laplacian_smoothness", "deformation_error"):
        assert k in parts
        assert parts[k] > 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum().item()) > 0.0


def test_skin_metrics_exactness_and_per_slice_breakdown() -> None:
    ds = generate_synthetic_skin_dataset(num_samples=6, seed=7)
    s0 = ds["test"][0]
    exact_sparse = refine_skin_weights(s0.gt_weights_dense, s0.faces, smooth_iters=0)
    exact_dense = np.zeros_like(s0.gt_weights_dense, dtype=np.float64)
    np.add.at(
        exact_dense,
        (np.arange(s0.vertices_world.shape[0])[:, None], exact_sparse.indices),
        exact_sparse.weights,
    )

    rep_exact = evaluate_skin_predictions(
        [exact_sparse],
        [exact_dense],
        [s0.vertices_world],
        [s0.rig],
        [s0.bbox_diag_world],
        slice_tags=[s0.slice_tag],
    )
    assert rep_exact["weight_l1_mean"] == pytest.approx(0.0, abs=1e-6)
    assert rep_exact["influence_precision_at_005"] == pytest.approx(1.0, abs=1e-6)
    assert rep_exact["influence_recall_at_005"] == pytest.approx(1.0, abs=1e-6)
    assert rep_exact["deformation_error_mean"] == pytest.approx(0.0, abs=1e-6)
    assert s0.slice_tag in rep_exact["by_slice"]

    # Perturbed weights shift to hips=0 for everything -> nonzero errors.
    bad_idx = np.zeros((s0.vertices_world.shape[0], 1), dtype=np.int32)
    bad_w = np.ones((s0.vertices_world.shape[0], 1), dtype=np.float32)
    bad_sparse = SparseSkinWeights(indices=bad_idx, weights=bad_w)
    rep_bad = evaluate_skin_predictions(
        [bad_sparse],
        [exact_dense],
        [s0.vertices_world],
        [s0.rig],
        [s0.bbox_diag_world],
        slice_tags=["broken"],
    )
    assert rep_bad["weight_l1_mean"] > 0.5
    assert rep_bad["deformation_error_mean"] > 0.02


def test_all_six_skinning_augmentations() -> None:
    ds = generate_synthetic_skin_dataset(num_samples=6, seed=11)
    base = ds["train"][0]
    assert set(ALL_SKIN_AUGMENTATIONS) == {
        "random_pose",
        "scale_proportion_jitter",
        "noise",
        "remesh",
        "partial_occlusion",
        "mirror",
    }

    rng = np.random.default_rng(99)
    for mode in ALL_SKIN_AUGMENTATIONS:
        aug = augment_skinning_sample(base, mode=mode, rng=rng)
        assert aug.vertices_world.shape[1] == 3
        assert aug.gt_weights_dense.shape == (aug.vertices_world.shape[0], 24)
        assert np.all(aug.gt_weights_dense >= 0.0)
        assert np.allclose(aug.gt_weights_dense.sum(axis=1), 1.0, atol=1e-4)
        assert aug.graph.node_features.shape == (aug.vertices_world.shape[0], 9)
        if mode == "mirror":
            assert np.allclose(aug.vertices_world[:, 0], -base.vertices_world[:, 0], atol=1e-5)
            # upper_leg_L (16) and upper_leg_R (17) weight columns must swap on mirror
            assert np.allclose(
                aug.gt_weights_dense[:, 16], base.gt_weights_dense[:, 17], atol=1e-5
            )


def test_mini_skin_weights_benchmark_end_to_end(tmp_path: Path) -> None:
    report = run_skin_weights_benchmark(
        output_dir=tmp_path,
        num_samples=12,
        epochs=2,
        seed=42,
        device="cpu",
    )
    methods = report["methods"]
    for key in ("heat_diffusion", "geodesic_voxel", "point_mlp_baseline", "mesh_graph_gnn"):
        assert key in methods
        assert methods[key]["weight_l1_mean"] >= 0.0
        assert methods[key]["deformation_error_mean"] >= 0.0
        assert "by_slice" in methods[key]

    for learned_key in ("point_mlp_baseline", "mesh_graph_gnn"):
        ckpt = Path(methods[learned_key]["checkpoint_path"])
        assert ckpt.exists()
        assert ckpt.with_suffix(".safetensors.sha256").exists()
        assert "comparison_vs_baselines" in methods[learned_key]

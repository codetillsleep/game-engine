"""Tests for P3-07/P3-09 H-Core joint predictors, Rig conversion, and per-joint calibration."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch

from gpu_worker.models import (
    OffsetVotingJointNet,
    PerJointConfidenceCalibrator,
    TransformerJointDecoderNet,
    compute_binary_calibration,
    load_verified_safetensors,
    predictions_to_hcore_rig,
    save_verified_safetensors,
)
from meshcore.features.transforms import compute_unit_bbox_transform
from rigcore.templates.humanoid import H_CORE_TEMPLATE
from rigcore.validators import validate_rig

GPU_MODELS_DIR = Path(__file__).resolve().parents[1] / "src" / "gpu_worker" / "models"


def test_joint_predictors_forward_shapes_and_template_conditioning() -> None:
    torch.manual_seed(7)
    x = torch.randn((2, 128, 8), dtype=torch.float32)

    voting_net = OffsetVotingJointNet(backbone="pointnet2", emb_dim=64, hidden_dim=64)
    voting_net.eval()
    v_out = voting_net.forward_with_diagnostics(x)
    assert v_out.pred_heads.shape == (2, 24, 3)
    assert v_out.pred_tails.shape == (2, 24, 3)
    assert v_out.conf_logits.shape == (2, 24)
    assert torch.isfinite(v_out.pred_heads).all()
    assert torch.isfinite(v_out.pred_tails).all()
    assert torch.isfinite(v_out.conf_logits).all()
    assert "vote_dispersion" in v_out.aux
    assert v_out.aux["vote_dispersion"].shape == (2, 24)
    assert float(v_out.aux["vote_dispersion"].min().item()) >= 0.0

    xfm_net = TransformerJointDecoderNet(
        backbone="pointnet2",
        emb_dim=64,
        d_model=64,
        nhead=4,
        num_layers=2,
    )
    xfm_net.eval()
    x_heads, x_tails, x_logits = xfm_net(x)
    assert x_heads.shape == (2, 24, 3)
    assert x_tails.shape == (2, 24, 3)
    assert x_logits.shape == (2, 24)
    assert torch.isfinite(x_heads).all()
    assert torch.isfinite(x_tails).all()
    assert torch.isfinite(x_logits).all()


def test_joint_predictors_safetensors_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    x = torch.randn((1, 128, 8), dtype=torch.float32)

    models = [
        ("offset_voting", OffsetVotingJointNet(backbone="pointnet2", emb_dim=64, hidden_dim=64)),
        (
            "transformer_decoder",
            TransformerJointDecoderNet(backbone="pointnet2", emb_dim=64, d_model=64, num_layers=2),
        ),
    ]

    for name, model in models:
        model.eval()
        with torch.no_grad():
            expected_heads, expected_tails, expected_logits = model(x)

        ckpt_path = tmp_path / f"{name}.safetensors"
        digest = save_verified_safetensors(
            model.state_dict(),
            ckpt_path,
            metadata={"model": name},
        )
        loaded_state = load_verified_safetensors(ckpt_path, expected_sha256=digest)

        reloaded = (
            OffsetVotingJointNet(backbone="pointnet2", emb_dim=64, hidden_dim=64)
            if name == "offset_voting"
            else TransformerJointDecoderNet(
                backbone="pointnet2", emb_dim=64, d_model=64, num_layers=2
            )
        )
        reloaded.load_state_dict(loaded_state)
        reloaded.eval()
        with torch.no_grad():
            actual_heads, actual_tails, actual_logits = reloaded(x)

        assert torch.allclose(actual_heads, expected_heads, atol=1e-6)
        assert torch.allclose(actual_tails, expected_tails, atol=1e-6)
        assert torch.allclose(actual_logits, expected_logits, atol=1e-6)


def test_predictions_to_hcore_rig_validates() -> None:
    heads_world = np.asarray(
        [spec.default_head for spec in H_CORE_TEMPLATE.specs],
        dtype=np.float64,
    )
    tails_world = np.asarray(
        [spec.default_tail for spec in H_CORE_TEMPLATE.specs],
        dtype=np.float64,
    )
    all_pts = np.vstack([heads_world, tails_world])
    tf = compute_unit_bbox_transform(all_pts)

    scale = tf.scale
    center = tf.center
    heads_norm = (heads_world - center[None, :]) / scale
    tails_norm = (tails_world - center[None, :]) / scale
    confs = np.full((24,), 0.92, dtype=np.float64)

    rig = predictions_to_hcore_rig(
        heads_norm,
        tails_norm,
        confs,
        tf.inverse_transform,
        model_name="transformer_joint_decoder",
        model_version="1.0.0",
        input_sha256="abc123",
    )
    assert rig.template == "H-Core"
    assert len(rig.bones) == 24
    for spec, bone in zip(H_CORE_TEMPLATE.specs, rig.bones, strict=True):
        assert bone.name == spec.name
        assert bone.parent == spec.parent
        assert 0.0 <= bone.confidence <= 1.0

    report = validate_rig(rig)
    by_code = {c.code: c for c in report.checks}
    assert by_code["SINGLE_ROOT"].passed
    assert by_code["ACYCLIC_HIERARCHY"].passed
    assert by_code["BONE_LENGTH_BOUNDS"].passed


def test_per_joint_confidence_calibrator_reduces_ece_and_roundtrips(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # Create overconfident synthetic logits on val (100x24) and test (80x24)
    val_true_logit = rng.normal(loc=0.4, scale=1.2, size=(100, 24))
    val_probs_true = 1.0 / (1.0 + np.exp(-val_true_logit))
    val_targets = (rng.uniform(0.0, 1.0, size=(100, 24)) < val_probs_true).astype(np.float64)
    val_logits = val_true_logit * 3.5 + 1.2  # deliberately overconfident

    test_true_logit = rng.normal(loc=0.4, scale=1.2, size=(80, 24))
    test_probs_true = 1.0 / (1.0 + np.exp(-test_true_logit))
    test_targets = (rng.uniform(0.0, 1.0, size=(80, 24)) < test_probs_true).astype(np.float64)
    test_logits = test_true_logit * 3.5 + 1.2

    raw_probs = 1.0 / (1.0 + np.exp(-test_logits))
    uncal_report = compute_binary_calibration(
        raw_probs,
        test_targets,
        joint_names=H_CORE_TEMPLATE.bone_names,
    )

    calibrator = PerJointConfidenceCalibrator.fit(
        torch.from_numpy(val_logits).float(),
        torch.from_numpy(val_targets).float(),
        error_threshold=0.03,
        joint_names=H_CORE_TEMPLATE.bone_names,
    )
    cal_probs = calibrator.calibrate_numpy(test_logits)
    cal_report = compute_binary_calibration(
        cal_probs,
        test_targets,
        joint_names=H_CORE_TEMPLATE.bone_names,
    )

    assert cal_report.ece < uncal_report.ece
    assert cal_report.brier < uncal_report.brier
    assert len(cal_report.per_joint_ece) == 24

    cal_path = tmp_path / "joint_calibration.json"
    calibrator.save_json(cal_path)
    reloaded = PerJointConfidenceCalibrator.load_json(cal_path)
    assert np.allclose(reloaded.calibrate_numpy(test_logits), cal_probs, atol=1e-7)


def test_no_ml_imports_in_gpu_worker_joint_modules() -> None:
    for mod_name in ("joint_predictors.py", "joint_calibration.py"):
        source = (GPU_MODELS_DIR / mod_name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "ml" and not alias.name.startswith("ml.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "ml" and not node.module.startswith("ml.")

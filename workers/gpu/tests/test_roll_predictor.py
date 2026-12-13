"""Tests for P3-10 RollResidualNet prediction and safetensors persistence."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch

from gpu_worker.models import (
    RollResidualNet,
    extract_bone_roll_features,
    load_verified_safetensors,
    save_verified_safetensors,
)
from rigcore.templates.humanoid import H_CORE_TEMPLATE

GPU_MODELS_DIR = Path(__file__).resolve().parents[1] / "src" / "gpu_worker" / "models"


def test_roll_residual_net_forward_and_safetensors_roundtrip(tmp_path: Path) -> None:
    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float32)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float32)
    rule_roll = np.linspace(-45.0, 45.0, num=24, dtype=np.float32)

    pts_xyz = np.random.default_rng(7).normal(size=(128, 3)).astype(np.float32)
    pts_normals = np.random.default_rng(8).normal(size=(128, 3)).astype(np.float32)
    pts_normals /= np.maximum(np.linalg.norm(pts_normals, axis=1, keepdims=True), 1e-6)

    b_feat, g_feat = extract_bone_roll_features(
        heads,
        tails,
        rule_roll,
        points_xyz=pts_xyz,
        points_normals=pts_normals,
    )
    assert b_feat.shape == (24, 18)
    assert g_feat.shape == (24, 6)
    assert np.isfinite(b_feat).all()
    assert np.isfinite(g_feat).all()

    b_t = torch.from_numpy(np.stack([b_feat, b_feat], axis=0))
    g_t = torch.from_numpy(np.stack([g_feat, g_feat], axis=0))
    r_t = torch.from_numpy(np.stack([rule_roll, rule_roll], axis=0))

    torch.manual_seed(5)
    model = RollResidualNet(num_bones=24, d_model=64, nhead=4, num_layers=2)
    model.eval()
    with torch.no_grad():
        pred_deg, res_deg, sin_cos = model(b_t, g_t, r_t)

    assert pred_deg.shape == (2, 24)
    assert res_deg.shape == (2, 24)
    assert sin_cos.shape == (2, 24, 2)
    assert torch.isfinite(pred_deg).all()
    assert torch.all((pred_deg >= -180.0) & (pred_deg <= 180.0))
    norms = torch.norm(sin_cos, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    ckpt_path = tmp_path / "roll_residual.safetensors"
    digest = save_verified_safetensors(model.state_dict(), ckpt_path, metadata={"task": "P3-10"})
    loaded = load_verified_safetensors(ckpt_path, expected_sha256=digest)
    reloaded = RollResidualNet(num_bones=24, d_model=64, nhead=4, num_layers=2)
    reloaded.load_state_dict(loaded)
    reloaded.eval()
    with torch.no_grad():
        r_pred, r_res, r_sc = reloaded(b_t, g_t, r_t)
    assert torch.allclose(r_pred, pred_deg, atol=1e-5)
    assert torch.allclose(r_res, res_deg, atol=1e-5)
    assert torch.allclose(r_sc, sin_cos, atol=1e-6)


def test_no_ml_imports_in_roll_predictor() -> None:
    source = (GPU_MODELS_DIR / "roll_predictor.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "ml" and not alias.name.startswith("ml.")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "ml" and not node.module.startswith("ml.")

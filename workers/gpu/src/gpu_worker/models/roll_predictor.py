"""Learned residual roll predictor conditioned on bone graph and surface normals (P3-10)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from rigcore.hierarchy import swing_from_y_matrix
from rigcore.templates.humanoid import H_CORE_TEMPLATE


def extract_bone_roll_features(
    heads: NDArray[np.floating[Any]],
    tails: NDArray[np.floating[Any]],
    rule_roll_deg: NDArray[np.floating[Any]],
    *,
    points_xyz: NDArray[np.floating[Any]] | None = None,
    points_normals: NDArray[np.floating[Any]] | None = None,
    k_neighbors: int = 16,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build [J, 18] bone structural features and [J, 6] local surface twist features."""
    h64 = np.asarray(heads, dtype=np.float64)
    t64 = np.asarray(tails, dtype=np.float64)
    r64 = np.asarray(rule_roll_deg, dtype=np.float64)
    n_bones = int(h64.shape[0])
    if h64.shape != (n_bones, 3) or t64.shape != (n_bones, 3):
        raise ValueError("heads and tails must have shape [J, 3].")
    if r64.shape != (n_bones,):
        raise ValueError("rule_roll_deg must have shape [J].")

    name_to_idx = {spec.name: idx for idx, spec in enumerate(H_CORE_TEMPLATE.specs)}
    parent_idx = [-1] * n_bones
    first_child_idx = [-1] * n_bones
    for idx, spec in enumerate(H_CORE_TEMPLATE.specs[:n_bones]):
        if spec.parent is not None and spec.parent in name_to_idx:
            p_i = name_to_idx[spec.parent]
            parent_idx[idx] = p_i
            if first_child_idx[p_i] == -1:
                first_child_idx[p_i] = idx

    vecs = t64 - h64
    lens = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit_dirs = np.where(lens > 1e-8, vecs / np.maximum(lens, 1e-8), np.array([[0.0, 1.0, 0.0]]))

    bone_feats = np.zeros((n_bones, 18), dtype=np.float32)
    for j in range(n_bones):
        p_i = parent_idx[j]
        c_i = first_child_idx[j]
        p_dir = unit_dirs[p_i] if p_i >= 0 else unit_dirs[j]
        c_dir = unit_dirs[c_i] if c_i >= 0 else unit_dirs[j]
        rad = math.radians(float(r64[j]))
        bone_feats[j, 0:3] = h64[j].astype(np.float32)
        bone_feats[j, 3:6] = t64[j].astype(np.float32)
        bone_feats[j, 6:9] = unit_dirs[j].astype(np.float32)
        bone_feats[j, 9] = float(lens[j, 0])
        bone_feats[j, 10:13] = p_dir.astype(np.float32)
        bone_feats[j, 13:16] = c_dir.astype(np.float32)
        bone_feats[j, 16] = float(math.sin(rad))
        bone_feats[j, 17] = float(math.cos(rad))

    geo_feats = np.zeros((n_bones, 6), dtype=np.float32)
    if points_xyz is not None and points_xyz.shape[0] > 0:
        pts64 = np.asarray(points_xyz, dtype=np.float64)
        nrm64 = (
            np.asarray(points_normals, dtype=np.float64)
            if points_normals is not None and points_normals.shape == pts64.shape
            else None
        )
        mids = 0.5 * (h64 + t64)  # [J, 3]
        k = min(max(k_neighbors, 3), int(pts64.shape[0]))
        for j in range(n_bones):
            dists_sq = np.sum((pts64 - mids[j : j + 1]) ** 2, axis=1)
            nn_idx = np.argpartition(dists_sq, kth=k - 1)[:k]
            nbr_pts = pts64[nn_idx]
            offsets = nbr_pts - mids[j : j + 1]

            # Project neighbor geometry into the bone's roll=0 swing frame (x0, y0, z0).
            swing = swing_from_y_matrix(unit_dirs[j])
            local_off = offsets @ swing  # [K, 3]
            cross_off = local_off[:, [0, 2]]  # [K, 2]
            cov = (cross_off.T @ cross_off) / float(k)
            eigvals, eigvecs = np.linalg.eigh(cov)
            # Dominant thickness axis (smaller or larger variance distinguishes front vs side)
            principal_2d = eigvecs[:, 1] if eigvals[1] > eigvals[0] else eigvecs[:, 0]
            if principal_2d[1] < 0.0:
                principal_2d = -principal_2d

            geo_feats[j, 0] = float(principal_2d[0])
            geo_feats[j, 1] = float(principal_2d[1])
            geo_feats[j, 2] = float(math.sqrt(max(float(eigvals[1]), 0.0)))

            if nrm64 is not None:
                local_nrm = nrm64[nn_idx] @ swing
                # Focus on normals aligned closer to +Z in the swing frame (front-facing surfaces).
                front_w = np.maximum(local_nrm[:, 2], 0.0) + 0.1
                weighted_nrm = np.sum(local_nrm * front_w[:, None], axis=0)
                n_norm = float(np.linalg.norm(weighted_nrm))
                if n_norm > 1e-8:
                    weighted_nrm /= n_norm
                geo_feats[j, 3:6] = weighted_nrm.astype(np.float32)

    return bone_feats, geo_feats


class RollResidualNet(nn.Module):
    """Transformer encoder predicting per-bone roll residuals over rule-based roll."""

    def __init__(
        self,
        *,
        num_bones: int = 24,
        bone_feat_dim: int = 18,
        geo_feat_dim: int = 6,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_bones = num_bones
        self.bone_feat_dim = bone_feat_dim
        self.geo_feat_dim = geo_feat_dim

        in_dim = bone_feat_dim + geo_feat_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.bone_embed = nn.Parameter(torch.randn(1, num_bones, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def forward(
        self,
        bone_features: torch.Tensor,
        local_geo_features: torch.Tensor,
        rule_roll_deg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict (pred_roll_deg [B,J], residual_deg [B,J], residual_sin_cos [B,J,2])."""
        x_in = torch.cat([bone_features, local_geo_features], dim=-1)
        tokens: torch.Tensor = self.input_proj(x_in) + self.bone_embed[:, : bone_features.shape[1]]
        encoded: torch.Tensor = self.encoder(tokens)
        raw_sc: torch.Tensor = self.head(encoded)
        # Residual unit vector (sin(delta), cos(delta)), biased toward 0 deg via residual init
        raw_cos_biased = torch.stack([raw_sc[..., 0], raw_sc[..., 1] + 1.5], dim=-1)
        sin_cos = F.normalize(raw_cos_biased, dim=-1, eps=1e-6)
        residual_rad = torch.atan2(sin_cos[..., 0], sin_cos[..., 1])
        residual_deg = torch.rad2deg(residual_rad)
        pred_roll_deg = ((rule_roll_deg + residual_deg + 180.0) % 360.0) - 180.0
        return pred_roll_deg, residual_deg, sin_cos

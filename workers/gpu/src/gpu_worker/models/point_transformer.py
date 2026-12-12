"""Point Transformer backbone with vector self-attention and 3D relative position encoding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_worker.models.pointnet2 import index_points, knn_group


class PointTransformerBlock(nn.Module):
    """Local kNN vector attention block (Zhao et al., Point Transformer style)."""

    def __init__(self, dim: int, *, k: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.k = k
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, pos: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """pos: [B, N, 3], features: [B, N, C] -> [B, N, C]."""
        knn_idx = knn_group(pos, pos, self.k)  # [B, N, K]
        rel_pos = pos.unsqueeze(2) - index_points(pos, knn_idx)  # [B, N, K, 3]
        pos_enc: torch.Tensor = self.pos_mlp(rel_pos)  # [B, N, K, C]

        q: torch.Tensor = self.q_proj(features).unsqueeze(2)  # [B, N, 1, C]
        k_nbr: torch.Tensor = index_points(self.k_proj(features), knn_idx)  # [B, N, K, C]
        v_nbr: torch.Tensor = index_points(self.v_proj(features), knn_idx)  # [B, N, K, C]

        attn_logits: torch.Tensor = self.attn_mlp(q - k_nbr + pos_enc)  # [B, N, K, C]
        attn = F.softmax(attn_logits, dim=2)
        agg = torch.sum(attn * (v_nbr + pos_enc), dim=2)  # [B, N, C]
        out: torch.Tensor = self.norm(features + agg)
        return out


class PointTransformerBackbone(nn.Module):
    """Multi-scale Point Transformer encoder returning global & per-point features."""

    def __init__(
        self,
        *,
        in_channels: int = 8,
        hidden_dim: int = 64,
        emb_dim: int = 128,
        k: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block1 = PointTransformerBlock(hidden_dim, k=k)
        self.block2 = PointTransformerBlock(hidden_dim, k=k)
        self.point_proj = nn.Sequential(
            nn.Conv1d(hidden_dim * 2, emb_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """points: [B, N, C] -> (global_embedding [B, emb_dim], point_features [B, emb_dim, N])."""
        pos = points[:, :, :3].contiguous()
        h0: torch.Tensor = self.input_proj(points)
        h1 = self.block1(pos, h0)
        h2 = self.block2(pos, h1)
        multi = torch.cat([h1, h2], dim=-1).transpose(1, 2).contiguous()  # [B, 2*hidden, N]
        point_features: torch.Tensor = self.point_proj(multi)  # [B, emb_dim, N]

        pooled_max = torch.max(point_features, dim=2).values
        pooled_mean = torch.mean(point_features, dim=2)
        global_embedding: torch.Tensor = self.global_proj(
            torch.cat([pooled_max, pooled_mean], dim=1)
        )
        return global_embedding, point_features

"""DGCNN / EdgeConv backbone for point-cloud classification, pose, and landmarks."""

from __future__ import annotations

import torch
import torch.nn as nn


def knn_indices(features: torch.Tensor, k: int) -> torch.Tensor:
    """Compute [B, N, k] k-nearest neighbors in feature space."""
    k_eff = min(k, features.shape[2])
    x_t = features.transpose(1, 2).contiguous()  # [B, N, C]
    dists = torch.cdist(x_t.float(), x_t.float(), p=2.0)  # [B, N, N]
    _, idx = torch.topk(dists, k=k_eff, dim=-1, largest=False, sorted=True)
    return idx


class EdgeConvBlock(nn.Module):
    """Dynamic Graph CNN EdgeConv layer using [x_j - x_i, x_i] edge aggregation."""

    def __init__(self, in_channels: int, out_channels: int, *, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, N] -> [B, out_channels, N]."""
        batch_size, channels, n_pts = x.shape
        idx = knn_indices(x, self.k)  # [B, N, k_eff]
        k_eff = idx.shape[2]

        x_t = x.transpose(1, 2).contiguous()  # [B, N, C]
        batch_offset = (
            torch.arange(batch_size, dtype=torch.long, device=x.device).view(-1, 1, 1) * n_pts
        )
        flat_idx = (idx + batch_offset).view(-1)
        neighbors = x_t.view(batch_size * n_pts, channels)[flat_idx].view(
            batch_size, n_pts, k_eff, channels
        )
        center = x_t.unsqueeze(2).expand(-1, -1, k_eff, -1)
        edge_feat = torch.cat([neighbors - center, center], dim=-1)  # [B, N, k_eff, 2C]
        edge_conv = edge_feat.permute(0, 3, 1, 2).contiguous()  # [B, 2C, N, k_eff]
        out: torch.Tensor = self.conv(edge_conv)
        return torch.max(out, dim=3).values


class DGCNNBackbone(nn.Module):
    """Multi-scale EdgeConv backbone returning global embedding and per-point features."""

    def __init__(
        self,
        *,
        in_channels: int = 8,
        emb_dim: int = 128,
        k: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        self.edge1 = EdgeConvBlock(in_channels, 32, k=k)
        self.edge2 = EdgeConvBlock(32, 64, k=k)
        self.edge3 = EdgeConvBlock(64, 64, k=k)
        self.proj = nn.Sequential(
            nn.Conv1d(32 + 64 + 64, emb_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """points: [B, N, C] -> (global_embedding [B, emb_dim], point_features [B, emb_dim, N])."""
        x = points.transpose(1, 2).contiguous()  # [B, C, N]
        x1 = self.edge1(x)
        x2 = self.edge2(x1)
        x3 = self.edge3(x2)
        multi_scale = torch.cat([x1, x2, x3], dim=1)  # [B, 160, N]
        point_features: torch.Tensor = self.proj(multi_scale)  # [B, emb_dim, N]

        pooled_max = torch.max(point_features, dim=2).values
        pooled_mean = torch.mean(point_features, dim=2)
        global_embedding: torch.Tensor = self.global_proj(
            torch.cat([pooled_max, pooled_mean], dim=1)
        )
        return global_embedding, point_features

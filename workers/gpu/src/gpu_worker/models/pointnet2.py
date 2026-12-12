"""PointNet++ backbone (deterministic FPS + kNN Set Abstraction & Feature Propagation)."""

from __future__ import annotations

import torch
import torch.nn as nn


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Deterministic farthest point sampling starting at index 0. Returns [B, S] indices."""
    device = xyz.device
    batch_size, n_pts, _ = xyz.shape
    s = min(npoint, n_pts)
    centroids = torch.zeros((batch_size, s), dtype=torch.long, device=device)
    distance = torch.full((batch_size, n_pts), 1e10, dtype=xyz.dtype, device=device)
    farthest = torch.zeros((batch_size,), dtype=torch.long, device=device)
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)

    for i in range(s):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance = torch.where(mask, dist, distance)
        farthest = torch.argmax(distance, dim=-1)
    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather [B, N, C] points by indices [B, S] or [B, S, K]."""
    batch_size = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = (
        torch.arange(batch_size, dtype=torch.long, device=points.device)
        .view(view_shape)
        .repeat(repeat_shape)
    )
    return points[batch_indices, idx, :]


def knn_group(xyz: torch.Tensor, new_xyz: torch.Tensor, k: int) -> torch.Tensor:
    """Return [B, S, K] k-nearest neighbor indices in xyz for each query in new_xyz."""
    k_eff = min(k, xyz.shape[1])
    dists = torch.cdist(new_xyz.float(), xyz.float(), p=2.0)
    _, idx = torch.topk(dists, k=k_eff, dim=-1, largest=False, sorted=True)
    return idx


class SetAbstraction(nn.Module):
    """PointNet++ Set Abstraction layer with relative local coordinates."""

    def __init__(
        self,
        npoint: int,
        k: int,
        in_channel: int,
        mlp: list[int],
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.k = k
        layers: list[nn.Module] = []
        last_ch = in_channel
        for out_ch in mlp:
            layers.append(nn.Conv2d(last_ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.GELU())
            last_ch = out_ch
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        xyz: torch.Tensor,
        features: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """xyz: [B, N, 3], features: [B, C, N] -> new_xyz [B, S, 3], new_features [B, C', S]."""
        fps_idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, fps_idx)
        group_idx = knn_group(xyz, new_xyz, self.k)
        grouped_xyz = index_points(xyz, group_idx) - new_xyz.unsqueeze(2)  # [B, S, K, 3]

        if features is not None:
            feats_t = features.transpose(1, 2).contiguous()  # [B, N, C]
            grouped_feats = index_points(feats_t, group_idx)  # [B, S, K, C]
            grouped = torch.cat([grouped_xyz, grouped_feats], dim=-1)
        else:
            grouped = grouped_xyz

        grouped_conv = grouped.permute(0, 3, 2, 1).contiguous()  # [B, 3+C, K, S]
        out: torch.Tensor = self.mlp(grouped_conv)
        pooled = torch.max(out, dim=2).values  # [B, out_ch, S]
        return new_xyz, pooled


class FeaturePropagation(nn.Module):
    """PointNet++ Feature Propagation via inverse-distance weighted 3-NN interpolation."""

    def __init__(self, in_channel: int, mlp: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_ch = in_channel
        for out_ch in mlp:
            layers.append(nn.Conv1d(last_ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.GELU())
            last_ch = out_ch
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        xyz1: torch.Tensor,
        xyz2: torch.Tensor,
        features1: torch.Tensor | None,
        features2: torch.Tensor,
    ) -> torch.Tensor:
        """Interpolate features2 [B, C2, S] at xyz2 [B, S, 3] onto xyz1 [B, N, 3]."""
        k_interp = min(3, xyz2.shape[1])
        dists = torch.cdist(xyz1.float(), xyz2.float(), p=2.0)  # [B, N, S]
        top_dists, top_idx = torch.topk(dists, k=k_interp, dim=-1, largest=False, sorted=True)
        inv_dist = 1.0 / torch.clamp(top_dists, min=1e-8)
        weights = inv_dist / torch.sum(inv_dist, dim=-1, keepdim=True)  # [B, N, k_interp]

        feats2_t = features2.transpose(1, 2).contiguous()  # [B, S, C2]
        gathered = index_points(feats2_t, top_idx)  # [B, N, k_interp, C2]
        interpolated = torch.sum(gathered * weights.unsqueeze(-1), dim=2).transpose(1, 2)

        fused = (
            torch.cat([interpolated, features1], dim=1) if features1 is not None else interpolated
        )
        out: torch.Tensor = self.mlp(fused)
        return out


class PointNetPPBackbone(nn.Module):
    """Compact PointNet++ encoder-decoder backbone for classification, pose, and landmarks."""

    def __init__(
        self,
        *,
        in_channels: int = 8,
        emb_dim: int = 128,
        sa1_points: int = 128,
        sa2_points: int = 32,
        k: int = 16,
    ) -> None:
        super().__init__()
        if in_channels < 3:
            raise ValueError("PointNetPPBackbone requires at least 3 xyz input channels.")
        self.in_channels = in_channels
        self.emb_dim = emb_dim

        # sa1 receives 3 relative xyz + (in_channels - 3) point features = in_channels channels.
        self.sa1 = SetAbstraction(npoint=sa1_points, k=k, in_channel=in_channels, mlp=[64, 64])
        self.sa2 = SetAbstraction(npoint=sa2_points, k=k, in_channel=64 + 3, mlp=[96, emb_dim])
        self.fp2 = FeaturePropagation(in_channel=emb_dim + 64, mlp=[96, 64])
        self.fp1 = FeaturePropagation(in_channel=64 + in_channels, mlp=[emb_dim, emb_dim])

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """points: [B, N, C] -> (global_embedding [B, emb_dim], point_features [B, emb_dim, N])."""
        xyz = points[:, :, :3].contiguous()
        full_feats = points.transpose(1, 2).contiguous()  # [B, C, N]
        extra_feats = full_feats[:, 3:, :] if self.in_channels > 3 else None

        l1_xyz, l1_feats = self.sa1(xyz, extra_feats)
        l2_xyz, l2_feats = self.sa2(l1_xyz, l1_feats)

        global_embedding = torch.max(l2_feats, dim=2).values  # [B, emb_dim]
        up_l1 = self.fp2(l1_xyz, l2_xyz, l1_feats, l2_feats)
        point_features = self.fp1(xyz, l1_xyz, full_feats, up_l1)
        return global_embedding, point_features

"""Sparse-aware 3D voxel U-Net backbone and sparse COO tensor interoperability."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from meshcore.features import VoxelGridFeature


def voxel_grid_to_sparse_tensor(
    voxel: VoxelGridFeature,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Convert a meshcore VoxelGridFeature into a torch.sparse_coo_tensor [R, R, R]."""
    r = int(voxel.resolution)
    if voxel.coords.shape[0] == 0:
        empty_idx = torch.zeros((3, 0), dtype=torch.long, device=device)
        empty_val = torch.zeros((0,), dtype=torch.float32, device=device)
        return torch.sparse_coo_tensor(empty_idx, empty_val, size=(r, r, r), device=device)

    indices = torch.from_numpy(voxel.coords.T.copy()).to(dtype=torch.long, device=device)
    values = torch.from_numpy(voxel.values.copy()).to(dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, size=(r, r, r), device=device).coalesce()


class SparseVoxelConvBackbone(nn.Module):
    """Sparse-voxel scatter U-Net with continuous trilinear devoxelization."""

    def __init__(
        self,
        *,
        in_channels: int = 8,
        emb_dim: int = 128,
        grid_size: int = 24,
    ) -> None:
        super().__init__()
        if grid_size < 8:
            raise ValueError("grid_size must be >= 8.")
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        self.grid_size = grid_size

        # +1 binary active-voxel occupancy channel marks non-empty sparse cells cleanly.
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels + 1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.GELU(),
        )
        self.enc3 = nn.Sequential(
            nn.Conv3d(64, emb_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(emb_dim),
            nn.GELU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv3d(emb_dim + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv3d(64 + 32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.GELU(),
        )
        self.point_lift = nn.Conv1d(in_channels, 64, kernel_size=1, bias=False)
        self.point_fuse = nn.Sequential(
            nn.Conv1d(128, emb_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dim),
            nn.GELU(),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def _voxelize(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter active point features into [B, C+1, R, R, R] ([D=Z, H=Y, W=X])."""
        batch_size, n_pts, channels = points.shape
        r = self.grid_size
        n_vox = r * r * r

        xyz = torch.clamp(points[:, :, :3], min=-1.0, max=1.0)
        coords = torch.clamp(
            torch.round((xyz + 1.0) * 0.5 * float(r - 1)).long(),
            min=0,
            max=r - 1,
        )
        ix, iy, iz = coords[:, :, 0], coords[:, :, 1], coords[:, :, 2]
        flat_idx = ((iz * r) + iy) * r + ix  # [B, N]

        vol_sum = torch.zeros(
            (batch_size, channels, n_vox), dtype=points.dtype, device=points.device
        )
        vol_cnt = torch.zeros((batch_size, 1, n_vox), dtype=points.dtype, device=points.device)

        pts_t = points.transpose(1, 2).contiguous()  # [B, C, N]
        ones = torch.ones((batch_size, 1, n_pts), dtype=points.dtype, device=points.device)
        vol_sum.scatter_add_(2, flat_idx.unsqueeze(1).expand(-1, channels, -1), pts_t)
        vol_cnt.scatter_add_(2, flat_idx.unsqueeze(1), ones)

        occ = (vol_cnt > 0).to(dtype=points.dtype)
        vol_mean = vol_sum / torch.clamp(vol_cnt, min=1.0)
        vox_grid = torch.cat([vol_mean, occ], dim=1).view(batch_size, channels + 1, r, r, r)
        return vox_grid, xyz

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """points: [B, N, C] -> (global_embedding [B, emb_dim], point_features [B, emb_dim, N])."""
        batch_size, n_pts, _ = points.shape
        vox, xyz = self._voxelize(points)

        e1: torch.Tensor = self.enc1(vox)  # [B, 32, R, R, R]
        e2: torch.Tensor = self.enc2(e1)  # [B, 64, R/2, R/2, R/2]
        e3: torch.Tensor = self.enc3(e2)  # [B, emb_dim, R/4, R/4, R/4]

        pooled_max = torch.amax(e3, dim=(2, 3, 4))
        pooled_mean = torch.mean(e3, dim=(2, 3, 4))
        global_embedding: torch.Tensor = self.global_proj(
            torch.cat([pooled_max, pooled_mean], dim=1)
        )

        up2 = F.interpolate(e3, size=e2.shape[2:], mode="trilinear", align_corners=True)
        d2: torch.Tensor = self.dec2(torch.cat([up2, e2], dim=1))
        up1 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=True)
        d1: torch.Tensor = self.dec1(torch.cat([up1, e1], dim=1))  # [B, 64, R, R, R]

        sample_coords = xyz.view(batch_size, 1, 1, n_pts, 3)
        sampled = F.grid_sample(
            d1,
            sample_coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).view(batch_size, 64, n_pts)
        lifted: torch.Tensor = self.point_lift(points.transpose(1, 2).contiguous())
        point_features: torch.Tensor = self.point_fuse(torch.cat([sampled, lifted], dim=1))
        return global_embedding, point_features

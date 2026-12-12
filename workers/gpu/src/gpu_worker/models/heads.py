"""Baseline neural heads for classification, pose/orientation, and landmarks (P2-16..P2-18)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from gpu_worker.models.dgcnn import DGCNNBackbone
from gpu_worker.models.point_transformer import PointTransformerBackbone
from gpu_worker.models.pointnet2 import PointNetPPBackbone
from gpu_worker.models.sparse_conv import SparseVoxelConvBackbone
from meshcore.intelligence import (
    ASSET_CLASSES,
    AXIS_DIRECTIONS,
    HUMANOID_LANDMARK_IDS,
    POSE_CLASSES,
)

ArchitectureName = Literal["pointnet2", "dgcnn", "point_transformer", "sparse_conv"]
ALL_ARCHITECTURES: tuple[ArchitectureName, ...] = (
    "pointnet2",
    "dgcnn",
    "point_transformer",
    "sparse_conv",
)


def build_backbone(
    architecture: ArchitectureName,
    *,
    in_channels: int = 8,
    emb_dim: int = 128,
) -> PointNetPPBackbone | DGCNNBackbone | PointTransformerBackbone | SparseVoxelConvBackbone:
    """Instantiate a supported geometric backbone by name."""
    if architecture == "pointnet2":
        return PointNetPPBackbone(in_channels=in_channels, emb_dim=emb_dim)
    if architecture == "dgcnn":
        return DGCNNBackbone(in_channels=in_channels, emb_dim=emb_dim)
    if architecture == "point_transformer":
        return PointTransformerBackbone(in_channels=in_channels, emb_dim=emb_dim)
    if architecture == "sparse_conv":
        return SparseVoxelConvBackbone(in_channels=in_channels, emb_dim=emb_dim)
    raise ValueError(f"Unsupported architecture: {architecture!r}")


class MeshClassifierModel(nn.Module):
    """8-class mesh classifier with post-hoc temperature scaling buffer (P2-16)."""

    def __init__(
        self,
        *,
        architecture: ArchitectureName = "pointnet2",
        in_channels: int = 8,
        emb_dim: int = 128,
        num_classes: int = len(ASSET_CLASSES),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.backbone = build_backbone(architecture, in_channels=in_channels, emb_dim=emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
        self.temperature: torch.Tensor
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def set_temperature(self, value: float) -> None:
        with torch.no_grad():
            self.temperature.fill_(max(float(value), 1e-3))

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, C], global_embedding [B, emb_dim])."""
        embedding, _ = self.backbone(points)
        logits: torch.Tensor = self.head(embedding)
        return logits, embedding

    def predict_calibrated(
        self,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (calibrated_probs [B, C], logits [B, C], embedding [B, emb_dim])."""
        logits, embedding = self.forward(points)
        temp = torch.clamp(self.temperature.to(dtype=logits.dtype), min=1e-3)
        probs = F.softmax(logits / temp, dim=-1)
        return probs, logits, embedding


class PoseOrientationModel(nn.Module):
    """Multi-head predictor for humanoid pose (T/A/other), up-axis, and facing (P2-17)."""

    def __init__(
        self,
        *,
        architecture: ArchitectureName = "pointnet2",
        in_channels: int = 8,
        emb_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.backbone = build_backbone(architecture, in_channels=in_channels, emb_dim=emb_dim)
        self.trunk = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.pose_head = nn.Linear(128, len(POSE_CLASSES))
        self.up_axis_head = nn.Linear(128, len(AXIS_DIRECTIONS))
        self.facing_head = nn.Linear(128, len(AXIS_DIRECTIONS))

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pose_logits [B, 3], up_axis_logits [B, 6], facing_logits [B, 6])."""
        embedding, _ = self.backbone(points)
        shared = self.trunk(embedding)
        return (
            self.pose_head(shared),
            self.up_axis_head(shared),
            self.facing_head(shared),
        )


class LandmarkDetectorV0(nn.Module):
    """Surface-anchored 22-landmark humanoid detector with per-landmark confidence (P2-18)."""

    def __init__(
        self,
        *,
        architecture: ArchitectureName = "pointnet2",
        in_channels: int = 8,
        emb_dim: int = 128,
        num_landmarks: int = len(HUMANOID_LANDMARK_IDS),
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.num_landmarks = num_landmarks
        self.backbone = build_backbone(architecture, in_channels=in_channels, emb_dim=emb_dim)
        self.point_fuse = nn.Sequential(
            nn.Conv1d(emb_dim * 2, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.attn_head = nn.Conv1d(128, num_landmarks, kernel_size=1)
        self.offset_head = nn.Sequential(
            nn.Linear(emb_dim + 3, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_landmarks),
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pred_xyz_norm [B, L, 3], confidence [B, L])."""
        xyz = points[:, :, :3]  # [B, N, 3]
        embedding, point_features = self.backbone(points)  # [B, E], [B, E, N]
        n_pts = xyz.shape[1]

        global_expanded = embedding.unsqueeze(-1).expand(-1, -1, n_pts)
        fused = self.point_fuse(torch.cat([point_features, global_expanded], dim=1))  # [B, 128, N]
        attn_logits = self.attn_head(fused)  # [B, L, N]
        attn_weights = F.softmax(attn_logits, dim=-1)  # [B, L, N]

        anchor_xyz = torch.bmm(attn_weights, xyz)  # [B, L, 3]
        emb_for_landmarks = embedding.unsqueeze(1).expand(-1, self.num_landmarks, -1)
        delta_xyz = 0.15 * torch.tanh(
            self.offset_head(torch.cat([emb_for_landmarks, anchor_xyz], dim=-1))
        )
        pred_xyz = anchor_xyz + delta_xyz
        confidence = torch.sigmoid(self.conf_head(embedding))
        return pred_xyz, confidence

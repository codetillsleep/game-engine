"""Template-conditioned H-Core joint predictors: Offset Voting & Transformer Decoder (P3-07)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from gpu_worker.models.heads import ArchitectureName, build_backbone
from meshcore.features.transforms import apply_affine_points, compute_unit_bbox_transform
from rigcore.schema import BoneRecord, Rig, RigProvenance, SkinBindingRef
from rigcore.templates.humanoid import H_CORE_TEMPLATE

NUM_HCORE_JOINTS = 24


@dataclass(frozen=True)
class JointPredictionOutput:
    """Structured prediction container with diagnostic auxiliary tensors."""

    pred_heads: torch.Tensor
    pred_tails: torch.Tensor
    conf_logits: torch.Tensor
    aux: dict[str, torch.Tensor]


def _build_hcore_template_tensors() -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return normalized H-Core rest heads/tails [24,3], template features [24,12], and parents."""
    heads_world = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails_world = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    all_pts = np.vstack([heads_world, tails_world])
    tf = compute_unit_bbox_transform(all_pts)

    heads_norm = apply_affine_points(heads_world, tf.forward_transform).astype(np.float32)
    tails_norm = apply_affine_points(tails_world, tf.forward_transform).astype(np.float32)
    bone_vecs = tails_norm - heads_norm

    side_onehot = np.zeros((NUM_HCORE_JOINTS, 3), dtype=np.float32)
    name_to_idx = {spec.name: idx for idx, spec in enumerate(H_CORE_TEMPLATE.specs)}
    parent_idx = np.full((NUM_HCORE_JOINTS,), -1, dtype=np.int64)
    for idx, spec in enumerate(H_CORE_TEMPLATE.specs):
        if spec.side == "C":
            side_onehot[idx, 0] = 1.0
        elif spec.side == "L":
            side_onehot[idx, 1] = 1.0
        else:
            side_onehot[idx, 2] = 1.0
        if spec.parent is not None:
            parent_idx[idx] = name_to_idx[spec.parent]

    features = np.concatenate([heads_norm, tails_norm, bone_vecs, side_onehot], axis=1)
    return (
        torch.from_numpy(heads_norm),
        torch.from_numpy(tails_norm),
        torch.from_numpy(features),
        torch.from_numpy(parent_idx),
    )


def _mean_shift_cluster(
    votes: torch.Tensor,
    weights: torch.Tensor,
    *,
    bandwidth: float,
    num_iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted Gaussian mean-shift refinement over surface point votes [B, N, J, 3]."""
    w_sum = torch.sum(weights, dim=1, keepdim=True) + 1e-6  # [B, 1, J]
    w_norm = weights / w_sum  # [B, N, J]
    center = torch.sum(w_norm.unsqueeze(-1) * votes, dim=1)  # [B, J, 3]

    inv_two_bw2 = 1.0 / max(2.0 * bandwidth * bandwidth, 1e-6)
    for _ in range(max(num_iters, 0)):
        diff = votes - center.unsqueeze(1)  # [B, N, J, 3]
        sq_dist = torch.sum(diff * diff, dim=-1)  # [B, N, J]
        kernel = w_norm * torch.exp(-torch.clamp(sq_dist * inv_two_bw2, max=40.0))
        k_sum = torch.sum(kernel, dim=1, keepdim=True) + 1e-6
        center = torch.sum((kernel / k_sum).unsqueeze(-1) * votes, dim=1)

    diff_final = votes - center.unsqueeze(1)
    var = torch.sum(w_norm * torch.sum(diff_final * diff_final, dim=-1), dim=1)  # [B, J]
    dispersion = torch.sqrt(torch.clamp(var, min=1e-8))
    return center, dispersion


class OffsetVotingJointNet(nn.Module):
    """P3-07(a): Template-conditioned per-point 3D offset voting with mean-shift clustering."""

    template_heads: torch.Tensor
    template_tails: torch.Tensor
    template_features: torch.Tensor
    parent_indices: torch.Tensor

    def __init__(
        self,
        *,
        backbone: ArchitectureName = "pointnet2",
        in_channels: int = 8,
        emb_dim: int = 128,
        hidden_dim: int = 128,
        pair_dim: int = 64,
        num_cluster_iters: int = 2,
        cluster_bandwidth: float = 0.22,
    ) -> None:
        super().__init__()
        self.architecture = backbone
        self.num_joints = NUM_HCORE_JOINTS
        self.num_cluster_iters = num_cluster_iters
        self.cluster_bandwidth = cluster_bandwidth

        t_heads, t_tails, t_feats, parent_idx = _build_hcore_template_tensors()
        self.register_buffer("template_heads", t_heads)
        self.register_buffer("template_tails", t_tails)
        self.register_buffer("template_features", t_feats)
        self.register_buffer("parent_indices", parent_idx)

        self.backbone = build_backbone(backbone, in_channels=in_channels, emb_dim=emb_dim)
        self.point_fuse = nn.Sequential(
            nn.Linear(emb_dim * 2 + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pair_dim),
        )
        self.template_mlp = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pair_dim),
        )
        self.joint_embed = nn.Embedding(NUM_HCORE_JOINTS, pair_dim)
        # Predict (head_offset[3], tail_offset[3], vote_weight_logit[1]) per (point, joint).
        self.vote_head = nn.Sequential(
            nn.GELU(),
            nn.Linear(pair_dim, pair_dim),
            nn.GELU(),
            nn.Linear(pair_dim, 7),
        )
        # Predict per-joint confidence from clustered geometry + vote dispersion + global context.
        self.conf_head = nn.Sequential(
            nn.Linear(emb_dim + pair_dim + 8, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward_with_diagnostics(self, points: torch.Tensor) -> JointPredictionOutput:
        """points: [B, N, 8] -> clustered pred_heads/pred_tails [B,24,3], conf_logits [B,24]."""
        bsz, n_pts, _ = points.shape
        xyz = points[:, :, :3].contiguous()
        global_emb, point_feats = self.backbone(points)  # [B, E], [B, E, N]

        global_rep = global_emb.unsqueeze(1).expand(-1, n_pts, -1)
        pt_in = torch.cat([point_feats.transpose(1, 2), global_rep, xyz], dim=-1)
        pt_proj: torch.Tensor = self.point_fuse(pt_in)  # [B, N, pair_dim]

        joint_ids = torch.arange(self.num_joints, device=points.device, dtype=torch.long)
        tmpl_cond: torch.Tensor = self.template_mlp(self.template_features) + self.joint_embed(
            joint_ids
        )  # [24, pair_dim]

        pair_feats = pt_proj.unsqueeze(2) + tmpl_cond.unsqueeze(0).unsqueeze(0)  # [B, N, J, D]
        vote_raw: torch.Tensor = self.vote_head(pair_feats)  # [B, N, J, 7]

        head_offsets = vote_raw[:, :, :, 0:3]
        tail_offsets = vote_raw[:, :, :, 3:6]
        vote_weights = F.softmax(vote_raw[:, :, :, 6], dim=1)  # [B, N, J]

        head_votes = xyz.unsqueeze(2) + head_offsets
        tail_votes = xyz.unsqueeze(2) + tail_offsets

        pred_heads, head_disp = _mean_shift_cluster(
            head_votes,
            vote_weights,
            bandwidth=self.cluster_bandwidth,
            num_iters=self.num_cluster_iters,
        )
        pred_tails, tail_disp = _mean_shift_cluster(
            tail_votes,
            vote_weights,
            bandwidth=self.cluster_bandwidth,
            num_iters=self.num_cluster_iters,
        )

        conf_in = torch.cat(
            [
                global_emb.unsqueeze(1).expand(bsz, self.num_joints, -1),
                tmpl_cond.unsqueeze(0).expand(bsz, -1, -1),
                pred_heads,
                pred_tails,
                head_disp.unsqueeze(-1),
                tail_disp.unsqueeze(-1),
            ],
            dim=-1,
        )
        conf_logits: torch.Tensor = self.conf_head(conf_in).squeeze(-1)  # [B, 24]
        return JointPredictionOutput(
            pred_heads=pred_heads,
            pred_tails=pred_tails,
            conf_logits=conf_logits,
            aux={
                "vote_dispersion": 0.5 * (head_disp + tail_disp),
                "vote_weights": vote_weights,
            },
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pred_heads [B, 24, 3], pred_tails [B, 24, 3], conf_logits [B, 24])."""
        out = self.forward_with_diagnostics(points)
        return out.pred_heads, out.pred_tails, out.conf_logits


class TransformerJointDecoderNet(nn.Module):
    """P3-07(b): Template-conditioned Transformer decoder with 24 H-Core joint tokens."""

    template_heads: torch.Tensor
    template_tails: torch.Tensor
    template_features: torch.Tensor
    parent_indices: torch.Tensor

    def __init__(
        self,
        *,
        backbone: ArchitectureName = "pointnet2",
        in_channels: int = 8,
        emb_dim: int = 128,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.architecture = backbone
        self.num_joints = NUM_HCORE_JOINTS
        self.d_model = d_model

        t_heads, t_tails, t_feats, parent_idx = _build_hcore_template_tensors()
        self.register_buffer("template_heads", t_heads)
        self.register_buffer("template_tails", t_tails)
        self.register_buffer("template_features", t_feats)
        self.register_buffer("parent_indices", parent_idx)

        self.backbone = build_backbone(backbone, in_channels=in_channels, emb_dim=emb_dim)
        self.memory_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.template_mlp = nn.Sequential(
            nn.Linear(12, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.global_to_query = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.joint_queries = nn.Parameter(torch.randn(1, NUM_HCORE_JOINTS, d_model) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.head_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self.tail_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self.conf_head = nn.Sequential(
            nn.Linear(d_model + emb_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward_with_diagnostics(self, points: torch.Tensor) -> JointPredictionOutput:
        """points: [B, N, 8] -> template-residual pred_heads/pred_tails [B,24,3] & conf_logits."""
        bsz = points.shape[0]
        xyz = points[:, :, :3].contiguous()
        global_emb, point_feats = self.backbone(points)  # [B, E], [B, E, N]

        memory: torch.Tensor = self.memory_proj(point_feats.transpose(1, 2)) + self.pos_mlp(xyz)
        tmpl_emb: torch.Tensor = self.template_mlp(self.template_features).unsqueeze(0)
        global_q: torch.Tensor = self.global_to_query(global_emb).unsqueeze(1)
        queries = self.joint_queries.expand(bsz, -1, -1) + tmpl_emb + global_q  # [B, 24, D]

        decoded: torch.Tensor = self.decoder(tgt=queries, memory=memory)  # [B, 24, D]
        pred_heads: torch.Tensor = self.template_heads.unsqueeze(0) + self.head_mlp(decoded)
        pred_tails: torch.Tensor = self.template_tails.unsqueeze(0) + self.tail_mlp(decoded)

        conf_in = torch.cat(
            [decoded, global_emb.unsqueeze(1).expand(bsz, self.num_joints, -1)],
            dim=-1,
        )
        conf_logits: torch.Tensor = self.conf_head(conf_in).squeeze(-1)
        return JointPredictionOutput(
            pred_heads=pred_heads,
            pred_tails=pred_tails,
            conf_logits=conf_logits,
            aux={"decoded_tokens": decoded},
        )

    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pred_heads [B, 24, 3], pred_tails [B, 24, 3], conf_logits [B, 24])."""
        out = self.forward_with_diagnostics(points)
        return out.pred_heads, out.pred_tails, out.conf_logits


def _ensure_min_bone_len(
    head: tuple[float, float, float],
    tail: tuple[float, float, float],
    *,
    min_len: float,
    fallback_vec: tuple[float, float, float],
) -> tuple[float, float, float]:
    dist = math.dist(head, tail)
    if dist >= min_len:
        return tail
    dx, dy, dz = tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]
    norm = math.hypot(dx, dy, dz)
    if norm <= 1e-8:
        fdx, fdy, fdz = fallback_vec
        fnorm = math.hypot(fdx, fdy, fdz)
        if fnorm <= 1e-8:
            ux, uy, uz = 0.0, 1.0, 0.0
        else:
            ux, uy, uz = fdx / fnorm, fdy / fnorm, fdz / fnorm
    else:
        ux, uy, uz = dx / norm, dy / norm, dz / norm
    return (head[0] + ux * min_len, head[1] + uy * min_len, head[2] + uz * min_len)


def predictions_to_hcore_rig(
    pred_heads_norm: NDArray[np.floating[Any]] | torch.Tensor,
    pred_tails_norm: NDArray[np.floating[Any]] | torch.Tensor,
    conf_probs: NDArray[np.floating[Any]] | torch.Tensor,
    inverse_transform: NDArray[np.float64],
    *,
    model_name: str,
    model_version: str = "1.0.0",
    input_sha256: str = "",
    min_bone_len: float = 0.004,
) -> Rig:
    """Convert normalized [24, 3] head/tail predictions + calibrated confidences into a Rig."""
    if isinstance(pred_heads_norm, torch.Tensor):
        h_norm = pred_heads_norm.detach().cpu().numpy().astype(np.float64)
    else:
        h_norm = np.asarray(pred_heads_norm, dtype=np.float64)

    if isinstance(pred_tails_norm, torch.Tensor):
        t_norm = pred_tails_norm.detach().cpu().numpy().astype(np.float64)
    else:
        t_norm = np.asarray(pred_tails_norm, dtype=np.float64)

    if isinstance(conf_probs, torch.Tensor):
        c_arr = conf_probs.detach().cpu().numpy().astype(np.float64)
    else:
        c_arr = np.asarray(conf_probs, dtype=np.float64)

    if h_norm.shape != (NUM_HCORE_JOINTS, 3) or t_norm.shape != (NUM_HCORE_JOINTS, 3):
        raise ValueError("pred_heads_norm and pred_tails_norm must have shape [24, 3].")
    if c_arr.shape != (NUM_HCORE_JOINTS,):
        raise ValueError("conf_probs must have shape [24].")

    heads_world = apply_affine_points(h_norm, inverse_transform)
    tails_world = apply_affine_points(t_norm, inverse_transform)

    bones: list[BoneRecord] = []
    for idx, spec in enumerate(H_CORE_TEMPLATE.specs):
        h_pt = (
            float(heads_world[idx, 0]),
            float(heads_world[idx, 1]),
            float(heads_world[idx, 2]),
        )
        raw_t = (
            float(tails_world[idx, 0]),
            float(tails_world[idx, 1]),
            float(tails_world[idx, 2]),
        )
        fallback = (
            spec.default_tail[0] - spec.default_head[0],
            spec.default_tail[1] - spec.default_head[1],
            spec.default_tail[2] - spec.default_head[2],
        )
        t_pt = _ensure_min_bone_len(h_pt, raw_t, min_len=min_bone_len, fallback_vec=fallback)
        conf_val = float(np.clip(c_arr[idx], 0.0, 1.0))
        bones.append(
            BoneRecord(
                id=idx,
                name=spec.name,
                parent=spec.parent,
                head=h_pt,
                tail=t_pt,
                roll_deg=0.0,
                confidence=conf_val,
            )
        )

    return Rig(
        template="H-Core",
        bones=bones,
        skin=SkinBindingRef(max_influences=8, file="weights.npz"),
        provenance=RigProvenance(
            model=model_name,
            model_version=model_version,
            input_sha256=input_sha256,
        ),
    )

"""Mesh-graph GNN with bone-token cross-attention for learned skin weights (P3-12)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_vertex_bone_geometry(
    verts_norm: torch.Tensor,
    bone_heads: torch.Tensor,
    bone_tails: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [V, J] segment distances and [V, J, 6] geometric relation features."""
    seg_vec = bone_tails - bone_heads  # [J, 3]
    seg_len_sq = torch.clamp(torch.sum(seg_vec * seg_vec, dim=-1), min=1e-8)  # [J]

    rel = verts_norm.unsqueeze(1) - bone_heads.unsqueeze(0)  # [V, J, 3]
    proj_t = torch.clamp(
        torch.sum(rel * seg_vec.unsqueeze(0), dim=-1) / seg_len_sq.unsqueeze(0),
        min=0.0,
        max=1.0,
    )  # [V, J]
    closest = bone_heads.unsqueeze(0) + proj_t.unsqueeze(-1) * seg_vec.unsqueeze(0)  # [V, J, 3]
    delta = verts_norm.unsqueeze(1) - closest  # [V, J, 3]
    dists = torch.sqrt(torch.sum(delta * delta, dim=-1) + 1e-8)  # [V, J]
    proximity = torch.exp(-dists / 0.15)
    geom_rel = torch.cat(
        [dists.unsqueeze(-1), proximity.unsqueeze(-1), proj_t.unsqueeze(-1), delta],
        dim=-1,
    )
    return dists, geom_rel


def _build_bone_tokens_input(
    bone_heads: torch.Tensor,
    bone_tails: torch.Tensor,
    bone_parents: torch.Tensor,
) -> torch.Tensor:
    """Build [J, 13] structural descriptors (head, tail, unit_dir, length, parent_dir)."""
    vecs = bone_tails - bone_heads
    lens = torch.norm(vecs, dim=-1, keepdim=True)
    unit_dirs = vecs / torch.clamp(lens, min=1e-6)

    safe_parents = torch.where(
        bone_parents >= 0,
        bone_parents,
        torch.zeros_like(bone_parents),
    )
    parent_dirs = unit_dirs[safe_parents]
    has_parent = (bone_parents >= 0).unsqueeze(-1).to(dtype=unit_dirs.dtype)
    parent_dirs = torch.where(has_parent > 0.5, parent_dirs, unit_dirs)
    return torch.cat([bone_heads, bone_tails, unit_dirs, lens, parent_dirs], dim=-1)


class MeshEdgeConvLayer(nn.Module):
    """Residual edge-conditioned message passing block over directed mesh+kNN graph edges."""

    def __init__(self, hidden_dim: int, edge_in_dim: int = 5) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        """h: [V, D], edge_index: [2, E], edge_features: [E, 5] -> updated [V, D]."""
        n_verts = int(h.shape[0])
        if edge_index.numel() == 0:
            return h

        src = edge_index[0]
        dst = edge_index[1]
        msg_in = torch.cat([h[dst], h[src] - h[dst], edge_features], dim=-1)
        msgs: torch.Tensor = self.msg_mlp(msg_in)

        agg = torch.zeros((n_verts, h.shape[1]), device=h.device, dtype=msgs.dtype)
        agg.index_add_(0, dst, msgs)
        deg = torch.zeros((n_verts, 1), device=h.device, dtype=msgs.dtype)
        ones = torch.ones((dst.shape[0], 1), device=h.device, dtype=msgs.dtype)
        deg.index_add_(0, dst, ones)
        mean_msg = agg / torch.clamp(deg, min=1.0)

        upd: torch.Tensor = self.upd_mlp(torch.cat([h, mean_msg], dim=-1))
        out: torch.Tensor = self.norm(h + upd)
        return out


class MeshGraphSkinWeightNet(nn.Module):
    """Mesh-graph GNN with bone-token cross-attention and pairwise geometric bias (P3-12)."""

    def __init__(
        self,
        *,
        node_in_dim: int = 9,
        edge_in_dim: int = 5,
        num_bones: int = 24,
        d_model: int = 96,
        num_gnn_layers: int = 3,
        nhead: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_bones = num_bones
        self.d_model = d_model

        self.node_proj = nn.Sequential(
            nn.Linear(node_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.gnn_layers = nn.ModuleList(
            [MeshEdgeConvLayer(d_model, edge_in_dim=edge_in_dim) for _ in range(num_gnn_layers)]
        )

        self.bone_proj = nn.Sequential(
            nn.Linear(13, d_model),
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
        self.bone_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d_model)

        self.vertex_key = nn.Linear(d_model, d_model)
        self.bone_key = nn.Linear(d_model, d_model)
        self.pair_mlp = nn.Sequential(
            nn.Linear(6, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        bone_heads: torch.Tensor,
        bone_tails: torch.Tensor,
        bone_parents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict dense simplex skin weights [V, J] and raw logits [V, J]."""
        h: torch.Tensor = self.node_proj(node_features)
        for layer in self.gnn_layers:
            h = layer(h, edge_index, edge_features)

        n_bones = int(bone_heads.shape[0])
        bone_raw = _build_bone_tokens_input(bone_heads, bone_tails, bone_parents)
        bone_proj = self.bone_proj(bone_raw).unsqueeze(0)
        bone_tok: torch.Tensor = bone_proj + self.bone_embed[:, :n_bones]
        bone_ctx: torch.Tensor = self.bone_encoder(bone_tok)  # [1, J, D]

        dists, geom_rel = compute_vertex_bone_geometry(
            node_features[:, :3],
            bone_heads,
            bone_tails,
        )
        attn_bias = (-4.0 * dists).unsqueeze(0).expand(self.cross_attn.num_heads, -1, -1)
        attn_out, _ = self.cross_attn(
            query=h.unsqueeze(0),
            key=bone_ctx,
            value=bone_ctx,
            attn_mask=attn_bias,
            need_weights=False,
        )
        v_ctx: torch.Tensor = self.cross_norm(h + attn_out.squeeze(0))  # [V, D]

        q_v: torch.Tensor = self.vertex_key(v_ctx)  # [V, D]
        k_b: torch.Tensor = self.bone_key(bone_ctx.squeeze(0))  # [J, D]
        attn_logits = (q_v @ k_b.t()) / math.sqrt(float(self.d_model))
        geom_logits: torch.Tensor = self.pair_mlp(geom_rel).squeeze(-1)  # [V, J]
        logits = (attn_logits + geom_logits).float()
        weights = F.softmax(logits, dim=-1)
        return weights, logits


class PointMLPSkinBaseline(nn.Module):
    """Point-only learned skin weight baseline (no mesh graph or bone cross-attention, P3-16)."""

    def __init__(
        self,
        *,
        node_in_dim: int = 9,
        num_bones: int = 24,
        d_model: int = 64,
    ) -> None:
        super().__init__()
        self.num_bones = num_bones
        self.point_mlp = nn.Sequential(
            nn.Linear(node_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.bone_mlp = nn.Sequential(
            nn.Linear(13, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.bone_embed = nn.Parameter(torch.randn(num_bones, d_model) * 0.02)
        self.pair_head = nn.Sequential(
            nn.Linear(d_model * 2 + 6, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        bone_heads: torch.Tensor,
        bone_tails: torch.Tensor,
        bone_parents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict dense skin weights [V, J] from point and pairwise distances only."""
        del edge_index, edge_features  # intentionally unused in point-only baseline
        v_emb: torch.Tensor = self.point_mlp(node_features)  # [V, D]
        bone_raw = _build_bone_tokens_input(bone_heads, bone_tails, bone_parents)
        b_emb: torch.Tensor = self.bone_mlp(bone_raw) + self.bone_embed[: bone_heads.shape[0]]

        _, geom_rel = compute_vertex_bone_geometry(node_features[:, :3], bone_heads, bone_tails)
        n_verts = int(v_emb.shape[0])
        n_bones = int(b_emb.shape[0])
        pair_in = torch.cat(
            [
                v_emb.unsqueeze(1).expand(n_verts, n_bones, -1),
                b_emb.unsqueeze(0).expand(n_verts, n_bones, -1),
                geom_rel,
            ],
            dim=-1,
        )
        logits = self.pair_head(pair_in).squeeze(-1).float()
        weights = F.softmax(logits, dim=-1)
        return weights, logits

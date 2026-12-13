"""Multi-term deformation-aware loss for skin weight training (P3-13)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from rigcore.templates.humanoid import H_CORE_TEMPLATE


def _topological_order(bone_parents: list[int]) -> list[int]:
    children: dict[int, list[int]] = {}
    for idx, p_idx in enumerate(bone_parents):
        children.setdefault(p_idx, []).append(idx)
    order: list[int] = []
    queue = list(children.get(-1, []))
    while queue:
        curr = queue.pop(0)
        order.append(curr)
        queue.extend(children.get(curr, []))
    return order


def _euler_xyz_batch(pose_rad: torch.Tensor) -> torch.Tensor:
    """Convert [P, J, 3] XYZ Euler radians into [P, J, 3, 3] rotation matrices (R_z R_y R_x)."""
    rx = pose_rad[..., 0]
    ry = pose_rad[..., 1]
    rz = pose_rad[..., 2]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def differentiable_lbs_torch(
    vertices: torch.Tensor,
    bone_heads: torch.Tensor,
    bone_parents: torch.Tensor,
    weights: torch.Tensor,
    pose_euler_rad: torch.Tensor,
) -> torch.Tensor:
    """Differentiable hierarchical FK + Linear Blend Skinning -> posed vertices [P, V, 3]."""
    verts = vertices.float()
    heads = bone_heads.float()
    w = weights.float()
    poses = pose_euler_rad.float()

    n_poses, n_bones, _ = poses.shape
    local_rots = _euler_xyz_batch(poses)  # [P, J, 3, 3]
    parent_list = [int(p) for p in bone_parents.tolist()]
    order = _topological_order(parent_list)

    world_rots: list[torch.Tensor | None] = [None] * n_bones
    world_pos: list[torch.Tensor | None] = [None] * n_bones

    for bid in order:
        p_id = parent_list[bid]
        r_loc = local_rots[:, bid]  # [P, 3, 3]
        if p_id < 0:
            world_rots[bid] = r_loc
            world_pos[bid] = heads[bid].unsqueeze(0).expand(n_poses, -1)
        else:
            p_rot = world_rots[p_id]
            p_pos = world_pos[p_id]
            if p_rot is None or p_pos is None:
                raise RuntimeError(f"Parent {p_id} must precede child {bid} topologically.")
            offset = (heads[bid] - heads[p_id]).view(1, 3, 1).expand(n_poses, 3, 1)
            world_rots[bid] = torch.bmm(p_rot, r_loc)
            world_pos[bid] = p_pos + torch.bmm(p_rot, offset).squeeze(-1)

    w_rot = torch.stack([r for r in world_rots if r is not None], dim=1)  # [P, J, 3, 3]
    w_pos = torch.stack([t for t in world_pos if t is not None], dim=1)  # [P, J, 3]

    # skin_trans[p, j] = w_pos[p, j] - w_rot[p, j] @ heads[j]
    shifted = torch.einsum("pjab,jb->pja", w_rot, heads)
    skin_trans = w_pos - shifted  # [P, J, 3]

    # Deformed vertex p, v = sum_j w[v, j] * (w_rot[p, j] @ verts[v] + skin_trans[p, j])
    rot_part = torch.einsum("vj,pjab,vb->pva", w, w_rot, verts)
    trans_part = torch.einsum("vj,pja->pva", w, skin_trans)
    return rot_part + trans_part


def sample_random_poses_torch(
    num_poses: int,
    num_bones: int,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample diverse humanoid FK Euler poses [P, J, 3] in radians for deformation-aware loss."""
    poses = torch.zeros((num_poses, num_bones, 3), dtype=torch.float32, device=device)
    specs = H_CORE_TEMPLATE.specs
    deg_to_rad = 3.141592653589793 / 180.0

    for j_idx, spec in enumerate(specs[:num_bones]):
        name = spec.name
        if name in ("upper_arm_L", "upper_arm_R"):
            lim = 55.0 * deg_to_rad
            vals = (torch.rand((num_poses, 3), generator=generator) * 2.0 - 1.0) * lim
            poses[:, j_idx] = vals.to(device)
        elif name in ("lower_arm_L", "lower_arm_R"):
            lim = 65.0 * deg_to_rad
            vals = (torch.rand((num_poses, 3), generator=generator) * 2.0 - 1.0) * lim
            poses[:, j_idx] = vals.to(device)
        elif name in ("upper_leg_L", "upper_leg_R"):
            lim = 50.0 * deg_to_rad
            vals = (torch.rand((num_poses, 3), generator=generator) * 2.0 - 1.0) * lim
            poses[:, j_idx] = vals.to(device)
        elif name in ("lower_leg_L", "lower_leg_R"):
            rx = torch.rand((num_poses,), generator=generator) * (75.0 * deg_to_rad)
            poses[:, j_idx, 0] = rx.to(device)
        elif name in ("spine", "chest", "neck", "head"):
            lim = 22.0 * deg_to_rad
            vals = (torch.rand((num_poses, 3), generator=generator) * 2.0 - 1.0) * lim
            poses[:, j_idx] = vals.to(device)
    return poses


def compute_skin_weight_loss(
    pred_weights: torch.Tensor,
    gt_weights: torch.Tensor,
    vertices: torch.Tensor,
    face_edges: torch.Tensor,
    bone_heads: torch.Tensor,
    bone_parents: torch.Tensor,
    bbox_diag: float,
    *,
    num_random_poses: int = 3,
    lambda_weight: float = 1.0,
    lambda_sparsity: float = 0.04,
    lambda_laplacian: float = 0.15,
    lambda_deform: float = 2.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute P3-13 composite loss: weight error + sparsity + Laplacian + random-pose LBS."""
    pred_f = torch.clamp(pred_weights.float(), min=1e-7, max=1.0)
    pred_f = pred_f / torch.sum(pred_f, dim=-1, keepdim=True)
    gt_f = torch.clamp(gt_weights.float(), min=0.0, max=1.0)

    # 1. Weight error: per-vertex L1 sum + KL divergence
    l1_term = torch.mean(torch.sum(torch.abs(pred_f - gt_f), dim=-1))
    kl_term = torch.mean(
        torch.sum(gt_f * torch.log(torch.clamp(gt_f, min=1e-7) / pred_f), dim=-1)
    )
    weight_err = l1_term + 0.25 * F.relu(kl_term)

    # 2. Sparsity regularization: low Shannon entropy encourages <= 4 active bones per vertex
    sparsity_err = torch.mean(-torch.sum(pred_f * torch.log(pred_f), dim=-1))

    # 3. Laplacian surface smoothness across face edges (never across air gaps)
    if face_edges.numel() > 0:
        src = face_edges[0]
        dst = face_edges[1]
        lap_err = torch.mean(torch.sum((pred_f[src] - pred_f[dst]) ** 2, dim=-1))
    else:
        lap_err = pred_f.new_zeros(())

    # 4. Deformation-aware random-pose LBS displacement error normalized by bbox diagonal
    poses = sample_random_poses_torch(
        num_random_poses,
        int(bone_heads.shape[0]),
        device=pred_f.device,
        generator=generator,
    )
    posed_pred = differentiable_lbs_torch(vertices, bone_heads, bone_parents, pred_f, poses)
    with torch.no_grad():
        posed_gt = differentiable_lbs_torch(vertices, bone_heads, bone_parents, gt_f, poses)
    safe_diag = max(float(bbox_diag), 1e-6)
    deform_err = torch.mean(torch.norm(posed_pred - posed_gt, dim=-1)) / safe_diag

    total = (
        lambda_weight * weight_err
        + lambda_sparsity * sparsity_err
        + lambda_laplacian * lap_err
        + lambda_deform * deform_err
    )
    parts = {
        "total": float(total.detach().item()),
        "weight_error": float(weight_err.detach().item()),
        "sparsity": float(sparsity_err.detach().item()),
        "laplacian_smoothness": float(lap_err.detach().item()),
        "deformation_error": float(deform_err.detach().item()),
    }
    return total, parts

"""End-to-end training & ModelRegistry registration for real CC0/CC-BY rigged corpora.

Trains all three H-Core rigging models consumed by ``gpu_worker.tasks.rigging``:
  1. ``joint_predictor_hcore`` (``TransformerJointDecoderNet`` + ``PerJointConfidenceCalibrator``)
  2. ``roll_residual_hcore`` (``RollResidualNet``)
  3. ``skin_weights_hcore`` (``MeshGraphSkinWeightNet`` with RTX 3050 6 GB vertex cap)

After training on the license-gated canonicalized corpus, exports SHA-256 verified
``.safetensors`` checkpoints, registers them in ``registry.json``, evaluates against
classical baselines on held-out test characters, and runs ``run_rigging_pipeline``
in ``shadow`` mode to verify zero-fallback worker parity.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from numpy.typing import NDArray

from gpu_worker.models import (
    MeshGraphSkinWeightNet,
    ModelRegistry,
    ModelRegistryEntry,
    PerJointConfidenceCalibrator,
    RollResidualNet,
    TransformerJointDecoderNet,
    compute_config_hash,
    extract_bone_roll_features,
    save_verified_safetensors,
)
from gpu_worker.tasks.inference import select_device
from gpu_worker.tasks.rigging import (
    estimate_humanoid_landmarks_from_mesh,
    run_rigging_pipeline,
)
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.features import (
    MeshGraphFeature,
    apply_affine_points,
    build_mesh_graph,
    build_point_cloud,
)
from meshcore.parsers import SupportedFormat
from ml.dataset.rig_corpus import (
    RealRigTrainingSample,
    discover_rig_corpus_records,
    load_and_canonicalize_rig_corpus,
)
from ml.eval.joint_metrics import compare_against_baseline, evaluate_joint_predictions
from ml.eval.roll_metrics import (
    compare_roll_against_rule_baseline,
    evaluate_roll_predictions,
)
from ml.eval.skin_metrics import compare_skin_against_baselines, evaluate_skin_predictions
from ml.training.skin_losses import compute_skin_weight_loss
from rigcore.baseline.joints import fit_template_joints_from_landmarks
from rigcore.baseline.weights import compute_classical_skin_weights
from rigcore.hierarchy import build_template_hierarchy_rig, compute_rule_based_roll_deg
from rigcore.schema import Rig
from rigcore.skin_refine import refine_skin_weights
from rigcore.templates.humanoid import H_CORE_TEMPLATE, canonical_mirror_name
from rigcore.validators.deformation import evaluate_lbs_pose

_LOGGER = logging.getLogger(__name__)
_HCORE_NAMES: tuple[str, ...] = H_CORE_TEMPLATE.bone_names
_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(_HCORE_NAMES)}
_BONE_PARENTS: list[int] = [
    -1 if spec.parent is None else _NAME_TO_ID[spec.parent] for spec in H_CORE_TEMPLATE.specs
]
_MIRROR_PERM: list[int] = [_NAME_TO_ID[canonical_mirror_name(name)] for name in _HCORE_NAMES]


@dataclass(frozen=True)
class _JointItem:
    item_id: str
    features_norm: NDArray[np.float32]
    inverse_transform: NDArray[np.float64]
    bbox_diag_world: float
    bbox_diag_norm: float
    gt_heads_world: NDArray[np.float64]
    gt_tails_world: NDArray[np.float64]
    gt_heads_norm: NDArray[np.float32]
    gt_tails_norm: NDArray[np.float32]
    mesh: CanonicalMesh


@dataclass(frozen=True)
class _RollItem:
    item_id: str
    heads_world: NDArray[np.float64]
    tails_world: NDArray[np.float64]
    rule_roll_deg: NDArray[np.float32]
    gt_roll_deg: NDArray[np.float32]
    bone_features: NDArray[np.float32]
    geo_features: NDArray[np.float32]


@dataclass(frozen=True)
class _SkinItem:
    item_id: str
    slice_tag: str
    mesh: CanonicalMesh
    graph: MeshGraphFeature
    face_edges: NDArray[np.int64]
    vertices_world: NDArray[np.float32]
    faces: NDArray[np.int32]
    rig: Rig
    bone_heads_norm: NDArray[np.float32]
    bone_tails_norm: NDArray[np.float32]
    bone_heads_world: NDArray[np.float32]
    bone_parents: list[int]
    bbox_diag_world: float
    gt_weights_dense: NDArray[np.float32]


def _resolve_git_commit() -> str:
    git_dir = Path(".git")
    head_path = git_dir / "HEAD"
    if not head_path.exists():
        return "local-dev"
    raw = head_path.read_text(encoding="utf-8").strip()
    if raw.startswith("ref: "):
        ref_path = git_dir / raw[5:].strip()
        if ref_path.exists():
            commit = ref_path.read_text(encoding="utf-8").strip()
            return commit[:7] if commit else "local-dev"
        return "local-dev"
    return raw[:7] if raw else "local-dev"


def _compute_mesh_normals(
    verts: NDArray[np.float32],
    faces: NDArray[np.int32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute area-weighted vertex and unit face normals purely in vectorized NumPy."""
    if faces.shape[0] == 0 or verts.shape[0] == 0:
        fallback = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (verts.shape[0], 1))
        return fallback, np.zeros((0, 3), dtype=np.float32)

    v64 = verts.astype(np.float64)
    v0 = v64[faces[:, 0]]
    v1 = v64[faces[:, 1]]
    v2 = v64[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)

    f_len = np.linalg.norm(cross, axis=1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    f_norms = np.where(f_len > 1e-12, cross / np.maximum(f_len, 1e-12), up)

    v_acc = np.zeros_like(v64, dtype=np.float64)
    np.add.at(v_acc, faces[:, 0], cross)
    np.add.at(v_acc, faces[:, 1], cross)
    np.add.at(v_acc, faces[:, 2], cross)
    v_len = np.linalg.norm(v_acc, axis=1, keepdims=True)
    v_norms = np.where(v_len > 1e-12, v_acc / np.maximum(v_len, 1e-12), up)
    return (
        np.ascontiguousarray(v_norms, dtype=np.float32),
        np.ascontiguousarray(f_norms, dtype=np.float32),
    )


def _trimesh_to_canonical(tm: trimesh.Trimesh) -> CanonicalMesh:
    verts = np.asarray(tm.vertices, dtype=np.float32)
    faces = np.asarray(tm.faces, dtype=np.int32)
    v_norms, f_norms = _compute_mesh_normals(verts, faces)
    face_to_poly = np.arange(faces.shape[0], dtype=np.int32)
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    meta = CanonicalMeta(
        source_format=SupportedFormat.GLB.value,
        units="meters",
        sha256="",
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        topology_stats={
            "vertex_count": int(verts.shape[0]),
            "face_count": int(faces.shape[0]),
        },
    )
    mesh = CanonicalMesh(
        vertices=verts,
        faces=faces,
        face_to_polygon=face_to_poly,
        vertex_normals=v_norms,
        face_normals=f_norms,
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=meta,
    )
    meta.sha256 = compute_canonical_hash(mesh)
    return mesh


def _cluster_decimate_mesh(
    verts: NDArray[np.float32],
    faces: NDArray[np.int32],
    weights_dense: NDArray[np.float32],
    max_verts: int,
) -> tuple[CanonicalMesh, NDArray[np.float32]]:
    """Reduce vertex count to <= max_verts via deterministic 3D grid vertex clustering."""
    v64 = verts.astype(np.float64)
    vmin = np.min(v64, axis=0)
    vmax = np.max(v64, axis=0)
    span = np.maximum(vmax - vmin, 1e-5)

    # Search integer grid resolution that yields <= max_verts unique clusters
    bins = max(8, round((max_verts * 2.0) ** (1.0 / 3.0) * 2.0))
    chosen_inv: NDArray[np.int64] | None = None
    chosen_counts: NDArray[np.int64] | None = None
    n_clusters = verts.shape[0]
    for _ in range(12):
        coords = np.floor((v64 - vmin[None, :]) / span[None, :] * float(bins)).astype(np.int64)
        _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
        n_clusters = int(counts.shape[0])
        chosen_inv = inv
        chosen_counts = counts
        if n_clusters <= max_verts:
            break
        bins = max(4, int(bins * max(0.55, (max_verts / max(n_clusters, 1)) ** (1.0 / 3.0))))

    if chosen_inv is None or chosen_counts is None or n_clusters > max_verts:
        # Guarantee hard cap even on pathological flat meshes
        step = max(2, int(np.ceil(verts.shape[0] / max_verts)))
        chosen_inv = np.minimum(np.arange(verts.shape[0], dtype=np.int64) // step, max_verts - 1)
        n_clusters = int(chosen_inv.max()) + 1
        chosen_counts = np.bincount(chosen_inv, minlength=n_clusters)

    safe_counts = np.maximum(chosen_counts, 1)[:, None].astype(np.float64)
    new_verts = np.zeros((n_clusters, 3), dtype=np.float64)
    np.add.at(new_verts, chosen_inv, v64)
    new_verts /= safe_counts

    new_weights = np.zeros((n_clusters, weights_dense.shape[1]), dtype=np.float64)
    np.add.at(new_weights, chosen_inv, weights_dense.astype(np.float64))
    w_sum = np.maximum(np.sum(new_weights, axis=1, keepdims=True), 1e-12)
    new_weights = new_weights / w_sum

    mapped_faces = chosen_inv[faces]
    valid_tri = (
        (mapped_faces[:, 0] != mapped_faces[:, 1])
        & (mapped_faces[:, 1] != mapped_faces[:, 2])
        & (mapped_faces[:, 0] != mapped_faces[:, 2])
    )
    new_faces = mapped_faces[valid_tri].astype(np.int32)
    if new_faces.shape[0] == 0:
        # Fallback synthetic fan if clustering collapsed all triangles
        limit = min(n_clusters - 2, 16)
        new_faces = np.asarray(
            [[0, i + 1, i + 2] for i in range(max(limit, 0))],
            dtype=np.int32,
        )

    tm = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)
    return _trimesh_to_canonical(tm), new_weights.astype(np.float32)


def _prepare_skin_mesh_for_training(
    sample: RealRigTrainingSample,
    *,
    max_skin_verts: int,
) -> tuple[CanonicalMesh, NDArray[np.float32]]:
    """Cap vertex count cleanly so RTX 3050 6 GB trains within VRAM budget."""
    verts = sample.mesh.vertices
    if int(verts.shape[0]) <= max_skin_verts:
        return sample.mesh, sample.weights_dense.astype(np.float32)

    try:
        tm = trimesh.Trimesh(vertices=verts, faces=sample.mesh.faces, process=False)
        target_faces = max(120, int(max_skin_verts * 1.9))
        if int(sample.mesh.faces.shape[0]) > target_faces:
            dec = tm.simplify_quadric_decimation(face_count=target_faces)
            if (
                int(dec.vertices.shape[0]) <= max_skin_verts
                and int(dec.faces.shape[0]) >= 12
            ):
                from scipy.spatial import cKDTree  # type: ignore[import-untyped]

                tree = cKDTree(np.asarray(verts, dtype=np.float64))
                _, nn_idx = tree.query(np.asarray(dec.vertices, dtype=np.float64), k=1)
                w_dec = sample.weights_dense[nn_idx].astype(np.float32)
                return _trimesh_to_canonical(dec), w_dec
    except Exception as exc:
        _LOGGER.debug(
            "Quadric decimation skipped (%s); falling back to vertex clustering.",
            exc,
        )

    return _cluster_decimate_mesh(verts, sample.mesh.faces, sample.weights_dense, max_skin_verts)


def _extract_face_edges(graph: MeshGraphFeature) -> NDArray[np.int64]:
    face_mask = graph.edge_kind != 1
    edges = graph.edge_index[:, face_mask].astype(np.int64)
    return np.ascontiguousarray(edges, dtype=np.int64)


def _build_joint_items(
    samples: list[RealRigTrainingSample],
    *,
    model_points: int,
    seed: int,
) -> list[_JointItem]:
    items: list[_JointItem] = []
    for idx, s in enumerate(samples):
        pc = build_point_cloud(s.mesh, num_points=model_points, seed=seed + idx * 17)
        feat8 = np.concatenate([pc.xyz, pc.normals, pc.curvature], axis=1).astype(np.float32)
        verts_norm = apply_affine_points(s.mesh.vertices, pc.forward_transform)
        bmin_n = np.min(verts_norm, axis=0)
        bmax_n = np.max(verts_norm, axis=0)
        bbox_diag_norm = float(max(np.linalg.norm(bmax_n - bmin_n), 1e-6))
        gt_h_n = apply_affine_points(s.gt_heads_world, pc.forward_transform).astype(np.float32)
        gt_t_n = apply_affine_points(s.gt_tails_world, pc.forward_transform).astype(np.float32)
        items.append(
            _JointItem(
                item_id=s.item_id,
                features_norm=feat8,
                inverse_transform=pc.inverse_transform,
                bbox_diag_world=s.bbox_diag_world,
                bbox_diag_norm=bbox_diag_norm,
                gt_heads_world=s.gt_heads_world,
                gt_tails_world=s.gt_tails_world,
                gt_heads_norm=gt_h_n,
                gt_tails_norm=gt_t_n,
                mesh=s.mesh,
            )
        )
    return items


def _build_roll_items(
    samples: list[RealRigTrainingSample],
    *,
    model_points: int,
    seed: int,
) -> list[_RollItem]:
    items: list[_RollItem] = []
    for idx, s in enumerate(samples):
        pc = build_point_cloud(s.mesh, num_points=model_points, seed=seed + idx * 19)
        rule_deg = np.asarray(
            [
                compute_rule_based_roll_deg(b.name, np.asarray(b.head), np.asarray(b.tail))
                for b in s.rig.bones
            ],
            dtype=np.float32,
        )
        heads_n = apply_affine_points(s.gt_heads_world, pc.forward_transform).astype(np.float32)
        tails_n = apply_affine_points(s.gt_tails_world, pc.forward_transform).astype(np.float32)
        bf, gf = extract_bone_roll_features(
            heads_n,
            tails_n,
            rule_deg,
            points_xyz=pc.xyz,
            points_normals=pc.normals,
        )
        items.append(
            _RollItem(
                item_id=s.item_id,
                heads_world=s.gt_heads_world,
                tails_world=s.gt_tails_world,
                rule_roll_deg=rule_deg,
                gt_roll_deg=s.gt_rolls_deg.astype(np.float32),
                bone_features=bf,
                geo_features=gf,
            )
        )
    return items


def _make_skin_item_from_parts(
    *,
    item_id: str,
    slice_tag: str,
    mesh: CanonicalMesh,
    heads_world: NDArray[np.float64],
    tails_world: NDArray[np.float64],
    gt_weights_dense: NDArray[np.float32],
) -> _SkinItem:
    # knn_k=8 matches workers/gpu/src/gpu_worker/tasks/rigging.py:_run_registry_model_predictor
    graph = build_mesh_graph(mesh, knn_k=8, seed=0)
    face_edges = _extract_face_edges(graph)
    rig = build_template_hierarchy_rig(
        heads_world,
        tails_world,
        template="H-Core",
        input_sha256=mesh.meta.sha256,
    )
    heads_n = apply_affine_points(heads_world, graph.forward_transform).astype(np.float32)
    tails_n = apply_affine_points(tails_world, graph.forward_transform).astype(np.float32)
    bmin = np.asarray(mesh.meta.bbox_min, dtype=np.float64)
    bmax = np.asarray(mesh.meta.bbox_max, dtype=np.float64)
    bbox_diag = float(max(np.linalg.norm(bmax - bmin), 1e-6))
    return _SkinItem(
        item_id=item_id,
        slice_tag=slice_tag,
        mesh=mesh,
        graph=graph,
        face_edges=face_edges,
        vertices_world=mesh.vertices.astype(np.float32),
        faces=mesh.faces.astype(np.int32),
        rig=rig,
        bone_heads_norm=heads_n,
        bone_tails_norm=tails_n,
        bone_heads_world=heads_world.astype(np.float32),
        bone_parents=list(_BONE_PARENTS),
        bbox_diag_world=bbox_diag,
        gt_weights_dense=gt_weights_dense,
    )


def _augment_skin_item(
    item: _SkinItem,
    *,
    mode: str,
    rng: np.random.Generator,
) -> _SkinItem:
    verts = item.vertices_world.copy().astype(np.float64)
    faces = item.faces.copy()
    heads = np.asarray([b.head for b in item.rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in item.rig.bones], dtype=np.float64)
    gt_w = item.gt_weights_dense.copy()

    if mode == "mirror":
        verts[:, 0] *= -1.0
        faces = faces[:, [0, 2, 1]]
        heads[:, 0] *= -1.0
        tails[:, 0] *= -1.0
        heads_sw = np.zeros_like(heads)
        tails_sw = np.zeros_like(tails)
        for src_id, dst_id in enumerate(_MIRROR_PERM):
            heads_sw[dst_id] = heads[src_id]
            tails_sw[dst_id] = tails[src_id]
        heads = heads_sw
        tails = tails_sw
        gt_w = gt_w[:, _MIRROR_PERM]
    elif mode == "scale_proportion_jitter":
        scale_xyz = rng.uniform(0.90, 1.12, size=(3,))
        verts *= scale_xyz[None, :]
        heads *= scale_xyz[None, :]
        tails *= scale_xyz[None, :]
    elif mode == "random_pose":
        pose_rots = {
            "upper_arm_L": (0.0, float(rng.uniform(-14, 14)), float(rng.uniform(-16, 16))),
            "upper_arm_R": (0.0, float(rng.uniform(-14, 14)), float(rng.uniform(-16, 16))),
            "lower_arm_L": (0.0, float(rng.uniform(-18, 18)), 0.0),
            "lower_arm_R": (0.0, float(rng.uniform(-18, 18)), 0.0),
            "upper_leg_L": (float(rng.uniform(-14, 14)), 0.0, 0.0),
            "upper_leg_R": (float(rng.uniform(-14, 14)), 0.0, 0.0),
            "spine": (float(rng.uniform(-8, 8)), float(rng.uniform(-8, 8)), 0.0),
        }
        gt_sparse = refine_skin_weights(gt_w, faces, max_influences=4, smooth_iters=0)
        verts = evaluate_lbs_pose(verts, item.rig, gt_sparse, pose_rots).astype(np.float64)
        eye_idx = np.arange(len(item.rig.bones), dtype=np.int32)[:, None]
        eye_w = np.ones((len(item.rig.bones), 1), dtype=np.float32)
        from rigcore.schema import SparseSkinWeights

        bone_sp = SparseSkinWeights(indices=eye_idx, weights=eye_w)
        heads = evaluate_lbs_pose(heads, item.rig, bone_sp, pose_rots).astype(np.float64)
        tails = evaluate_lbs_pose(tails, item.rig, bone_sp, pose_rots).astype(np.float64)
    else:  # noise
        sigma = 0.003 * item.bbox_diag_world
        verts += rng.normal(loc=0.0, scale=sigma, size=verts.shape)

    canon = _trimesh_to_canonical(trimesh.Trimesh(vertices=verts, faces=faces, process=False))
    return _make_skin_item_from_parts(
        item_id=f"{item.item_id}-{mode}",
        slice_tag=item.slice_tag,
        mesh=canon,
        heads_world=heads,
        tails_world=tails,
        gt_weights_dense=gt_w,
    )


def _train_joint_predictor(
    train_items: list[_JointItem],
    val_items: list[_JointItem],
    test_items: list[_JointItem],
    *,
    output_dir: Path,
    device: torch.device,
    model_points: int,
    d_model: int,
    epochs: int,
    batch_size: int,
    seed: int,
    accuracy_threshold: float = 0.04,
) -> tuple[Path, str, dict[str, Any], dict[str, Any]]:
    model = TransformerJointDecoderNet(
        backbone="pointnet2",
        in_channels=8,
        emb_dim=128,
        d_model=d_model,
        nhead=4,
        num_layers=3,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024.0)

    tr_pts = torch.from_numpy(np.stack([i.features_norm for i in train_items], axis=0)).float()
    tr_h = torch.from_numpy(np.stack([i.gt_heads_norm for i in train_items], axis=0)).float()
    tr_t = torch.from_numpy(np.stack([i.gt_tails_norm for i in train_items], axis=0)).float()
    tr_d = torch.tensor([i.bbox_diag_norm for i in train_items], dtype=torch.float32)

    def _predict(items: list[_JointItem]) -> tuple[
        NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float
    ]:
        pts_t = torch.from_numpy(np.stack([i.features_norm for i in items], axis=0)).float()
        model.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            ph_t, pt_t, conf_t = model(pts_t.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
        ph_n = ph_t.cpu().numpy().astype(np.float64)
        pt_n = pt_t.cpu().numpy().astype(np.float64)
        wh = np.stack(
            [apply_affine_points(ph_n[k], items[k].inverse_transform) for k in range(len(items))],
            axis=0,
        )
        wt = np.stack(
            [apply_affine_points(pt_n[k], items[k].inverse_transform) for k in range(len(items))],
            axis=0,
        )
        return wh, wt, conf_t.cpu().numpy().astype(np.float64), ms / max(len(items), 1)

    val_gt_h = np.stack([i.gt_heads_world for i in val_items], axis=0)
    val_gt_t = np.stack([i.gt_tails_world for i in val_items], axis=0)
    val_diags = np.asarray([i.bbox_diag_world for i in val_items], dtype=np.float64)

    _DISTAL_LIMB_BONES = {
        "lower_arm_L",
        "lower_arm_R",
        "hand_L",
        "hand_R",
        "lower_leg_L",
        "lower_leg_R",
        "foot_L",
        "foot_R",
        "toe_L",
        "toe_R",
    }
    joint_weights = torch.tensor(
        [2.0 if name in _DISTAL_LIMB_BONES else 1.0 for name in _HCORE_NAMES],
        dtype=torch.float32,
        device=device,
    )
    mirror_idx = torch.tensor(_MIRROR_PERM, dtype=torch.long, device=device)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    n_train = int(tr_pts.shape[0])
    t_start = time.perf_counter()

    for _ in range(max(epochs, 1)):
        model.train()
        perm = rng.permutation(n_train)
        for start_idx in range(0, n_train, batch_size):
            idx_t = torch.from_numpy(perm[start_idx : start_idx + batch_size]).long()
            bx = tr_pts[idx_t].to(device).clone()
            bh = tr_h[idx_t].to(device).clone()
            bt = tr_t[idx_t].to(device).clone()
            bd = tr_d[idx_t].to(device).clone()

            # Online bilateral mirror & anisotropic proportion augmentation for pose generalization
            bsz = bx.shape[0]
            mir_mask = torch.rand(bsz, device=device) < 0.5
            if torch.any(mir_mask):
                bx[mir_mask, :, 0] *= -1.0
                bx[mir_mask, :, 3] *= -1.0
                bh_m = bh[mir_mask]
                bt_m = bt[mir_mask]
                bh_m[:, :, 0] *= -1.0
                bt_m[:, :, 0] *= -1.0
                bh[mir_mask] = bh_m[:, mirror_idx]
                bt[mir_mask] = bt_m[:, mirror_idx]

            scale_xyz = 0.90 + 0.22 * torch.rand((bsz, 1, 3), device=device)
            bx[:, :, 0:3] *= scale_xyz
            bx[:, :, 3:6] = F.normalize(bx[:, :, 3:6] / scale_xyz, dim=-1, eps=1e-6)
            bx[:, :, 0:3] += 0.002 * torch.randn_like(bx[:, :, 0:3])
            bh *= scale_xyz
            bt *= scale_xyz
            bd *= scale_xyz.mean(dim=-1).squeeze(-1)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_h, pred_t, conf_logits = model(bx)
                per_j_h = torch.mean(
                    F.smooth_l1_loss(pred_h, bh, beta=0.02, reduction="none"),
                    dim=-1,
                )
                per_j_t = torch.mean(
                    F.smooth_l1_loss(pred_t, bt, beta=0.02, reduction="none"),
                    dim=-1,
                )
                loss_pos = torch.mean((per_j_h + per_j_t) * joint_weights.unsqueeze(0))
                loss_len = F.l1_loss(
                    torch.norm(pred_t - pred_h, dim=-1),
                    torch.norm(bt - bh, dim=-1),
                )
                pred_dir = F.normalize(pred_t - pred_h, dim=-1, eps=1e-6)
                gt_dir = F.normalize(bt - bh, dim=-1, eps=1e-6)
                loss_dir = torch.mean(1.0 - torch.sum(pred_dir * gt_dir, dim=-1))
                err_norm = torch.norm(pred_h.detach() - bh, dim=-1) / torch.clamp(
                    bd.unsqueeze(1), min=1e-6
                )
                conf_targets = (err_norm <= accuracy_threshold).float()
                loss_conf = F.binary_cross_entropy_with_logits(conf_logits, conf_targets)
                loss = loss_pos + 0.5 * loss_len + 0.25 * loss_dir + 0.15 * loss_conf

            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        vh, vt, _, _ = _predict(val_items)
        val_m = evaluate_joint_predictions(vh, vt, val_gt_h, val_gt_t, val_diags)
        if float(val_m["cd_j2j_mean"]) <= best_val:
            best_val = float(val_m["cd_j2j_mean"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t_start
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_path = output_dir / "joint_predictor_hcore.safetensors"
    sha256 = save_verified_safetensors(
        best_state,
        ckpt_path,
        metadata={
            "model_name": "joint_predictor_hcore",
            "backbone": "pointnet2",
            "seed": str(seed),
        },
    )

    val_pred_h, _, val_conf, _ = _predict(val_items)
    val_err = np.linalg.norm(val_pred_h - val_gt_h, axis=2) / np.maximum(val_diags, 1e-6)[:, None]
    val_targets = (val_err <= accuracy_threshold).astype(np.float32)
    calibrator = PerJointConfidenceCalibrator.fit(
        torch.from_numpy(val_conf).float(),
        torch.from_numpy(val_targets).float(),
        error_threshold=accuracy_threshold,
        joint_names=_HCORE_NAMES,
    )
    calibrator_path = output_dir / "joint_predictor_hcore_calibration.json"
    calibrator.save_json(calibrator_path)

    test_pred_h, test_pred_t, _, latency_ms = _predict(test_items)
    test_gt_h = np.stack([i.gt_heads_world for i in test_items], axis=0)
    test_gt_t = np.stack([i.gt_tails_world for i in test_items], axis=0)
    test_diags = np.asarray([i.bbox_diag_world for i in test_items], dtype=np.float64)
    metrics = evaluate_joint_predictions(
        test_pred_h,
        test_pred_t,
        test_gt_h,
        test_gt_t,
        test_diags,
        accuracy_threshold=accuracy_threshold,
    )

    # Heuristic landmark baseline comparison
    base_h: list[NDArray[np.float64]] = []
    base_t: list[NDArray[np.float64]] = []
    for item in test_items:
        lms = estimate_humanoid_landmarks_from_mesh(item.mesh)
        rig_b = fit_template_joints_from_landmarks(
            lms, template="H-Core", vertices=item.mesh.vertices, input_sha256=item.mesh.meta.sha256
        )
        base_h.append(np.asarray([b.head for b in rig_b.bones], dtype=np.float64))
        base_t.append(np.asarray([b.tail for b in rig_b.bones], dtype=np.float64))
    base_metrics = evaluate_joint_predictions(
        np.stack(base_h, axis=0),
        np.stack(base_t, axis=0),
        test_gt_h,
        test_gt_t,
        test_diags,
        accuracy_threshold=accuracy_threshold,
    )
    metrics["best_val_cd_j2j"] = best_val
    metrics["train_seconds"] = float(train_s)
    metrics["latency_ms_per_mesh"] = float(latency_ms)
    metrics["param_count"] = sum(int(p.numel()) for p in model.parameters())
    metrics["calibrator_path"] = str(calibrator_path)
    metrics["comparison_vs_classical_landmark"] = compare_against_baseline(metrics, base_metrics)

    cfg = {
        "architecture": "transformer_decoder",
        "backbone": "pointnet2",
        "in_channels": 8,
        "d_model": d_model,
        "model_points": model_points,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
    }
    return ckpt_path, sha256, cfg, metrics


def _train_roll_residual(
    train_items: list[_RollItem],
    val_items: list[_RollItem],
    test_items: list[_RollItem],
    *,
    output_dir: Path,
    device: torch.device,
    d_model: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[Path, str, dict[str, Any], dict[str, Any]]:
    model = RollResidualNet(num_bones=24, d_model=d_model, nhead=4, num_layers=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024.0)

    def _collate(
        items: list[_RollItem],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(np.stack([i.bone_features for i in items], axis=0)).float(),
            torch.from_numpy(np.stack([i.geo_features for i in items], axis=0)).float(),
            torch.from_numpy(np.stack([i.rule_roll_deg for i in items], axis=0)).float(),
            torch.from_numpy(np.stack([i.gt_roll_deg for i in items], axis=0)).float(),
        )

    def _predict(items: list[_RollItem]) -> tuple[NDArray[np.float64], float]:
        bf, gf, rr, _ = _collate(items)
        model.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            pred_deg, _, _ = model(bf.to(device), gf.to(device), rr.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0
        return pred_deg.cpu().numpy().astype(np.float64), ms / max(len(items), 1)

    tr_bf, tr_gf, tr_rr, tr_gt = _collate(train_items)
    val_heads = np.stack([i.heads_world for i in val_items], axis=0)
    val_tails = np.stack([i.tails_world for i in val_items], axis=0)
    val_gt = np.stack([i.gt_roll_deg for i in val_items], axis=0)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed + 7)
    n_train = int(tr_bf.shape[0])
    t_start = time.perf_counter()

    for _ in range(max(epochs, 1)):
        model.train()
        perm = rng.permutation(n_train)
        for s_idx in range(0, n_train, batch_size):
            idx_t = torch.from_numpy(perm[s_idx : s_idx + batch_size]).long()
            bx = tr_bf[idx_t].to(device)
            bg = tr_gf[idx_t].to(device)
            br = tr_rr[idx_t].to(device)
            bgt = tr_gt[idx_t].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_deg, _, _ = model(bx, bg, br)
                loss = torch.mean(1.0 - torch.cos(torch.deg2rad(pred_deg - bgt)))
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        vp, _ = _predict(val_items)
        val_rep = evaluate_roll_predictions(vp, val_gt, val_heads, val_tails)
        if float(val_rep["mean_abs_roll_err_deg"]) <= best_val:
            best_val = float(val_rep["mean_abs_roll_err_deg"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t_start
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_path = output_dir / "roll_residual_hcore.safetensors"
    sha256 = save_verified_safetensors(
        best_state,
        ckpt_path,
        metadata={"model_name": "roll_residual_hcore", "seed": str(seed)},
    )

    test_heads = np.stack([i.heads_world for i in test_items], axis=0)
    test_tails = np.stack([i.tails_world for i in test_items], axis=0)
    test_rule = np.stack([i.rule_roll_deg for i in test_items], axis=0)
    test_gt = np.stack([i.gt_roll_deg for i in test_items], axis=0)
    rule_metrics = evaluate_roll_predictions(test_rule, test_gt, test_heads, test_tails)

    test_pred, latency_ms = _predict(test_items)
    metrics = evaluate_roll_predictions(test_pred, test_gt, test_heads, test_tails)
    metrics["best_val_roll_err_deg"] = best_val
    metrics["train_seconds"] = float(train_s)
    metrics["latency_ms_per_mesh"] = float(latency_ms)
    metrics["param_count"] = sum(int(p.numel()) for p in model.parameters())
    metrics["comparison_vs_rule_baseline"] = compare_roll_against_rule_baseline(
        metrics, rule_metrics
    )

    cfg = {
        "num_bones": 24,
        "d_model": d_model,
        "nhead": 4,
        "num_layers": 2,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
    }
    return ckpt_path, sha256, cfg, metrics


def _eval_skin_items(
    model: MeshGraphSkinWeightNet,
    items: list[_SkinItem],
    device: torch.device,
) -> tuple[dict[str, Any], float]:
    model.eval()
    preds_sparse = []
    start = time.perf_counter()
    with torch.no_grad():
        for s in items:
            node_t = torch.from_numpy(s.graph.node_features).float().to(device)
            edge_idx_t = torch.from_numpy(s.graph.edge_index.astype(np.int64)).long().to(device)
            edge_feat_t = torch.from_numpy(s.graph.edge_features).float().to(device)
            heads_t = torch.from_numpy(s.bone_heads_norm).float().to(device)
            tails_t = torch.from_numpy(s.bone_tails_norm).float().to(device)
            parents_t = torch.tensor(s.bone_parents, dtype=torch.long, device=device)

            dense_w, _ = model(node_t, edge_idx_t, edge_feat_t, heads_t, tails_t, parents_t)
            dense_np = dense_w.cpu().numpy().astype(np.float64)
            preds_sparse.append(refine_skin_weights(dense_np, s.faces, max_influences=4))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - start) * 1000.0
    rep = evaluate_skin_predictions(
        preds_sparse,
        [s.gt_weights_dense for s in items],
        [s.vertices_world for s in items],
        [s.rig for s in items],
        [s.bbox_diag_world for s in items],
        slice_tags=[s.slice_tag for s in items],
    )
    return rep, ms / max(len(items), 1)


def _train_skin_weights(
    train_items: list[_SkinItem],
    val_items: list[_SkinItem],
    test_items: list[_SkinItem],
    *,
    output_dir: Path,
    device: torch.device,
    d_model: int,
    epochs: int,
    seed: int,
    augment_skin: bool,
    max_skin_verts: int,
) -> tuple[Path, str, dict[str, Any], dict[str, Any]]:
    model = MeshGraphSkinWeightNet(
        node_in_dim=9,
        edge_in_dim=5,
        num_bones=24,
        d_model=d_model,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024.0)

    rng = np.random.default_rng(seed + 13)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    aug_pool = list(train_items)
    if augment_skin:
        aug_modes = ("scale_proportion_jitter", "mirror", "noise", "random_pose")
        for idx, item in enumerate(train_items):
            aug_pool.append(
                _augment_skin_item(item, mode=aug_modes[idx % len(aug_modes)], rng=rng)
            )
            if (idx + 1) % 20 == 0 or idx + 1 == len(train_items):
                print(
                    f"[3/3] Skin augment prep: {idx + 1}/{len(train_items)}",
                    flush=True,
                )

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t_start = time.perf_counter()
    eval_every = max(1, min(10, epochs // 6)) if epochs >= 12 else max(1, min(5, epochs))

    for epoch in range(max(epochs, 1)):
        model.train()
        perm = rng.permutation(len(aug_pool))
        epoch_loss_sum = 0.0
        for s_idx in perm:
            s = aug_pool[int(s_idx)]
            node_t = torch.from_numpy(s.graph.node_features).float().to(device)
            edge_idx_t = torch.from_numpy(s.graph.edge_index.astype(np.int64)).long().to(device)
            edge_feat_t = torch.from_numpy(s.graph.edge_features).float().to(device)
            face_edge_t = torch.from_numpy(s.face_edges).long().to(device)
            heads_n_t = torch.from_numpy(s.bone_heads_norm).float().to(device)
            tails_n_t = torch.from_numpy(s.bone_tails_norm).float().to(device)
            heads_w_t = torch.from_numpy(s.bone_heads_world).float().to(device)
            verts_w_t = torch.from_numpy(s.vertices_world).float().to(device)
            gt_w_t = torch.from_numpy(s.gt_weights_dense).float().to(device)
            parents_t = torch.tensor(s.bone_parents, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_w, _ = model(node_t, edge_idx_t, edge_feat_t, heads_n_t, tails_n_t, parents_t)
                loss, _ = compute_skin_weight_loss(
                    pred_w,
                    gt_w_t,
                    verts_w_t,
                    face_edge_t,
                    heads_w_t,
                    parents_t,
                    s.bbox_diag_world,
                    num_random_poses=2,
                    generator=gen,
                )
            epoch_loss_sum += float(loss.detach().item())
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
            val_rep, _ = _eval_skin_items(model, val_items, device)
            val_def = float(val_rep["deformation_error_mean"])
            mean_loss = epoch_loss_sum / max(len(aug_pool), 1)
            print(
                f"[3/3] Skin epoch {epoch + 1}/{epochs}: "
                f"loss={mean_loss:.4f} val_deform={val_def:.5f}",
                flush=True,
            )
            if val_def <= best_val:
                best_val = val_def
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t_start
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_path = output_dir / "skin_weights_hcore.safetensors"
    sha256 = save_verified_safetensors(
        best_state,
        ckpt_path,
        metadata={"model_name": "skin_weights_hcore", "knn_k": "8", "seed": str(seed)},
    )

    metrics, latency_ms = _eval_skin_items(model, test_items, device)
    heat_preds = [
        compute_classical_skin_weights(s.vertices_world, s.faces, s.rig, max_influences=4)
        for s in test_items
    ]
    heat_metrics = evaluate_skin_predictions(
        heat_preds,
        [s.gt_weights_dense for s in test_items],
        [s.vertices_world for s in test_items],
        [s.rig for s in test_items],
        [s.bbox_diag_world for s in test_items],
        slice_tags=[s.slice_tag for s in test_items],
    )
    metrics["best_val_deformation_error"] = best_val
    metrics["train_seconds"] = float(train_s)
    metrics["latency_ms_per_mesh"] = float(latency_ms)
    metrics["param_count"] = sum(int(p.numel()) for p in model.parameters())
    metrics["comparison_vs_classical_heat"] = compare_skin_against_baselines(
        metrics, {"heat_diffusion": heat_metrics}
    )

    cfg = {
        "node_in_dim": 9,
        "edge_in_dim": 5,
        "num_bones": 24,
        "d_model": d_model,
        "knn_k": 8,
        "max_skin_verts": max_skin_verts,
        "epochs": epochs,
        "seed": seed,
    }
    return ckpt_path, sha256, cfg, metrics


def train_real_rig_suite(
    *,
    corpus_dir: Path,
    output_dir: Path,
    manifest_path: Path | None = None,
    licenses_ledger_path: Path = Path("docs/licenses.md"),
    default_license: str = "",
    default_dataset: str = "",
    default_artist: str = "",
    model_version: str = "0.1.0-real",
    dataset_version: str | None = None,
    joint_epochs: int = 120,
    roll_epochs: int = 80,
    skin_epochs: int = 60,
    batch_size: int = 16,
    model_points: int = 2048,
    joint_d_model: int = 128,
    roll_d_model: int = 96,
    skin_d_model: int = 64,
    max_skin_verts: int = 4096,
    augment_skin: bool = True,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    """Ingest real rigged characters, train all 3 models, register safetensors, & shadow-eval."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = select_device(device)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(resolved_device)

    records = discover_rig_corpus_records(
        corpus_dir,
        manifest_path=manifest_path,
        default_license=default_license,
        default_dataset=default_dataset,
        default_artist=default_artist,
    )
    corpus_report = load_and_canonicalize_rig_corpus(
        records,
        licenses_ledger_path=licenses_ledger_path,
        seed=seed,
    )

    samples = corpus_report.samples
    train_s = [s for s in samples if s.split == "train"]
    val_s = [s for s in samples if s.split == "val"]
    test_s = [s for s in samples if s.split == "test"]
    if not train_s:
        raise ValueError(
            "Corpus produced 0 accepted training samples after license and "
            "canonicalization checks. "
            f"Rejection reasons: {corpus_report.rejection_reasons}"
        )

    warnings: list[str] = []
    if not val_s:
        val_s = list(train_s)
        warnings.append("Validation split was empty; reused training split for small-corpus run.")
    if not test_s:
        test_s = list(val_s)
        warnings.append("Test split was empty; reused validation split for small-corpus run.")

    # Summarize approved datasets/licenses cleanly for registry provenance
    rec_by_id = {r.item_id: r for r in records}
    license_pairs = sorted(
        {
            f"{rec_by_id[s.item_id].source_dataset} ({rec_by_id[s.item_id].license_id})"
            for s in samples
            if s.item_id in rec_by_id
        }
    )
    license_notes = (
        "; ".join(license_pairs)
        if license_pairs
        else "Commercially approved corpus verified against docs/licenses.md"
    )
    ds_ver = dataset_version or f"real-hcore-{len(samples)}chars-seed{seed}"
    git_commit = _resolve_git_commit()
    print(
        f"[Corpus] accepted={corpus_report.accepted_count} "
        f"rejected={corpus_report.rejected_count} splits={corpus_report.split_counts} "
        f"device={resolved_device}",
        flush=True,
    )

    # 1. Joint predictor (pointnet2 + TransformerDecoder)
    print(f"[1/3] Training joint_predictor_hcore ({joint_epochs} epochs)...", flush=True)
    tr_j = _build_joint_items(train_s, model_points=model_points, seed=seed)
    va_j = _build_joint_items(val_s, model_points=model_points, seed=seed + 10_000)
    te_j = _build_joint_items(test_s, model_points=model_points, seed=seed + 20_000)
    joint_ckpt, joint_sha, joint_cfg, joint_metrics = _train_joint_predictor(
        tr_j,
        va_j,
        te_j,
        output_dir=output_dir,
        device=resolved_device,
        model_points=model_points,
        d_model=joint_d_model,
        epochs=joint_epochs,
        batch_size=min(batch_size, max(len(tr_j), 1)),
        seed=seed,
    )
    print(
        f"[1/3] Done joint_predictor_hcore: cd_j2j={joint_metrics['cd_j2j_mean']:.5f} "
        f"({joint_metrics['train_seconds']:.1f}s)",
        flush=True,
    )

    # 2. Roll residual model
    print(f"[2/3] Training roll_residual_hcore ({roll_epochs} epochs)...", flush=True)
    tr_r = _build_roll_items(train_s, model_points=model_points, seed=seed)
    va_r = _build_roll_items(val_s, model_points=model_points, seed=seed + 10_000)
    te_r = _build_roll_items(test_s, model_points=model_points, seed=seed + 20_000)
    roll_ckpt, roll_sha, roll_cfg, roll_metrics = _train_roll_residual(
        tr_r,
        va_r,
        te_r,
        output_dir=output_dir,
        device=resolved_device,
        d_model=roll_d_model,
        epochs=roll_epochs,
        batch_size=min(batch_size, max(len(tr_r), 1)),
        seed=seed,
    )
    print(
        f"[2/3] Done roll_residual_hcore: "
        f"mean_abs_err={roll_metrics['mean_abs_roll_err_deg']:.2f}deg "
        f"({roll_metrics['train_seconds']:.1f}s)",
        flush=True,
    )

    # 3. Skin weight GNN (with RTX 3050 vertex budget cap)
    def _to_skin_items(subset_name: str, subset: list[RealRigTrainingSample]) -> list[_SkinItem]:
        out: list[_SkinItem] = []
        for idx, s in enumerate(subset):
            skin_mesh, skin_w = _prepare_skin_mesh_for_training(s, max_skin_verts=max_skin_verts)
            out.append(
                _make_skin_item_from_parts(
                    item_id=s.item_id,
                    slice_tag=s.slice_tag,
                    mesh=skin_mesh,
                    heads_world=s.gt_heads_world,
                    tails_world=s.gt_tails_world,
                    gt_weights_dense=skin_w,
                )
            )
            if (idx + 1) % 20 == 0 or idx + 1 == len(subset):
                print(
                    f"[3/3] Skin graph prep ({subset_name}): {idx + 1}/{len(subset)}",
                    flush=True,
                )
        return out

    tr_sk = _to_skin_items("train", train_s)
    va_sk = _to_skin_items("val", val_s)
    te_sk = _to_skin_items("test", test_s)
    print(f"[3/3] Training skin_weights_hcore ({skin_epochs} epochs)...", flush=True)
    skin_ckpt, skin_sha, skin_cfg, skin_metrics = _train_skin_weights(
        tr_sk,
        va_sk,
        te_sk,
        output_dir=output_dir,
        device=resolved_device,
        d_model=skin_d_model,
        epochs=skin_epochs,
        seed=seed,
        augment_skin=augment_skin,
        max_skin_verts=max_skin_verts,
    )
    print(
        f"[3/3] Done skin_weights_hcore: "
        f"deform_err={skin_metrics['deformation_error_mean']:.5f} "
        f"({skin_metrics['train_seconds']:.1f}s)",
        flush=True,
    )

    # 4. Register all three checkpoints in ModelRegistry (using relative checkpoint filenames)
    registry_path = output_dir / "registry.json"
    registry = ModelRegistry(registry_path)

    registry.register(
        ModelRegistryEntry(
            model_name="joint_predictor_hcore",
            model_version=model_version,
            task="auto_rig_joints",
            architecture="TransformerJointDecoderNet(pointnet2)",
            weights_path=joint_ckpt.name,
            weights_sha256=joint_sha,
            dataset_version=ds_ver,
            config=joint_cfg,
            config_hash=compute_config_hash(joint_cfg),
            git_commit=git_commit,
            metrics={
                "cd_j2j_mean": joint_metrics["cd_j2j_mean"],
                "mean_joint_l2": joint_metrics["mean_joint_l2"],
                "latency_ms_per_mesh": joint_metrics["latency_ms_per_mesh"],
            },
            license_notes=license_notes,
        )
    )
    registry.register(
        ModelRegistryEntry(
            model_name="roll_residual_hcore",
            model_version=model_version,
            task="auto_rig_roll_residual",
            architecture="RollResidualNet",
            weights_path=roll_ckpt.name,
            weights_sha256=roll_sha,
            dataset_version=ds_ver,
            config=roll_cfg,
            config_hash=compute_config_hash(roll_cfg),
            git_commit=git_commit,
            metrics={
                "mean_abs_roll_err_deg": roll_metrics["mean_abs_roll_err_deg"],
                "mean_frame_geodesic_deg": roll_metrics["mean_frame_geodesic_deg"],
                "latency_ms_per_mesh": roll_metrics["latency_ms_per_mesh"],
            },
            license_notes=license_notes,
        )
    )
    registry.register(
        ModelRegistryEntry(
            model_name="skin_weights_hcore",
            model_version=model_version,
            task="auto_rig_skin_weights",
            architecture="MeshGraphSkinWeightNet",
            weights_path=skin_ckpt.name,
            weights_sha256=skin_sha,
            dataset_version=ds_ver,
            config=skin_cfg,
            config_hash=compute_config_hash(skin_cfg),
            git_commit=git_commit,
            metrics={
                "weight_l1_mean": skin_metrics["weight_l1_mean"],
                "deformation_error_mean": skin_metrics["deformation_error_mean"],
                "latency_ms_per_mesh": skin_metrics["latency_ms_per_mesh"],
            },
            license_notes=license_notes,
        )
    )

    # 5. Shadow-mode integration check through gpu_worker.tasks.rigging
    print(
        f"[Shadow eval] Running pipeline comparison on {min(5, len(test_s))} held-out meshes...",
        flush=True,
    )
    shadow_results: list[dict[str, Any]] = []
    for sample in test_s[:5]:
        outcome = run_rigging_pipeline(
            sample.mesh,
            template="H-Core",
            rollout_mode="shadow",
            pose_suite="12_pose",
            registry_path=registry_path,
            device=str(resolved_device),
        )
        cmp = outcome.comparison
        shadow_results.append(
            {
                "item_id": sample.item_id,
                "served_path": outcome.served_path,
                "fallback_triggered": bool(cmp.fallback_triggered) if cmp is not None else False,
                "fallback_reason": cmp.fallback_reason if cmp is not None else None,
                "classical_deform_err": outcome.classical.mean_deform_error,
                "model_deform_err": outcome.model.mean_deform_error if outcome.model else None,
                "model_valid": outcome.model.validation.passed if outcome.model else False,
            }
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(resolved_device)) / (1024.0 * 1024.0)
        if resolved_device.type == "cuda"
        else 0.0
    )

    report = {
        "device": str(resolved_device),
        "peak_vram_mb": float(peak_vram_mb),
        "model_version": model_version,
        "dataset_version": ds_ver,
        "git_commit": git_commit,
        "license_notes": license_notes,
        "registry_path": str(registry_path),
        "corpus": {
            "discovered": len(records),
            "accepted": corpus_report.accepted_count,
            "rejected": corpus_report.rejected_count,
            "rejection_reasons": corpus_report.rejection_reasons,
            "split_counts": corpus_report.split_counts,
        },
        "warnings": warnings,
        "models": {
            "joint_predictor_hcore": {
                "weights_path": str(joint_ckpt),
                "sha256": joint_sha,
                "metrics": joint_metrics,
            },
            "roll_residual_hcore": {
                "weights_path": str(roll_ckpt),
                "sha256": roll_sha,
                "metrics": roll_metrics,
            },
            "skin_weights_hcore": {
                "weights_path": str(skin_ckpt),
                "sha256": skin_sha,
                "metrics": skin_metrics,
            },
        },
        "shadow_eval": shadow_results,
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return cast(dict[str, Any], report)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & register real-corpus H-Core auto-rigging models (safetensors)."
    )
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("ml/runs/real_rig_suite"))
    parser.add_argument("--licenses-ledger", type=Path, default=Path("docs/licenses.md"))
    parser.add_argument("--default-license", type=str, default="")
    parser.add_argument("--default-dataset", type=str, default="")
    parser.add_argument("--default-artist", type=str, default="")
    parser.add_argument("--model-version", type=str, default="0.1.0-real")
    parser.add_argument("--dataset-version", type=str, default=None)
    parser.add_argument("--joint-epochs", type=int, default=120)
    parser.add_argument("--roll-epochs", type=int, default=80)
    parser.add_argument("--skin-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model-points", type=int, default=2048)
    parser.add_argument("--max-skin-verts", type=int, default=4096)
    parser.add_argument("--no-skin-aug", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    report = train_real_rig_suite(
        corpus_dir=args.corpus_dir,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        licenses_ledger_path=args.licenses_ledger,
        default_license=args.default_license,
        default_dataset=args.default_dataset,
        default_artist=args.default_artist,
        model_version=args.model_version,
        dataset_version=args.dataset_version,
        joint_epochs=args.joint_epochs,
        roll_epochs=args.roll_epochs,
        skin_epochs=args.skin_epochs,
        batch_size=args.batch_size,
        model_points=args.model_points,
        max_skin_verts=args.max_skin_verts,
        augment_skin=not args.no_skin_aug,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

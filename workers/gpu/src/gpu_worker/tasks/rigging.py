"""GPU auto-rigging, shadow-mode evaluation, reweighting, and export Celery tasks (M8)."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import boto3
import numpy as np
import torch
from numpy.typing import NDArray
from opentelemetry import trace

from gpu_worker.celery_app import celery_app
from gpu_worker.models import (
    MeshGraphSkinWeightNet,
    ModelRegistry,
    RollResidualNet,
    TransformerJointDecoderNet,
    extract_bone_roll_features,
    predictions_to_hcore_rig,
)
from gpu_worker.observability import extract_trace_context
from gpu_worker.tasks.inference import ObjectStore, point_cloud_to_tensor, select_device
from meshcore.canonical import CanonicalMesh, CanonicalMeta, compute_canonical_hash
from meshcore.features import (
    apply_affine_points,
    build_mesh_graph,
    build_point_cloud,
    compute_unit_bbox_transform,
)
from meshcore.serializers import deserialize_canonical_bytes
from rigcore import (
    DEFORMATION_POSES_12,
    DEFORMATION_POSES_16,
    BoneRecord,
    DeformationSuiteReport,
    RetargetTarget,
    Rig,
    RigValidationReport,
    SparseSkinWeights,
    TemplateName,
    apply_rule_based_rolls,
    build_cached_mesh_features,
    compute_classical_skin_weights,
    export_skinned_glb,
    fit_template_joints_from_landmarks,
    mirror_skin_weights,
    refine_skin_weights,
    resolve_weights_from_cached_features,
    run_deformation_suite,
    validate_rig,
)

RolloutMode = Literal["classical", "shadow", "model"]
ModelRigPredictor = Callable[
    [CanonicalMesh, TemplateName],
    tuple[Rig, SparseSkinWeights, str],
]


@dataclass(frozen=True)
class RigPathResult:
    """Complete output of either the classical or learned auto-rigging execution path."""

    path_name: Literal["classical", "model"]
    rig: Rig
    weights: SparseSkinWeights
    validation: RigValidationReport
    deformation: DeformationSuiteReport
    mean_deform_error: float
    latency_ms: int
    model_version: str


@dataclass(frozen=True)
class ShadowComparison:
    """Side-by-side comparison metrics persisted for shadow promotion & rollback (P3-27)."""

    classical_validator_passed: bool
    model_validator_passed: bool
    classical_deform_error: float
    model_deform_error: float
    joint_cd_j2j: float
    classical_latency_ms: int
    model_latency_ms: int
    model_version: str
    fallback_triggered: bool
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "classical_validator_passed": self.classical_validator_passed,
            "model_validator_passed": self.model_validator_passed,
            "classical_deform_error": self.classical_deform_error,
            "model_deform_error": self.model_deform_error,
            "joint_cd_j2j": self.joint_cd_j2j,
            "classical_latency_ms": self.classical_latency_ms,
            "model_latency_ms": self.model_latency_ms,
            "model_version": self.model_version,
            "fallback_triggered": self.fallback_triggered,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class RigPipelineOutcome:
    """Final auto-rigging pipeline output obeying classical/shadow/model serving rules."""

    rollout_mode: RolloutMode
    served_path: Literal["classical", "model"]
    served: RigPathResult
    classical: RigPathResult
    model: RigPathResult | None
    comparison: ShadowComparison | None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rollout_mode": self.rollout_mode,
            "served_path": self.served_path,
            "validation": self.served.validation.to_dict(),
            "deformation": self.served.deformation.to_dict(),
            "mean_deform_error": self.served.mean_deform_error,
            "latency_ms": self.served.latency_ms,
            "model_version": self.served.model_version,
            "comparison": self.comparison.to_dict() if self.comparison is not None else None,
        }


def compute_deformation_error_score(report: DeformationSuiteReport) -> float:
    """Aggregate normalized deformation defect metric across poses (lower is better)."""
    if not report.poses:
        return 0.0
    pose_scores = [
        float(p.edge_stretch_p99) * 0.35
        + float(p.volume_change_ratio) * 0.45
        + float(p.new_self_intersection_ratio) * 4.0
        for p in report.poses
    ]
    return float(sum(pose_scores) / len(pose_scores))


def compute_joint_cd_j2j(rig_a: Rig, rig_b: Rig, bbox_diag: float) -> float:
    """Compute bbox-normalized bidirectional joint-center Chamfer distance (CD-J2J)."""
    pts_a = np.asarray(
        [[0.5 * (b.head[i] + b.tail[i]) for i in range(3)] for b in rig_a.bones],
        dtype=np.float64,
    )
    pts_b = np.asarray(
        [[0.5 * (b.head[i] + b.tail[i]) for i in range(3)] for b in rig_b.bones],
        dtype=np.float64,
    )
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=2))
    fwd = float(np.mean(np.min(dists, axis=1)))
    bwd = float(np.mean(np.min(dists, axis=0)))
    scale = max(float(bbox_diag), 1e-3)
    return 0.5 * (fwd + bwd) / scale


def estimate_humanoid_landmarks_from_mesh(
    mesh: CanonicalMesh,
) -> dict[str, tuple[float, float, float]]:
    """Derive 22 canonical humanoid landmarks geometrically for classical fallback fitting."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    vmin = np.min(verts, axis=0)
    vmax = np.max(verts, axis=0)
    span = np.maximum(vmax - vmin, np.array([0.2, 0.4, 0.15], dtype=np.float64))
    h = float(span[1])
    y0 = float(vmin[1])
    cx = float(0.5 * (vmin[0] + vmax[0]))
    cz = float(0.5 * (vmin[2] + vmax[2]))

    def _band_centroid(
        y_lo: float,
        y_hi: float,
        x_cond: Callable[[NDArray[np.float64]], NDArray[np.bool_]] | None = None,
        fallback: tuple[float, float, float] = (cx, y0 + 0.5 * h, cz),
    ) -> tuple[float, float, float]:
        mask = (verts[:, 1] >= y0 + y_lo * h) & (verts[:, 1] <= y0 + y_hi * h)
        if x_cond is not None:
            mask = mask & x_cond(verts[:, 0])
        pts = verts[mask]
        if pts.shape[0] == 0:
            return fallback
        c = np.mean(pts, axis=0)
        return (float(c[0]), float(c[1]), float(c[2]))

    pelvis = _band_centroid(0.47, 0.56, fallback=(cx, y0 + 0.52 * h, cz))
    mid_spine = _band_centroid(0.58, 0.68, fallback=(cx, y0 + 0.63 * h, cz))
    chest = _band_centroid(0.69, 0.78, fallback=(cx, y0 + 0.74 * h, cz))
    neck_base = _band_centroid(0.80, 0.86, fallback=(cx, y0 + 0.83 * h, cz))
    chin = (cx, y0 + 0.88 * h, cz + 0.08 * float(span[2]))
    head_top = (cx, float(vmax[1]) - 0.01 * h, cz)

    upper_mask = (verts[:, 1] >= y0 + 0.55 * h) & (verts[:, 1] <= y0 + 0.86 * h)
    upper_pts = verts[upper_mask] if np.any(upper_mask) else verts
    max_arm_x = float(np.max(np.abs(upper_pts[:, 0] - pelvis[0])))
    arm_reach = max(max_arm_x, 0.22 * h)

    shoulder_y = y0 + 0.80 * h
    shoulder_offset = min(0.11 * h, arm_reach * 0.30)
    elbow_offset = arm_reach * 0.56
    wrist_offset = arm_reach * 0.84
    tip_offset = arm_reach * 0.96

    shoulder_l_pt = (pelvis[0] + shoulder_offset, shoulder_y, pelvis[2])
    shoulder_r_pt = (pelvis[0] - shoulder_offset, shoulder_y, pelvis[2])

    # Adapt arm drop for A-pose when lateral outer wing sits lower than shoulder band
    left_outer = upper_pts[upper_pts[:, 0] > pelvis[0] + arm_reach * 0.72]
    right_outer = upper_pts[upper_pts[:, 0] < pelvis[0] - arm_reach * 0.72]
    arm_y_l = float(np.mean(left_outer[:, 1])) if left_outer.shape[0] > 0 else shoulder_y
    arm_y_r = float(np.mean(right_outer[:, 1])) if right_outer.shape[0] > 0 else shoulder_y
    arm_y_sym = 0.5 * (arm_y_l + arm_y_r)

    elbow_y = 0.5 * (shoulder_y + arm_y_sym)
    wrist_y = arm_y_sym + 0.1 * (shoulder_y - arm_y_sym)
    tip_y = arm_y_sym

    hip_l = _band_centroid(
        0.45,
        0.54,
        lambda x: x > pelvis[0] + 0.02 * h,
        fallback=(pelvis[0] + 0.06 * h, y0 + 0.50 * h, pelvis[2]),
    )
    hip_r = (2.0 * pelvis[0] - hip_l[0], hip_l[1], hip_l[2])
    knee_l = (hip_l[0], y0 + 0.27 * h, hip_l[2])
    knee_r = (hip_r[0], y0 + 0.27 * h, hip_r[2])
    ankle_l = (hip_l[0], y0 + 0.04 * h, hip_l[2])
    ankle_r = (hip_r[0], y0 + 0.04 * h, hip_r[2])
    toe_offset_z = max(0.06 * h, 0.25 * float(span[2]))
    toe_l = (ankle_l[0], y0 + 0.015 * h, ankle_l[2] + toe_offset_z)
    toe_r = (ankle_r[0], y0 + 0.015 * h, ankle_r[2] + toe_offset_z)

    return {
        "pelvis": pelvis,
        "mid_spine": mid_spine,
        "chest": chest,
        "neck_base": neck_base,
        "chin": chin,
        "head_top": head_top,
        "shoulder_L": shoulder_l_pt,
        "shoulder_R": shoulder_r_pt,
        "elbow_L": (pelvis[0] + elbow_offset, elbow_y, pelvis[2]),
        "elbow_R": (pelvis[0] - elbow_offset, elbow_y, pelvis[2]),
        "wrist_L": (pelvis[0] + wrist_offset, wrist_y, pelvis[2]),
        "wrist_R": (pelvis[0] - wrist_offset, wrist_y, pelvis[2]),
        "hand_tip_L": (pelvis[0] + tip_offset, tip_y, pelvis[2]),
        "hand_tip_R": (pelvis[0] - tip_offset, tip_y, pelvis[2]),
        "hip_L": hip_l,
        "hip_R": hip_r,
        "knee_L": knee_l,
        "knee_R": knee_r,
        "ankle_L": ankle_l,
        "ankle_R": ankle_r,
        "toe_L": toe_l,
        "toe_R": toe_r,
    }


def run_classical_rig_path(
    mesh: CanonicalMesh,
    *,
    template: TemplateName = "H-Core",
    landmarks: Mapping[str, tuple[float, float, float]] | None = None,
    pose_suite: Literal["12_pose", "16_pose"] = "16_pose",
) -> RigPathResult:
    """Execute deterministic classical baseline (landmark-template + capsule-heat weights)."""
    t0 = time.perf_counter_ns()
    resolved_landmarks = landmarks or estimate_humanoid_landmarks_from_mesh(mesh)
    rig = fit_template_joints_from_landmarks(
        resolved_landmarks,
        template=template,
        vertices=mesh.vertices,
        input_sha256=mesh.meta.sha256,
    )
    weights = compute_classical_skin_weights(mesh.vertices, mesh.faces, rig, max_influences=4)
    validation = validate_rig(
        rig,
        skin_weights=weights,
        vertices=mesh.vertices,
        faces=mesh.faces,
        export_mode=False,
    )
    poses = DEFORMATION_POSES_16 if pose_suite == "16_pose" else DEFORMATION_POSES_12
    deformation = run_deformation_suite(
        mesh.vertices,
        mesh.faces,
        rig,
        weights,
        poses=poses,
    )
    err = compute_deformation_error_score(deformation)
    latency_ms = max(0, (time.perf_counter_ns() - t0) // 1_000_000)
    return RigPathResult(
        path_name="classical",
        rig=rig,
        weights=weights,
        validation=validation,
        deformation=deformation,
        mean_deform_error=err,
        latency_ms=latency_ms,
        model_version="classical-baseline-1.0.0",
    )


def _cluster_proxy_mesh_for_skin_inference(
    mesh: CanonicalMesh,
    max_verts: int,
) -> tuple[CanonicalMesh, NDArray[np.int64]]:
    """Cluster a high-poly mesh to <= max_verts while preserving vertex-to-cluster mapping."""
    verts = mesh.vertices
    faces = mesh.faces
    v64 = verts.astype(np.float64)
    vmin = np.min(v64, axis=0)
    vmax = np.max(v64, axis=0)
    span = np.maximum(vmax - vmin, 1e-5)

    bins = max(8, round((max_verts * 2.0) ** (1.0 / 3.0) * 2.0))
    chosen_inv: NDArray[np.int64] | None = None
    chosen_counts: NDArray[np.int64] | None = None
    n_clusters = int(verts.shape[0])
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
        step = max(2, int(np.ceil(verts.shape[0] / max_verts)))
        chosen_inv = np.minimum(np.arange(verts.shape[0], dtype=np.int64) // step, max_verts - 1)
        n_clusters = int(chosen_inv.max()) + 1
        chosen_counts = np.bincount(chosen_inv, minlength=n_clusters)

    safe_counts = np.maximum(chosen_counts, 1)[:, None].astype(np.float64)
    new_verts64 = np.zeros((n_clusters, 3), dtype=np.float64)
    np.add.at(new_verts64, chosen_inv, v64)
    new_verts64 /= safe_counts
    new_verts = new_verts64.astype(np.float32)

    mapped_faces = chosen_inv[faces]
    valid_tri = (
        (mapped_faces[:, 0] != mapped_faces[:, 1])
        & (mapped_faces[:, 1] != mapped_faces[:, 2])
        & (mapped_faces[:, 0] != mapped_faces[:, 2])
    )
    new_faces = mapped_faces[valid_tri].astype(np.int32)
    if new_faces.shape[0] == 0:
        limit = min(n_clusters - 2, 16)
        new_faces = np.asarray(
            [[0, i + 1, i + 2] for i in range(max(limit, 0))],
            dtype=np.int32,
        )

    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if new_faces.shape[0] > 0:
        v0 = new_verts64[new_faces[:, 0]]
        v1 = new_verts64[new_faces[:, 1]]
        v2 = new_verts64[new_faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        f_len = np.linalg.norm(cross, axis=1, keepdims=True)
        f_norms = np.where(f_len > 1e-12, cross / np.maximum(f_len, 1e-12), up).astype(np.float32)
        v_acc = np.zeros_like(new_verts64, dtype=np.float64)
        np.add.at(v_acc, new_faces[:, 0], cross)
        np.add.at(v_acc, new_faces[:, 1], cross)
        np.add.at(v_acc, new_faces[:, 2], cross)
        v_len = np.linalg.norm(v_acc, axis=1, keepdims=True)
        v_norms = np.where(v_len > 1e-12, v_acc / np.maximum(v_len, 1e-12), up).astype(np.float32)
    else:
        f_norms = np.zeros((0, 3), dtype=np.float32)
        v_norms = np.tile(up.astype(np.float32), (n_clusters, 1))

    bmin = np.min(new_verts, axis=0)
    bmax = np.max(new_verts, axis=0)
    proxy = CanonicalMesh(
        vertices=new_verts,
        faces=new_faces,
        face_to_polygon=np.arange(new_faces.shape[0], dtype=np.int32),
        vertex_normals=v_norms,
        face_normals=f_norms,
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=CanonicalMeta(
            source_format=mesh.meta.source_format,
            units="meters",
            bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            topology_stats={"vertex_count": n_clusters, "face_count": int(new_faces.shape[0])},
        ),
    )
    proxy.meta.sha256 = compute_canonical_hash(proxy)
    return proxy, chosen_inv


def _project_joints_into_limb_interior(rig: Rig, mesh: CanonicalMesh) -> Rig:
    """Center floating limb joints (elbows, knees, ankles, toes) inside actual mesh tubes."""
    v64 = np.asarray(mesh.vertices, dtype=np.float64)
    if v64.shape[0] == 0:
        return rig

    tri_centers: NDArray[np.float64] | None = None
    f64: NDArray[np.float64] | None = None
    faces32 = np.asarray(mesh.faces, dtype=np.int32)
    raw_fn = np.asarray(mesh.face_normals, dtype=np.float64)
    if (
        faces32.ndim == 2
        and faces32.shape[0] > 0
        and faces32.shape[1] == 3
        and raw_fn.shape == (faces32.shape[0], 3)
    ):
        fn_lens = np.linalg.norm(raw_fn, axis=1, keepdims=True)
        valid_f = fn_lens[:, 0] > 1e-8
        if bool(np.any(valid_f)):
            vf = faces32[valid_f]
            tri_centers = np.mean(v64[vf], axis=1)
            f64 = raw_fn[valid_f] / fn_lens[valid_f]

    vmin = np.min(v64, axis=0)
    vmax = np.max(v64, axis=0)
    diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))
    h_span = float(max(vmax[1] - vmin[1], 1e-3))

    name_to_id = {b.name: idx for idx, b in enumerate(rig.bones)}
    heads = np.asarray([b.head for b in rig.bones], dtype=np.float64)
    tails = np.asarray([b.tail for b in rig.bones], dtype=np.float64)
    orig_heads = heads.copy()
    cx = (
        float(heads[name_to_id["hips"], 0])
        if "hips" in name_to_id
        else float(0.5 * (vmin[0] + vmax[0]))
    )

    def _is_outside_surface(pt: NDArray[np.float64]) -> bool:
        if bool(np.any(pt < vmin)) or bool(np.any(pt > vmax)):
            return True
        if tri_centers is not None and f64 is not None:
            f_dists_sq = np.sum((tri_centers - pt[None, :]) ** 2, axis=1)
            best_f = int(np.argmin(f_dists_sq))
            signed_dot = float(np.dot(tri_centers[best_f] - pt, f64[best_f]))
            return signed_dot < -0.002 * diag
        dists_sq = np.sum((v64 - pt[None, :]) ** 2, axis=1)
        min_dist = math.sqrt(float(np.min(dists_sq)))
        return min_dist > 0.18 * diag

    def _surface_pocket_centroid(
        pt: NDArray[np.float64],
        side_sign: int = 0,
    ) -> NDArray[np.float64]:
        pool = v64
        if side_sign > 0:
            sub = v64[v64[:, 0] > cx + 0.002 * diag]
            if sub.shape[0] >= 4:
                pool = sub
        elif side_sign < 0:
            sub = v64[v64[:, 0] < cx - 0.002 * diag]
            if sub.shape[0] >= 4:
                pool = sub

        dists_sq = np.sum((pool - pt[None, :]) ** 2, axis=1)
        p_near = pool[int(np.argmin(dists_sq))]
        near_d = np.linalg.norm(pool - p_near[None, :], axis=1)
        pocket = pool[near_d <= 0.045 * diag]
        return np.mean(pocket, axis=0) if pocket.shape[0] >= 3 else p_near

    def _move_head_keep_len(idx: int, new_h: NDArray[np.float64]) -> None:
        vec = tails[idx] - heads[idx]
        if float(np.linalg.norm(vec)) < 1e-3:
            vec = np.array([0.0, 1e-2, 0.0], dtype=np.float64)
        heads[idx] = new_h
        tails[idx] = new_h + vec
        parent_name = rig.bones[idx].parent
        if parent_name is not None and parent_name in name_to_id:
            p_idx = name_to_id[parent_name]
            if (
                float(np.linalg.norm(tails[p_idx] - orig_heads[idx])) <= 1e-4
                and float(np.linalg.norm(new_h - heads[p_idx])) >= 1e-3
            ):
                tails[p_idx] = new_h

    # Step A: Project out-of-surface anchor/core joints onto local tube centroids
    anchor_bones: tuple[tuple[str, int], ...] = (
        ("hips", 0),
        ("chest", 0),
        ("head", 0),
        ("upper_arm_L", 1),
        ("upper_arm_R", -1),
        ("hand_L", 1),
        ("hand_R", -1),
        ("upper_leg_L", 1),
        ("upper_leg_R", -1),
    )
    for b_name, side_sign in anchor_bones:
        idx = name_to_id.get(b_name)
        if idx is not None and _is_outside_surface(heads[idx]):
            _move_head_keep_len(idx, _surface_pocket_centroid(heads[idx], side_sign=side_sign))

    any_toe_outside = any(
        (f"toe_{s}" in name_to_id) and _is_outside_surface(heads[name_to_id[f"toe_{s}"]])
        for s in ("L", "R")
    )

    for side, s_sign in (("L", 1), ("R", -1)):
        sh_idx = name_to_id.get(f"shoulder_{side}")
        ua_idx = name_to_id.get(f"upper_arm_{side}")
        la_idx = name_to_id.get(f"lower_arm_{side}")
        ha_idx = name_to_id.get(f"hand_{side}")

        if (
            sh_idx is not None
            and ua_idx is not None
            and float(np.linalg.norm(heads[ua_idx] - heads[sh_idx])) >= 1e-3
        ):
            tails[sh_idx] = heads[ua_idx]

        # Step B: Arm-corridor elbow centering when elbow floats outside arm volume
        if (
            ua_idx is not None
            and la_idx is not None
            and ha_idx is not None
            and _is_outside_surface(heads[la_idx])
        ):
            arm_mask = v64[:, 0] > cx if s_sign > 0 else v64[:, 0] < cx
            arm_pts = v64[arm_mask] if int(np.sum(arm_mask)) >= 8 else v64
            s0 = heads[ua_idx]
            s1 = heads[ha_idx]
            seg = s1 - s0
            seg_sq = float(np.dot(seg, seg))
            if seg_sq > 1e-6:
                t_arm = ((arm_pts - s0[None, :]) @ seg) / seg_sq
                proj_arm = s0[None, :] + t_arm[:, None] * seg[None, :]
                perp_arm = np.linalg.norm(arm_pts - proj_arm, axis=1)
                e_mask = (t_arm >= 0.40) & (t_arm <= 0.60) & (perp_arm <= 0.085 * diag)
                if int(np.sum(e_mask)) >= 4:
                    heads[la_idx] = np.mean(arm_pts[e_mask], axis=0)
                else:
                    centroid = _surface_pocket_centroid(heads[la_idx], side_sign=s_sign)
                    _move_head_keep_len(la_idx, centroid)
            if float(np.linalg.norm(heads[la_idx] - heads[ua_idx])) >= 1e-3:
                tails[ua_idx] = heads[la_idx]
            if float(np.linalg.norm(heads[ha_idx] - heads[la_idx])) >= 1e-3:
                tails[la_idx] = heads[ha_idx]

        # Step C: Splayed-leg ankle, knee, and toe centering on limb tubes
        ul_idx = name_to_id.get(f"upper_leg_{side}")
        ll_idx = name_to_id.get(f"lower_leg_{side}")
        ft_idx = name_to_id.get(f"foot_{side}")
        to_idx = name_to_id.get(f"toe_{side}")

        leg_mask = (
            v64[:, 0] > cx + 0.005 * diag if s_sign > 0 else v64[:, 0] < cx - 0.005 * diag
        )
        leg_pts = v64[leg_mask] if int(np.sum(leg_mask)) >= 8 else v64

        ankle_moved = False
        if ul_idx is not None and ft_idx is not None:
            y_lo = vmin[1] + 0.025 * h_span
            y_hi = vmin[1] + 0.09 * h_span
            band_mask = (leg_pts[:, 1] >= y_lo) & (leg_pts[:, 1] <= y_hi)
            if int(np.sum(band_mask)) >= 4:
                band_pts = leg_pts[band_mask]
                ref_xz = 0.5 * (heads[ul_idx, [0, 2]] + heads[ft_idx, [0, 2]])
                horiz_d = np.hypot(band_pts[:, 0] - ref_xz[0], band_pts[:, 2] - ref_xz[1])
                near_band = band_pts[horiz_d <= 0.14 * diag]
                ank_pts = near_band if near_band.shape[0] >= 4 else band_pts
                band_x_span = float(np.max(ank_pts[:, 0]) - np.min(ank_pts[:, 0]))
                ank_y = float(
                    np.clip(heads[ft_idx, 1], vmin[1] + 0.035 * h_span, vmin[1] + 0.085 * h_span)
                )
                c_ank = np.array(
                    [float(np.mean(ank_pts[:, 0])), ank_y, float(np.mean(ank_pts[:, 2]))],
                    dtype=np.float64,
                )
                xz_dist = float(np.hypot(heads[ft_idx, 0] - c_ank[0], heads[ft_idx, 2] - c_ank[2]))
                if _is_outside_surface(heads[ft_idx]) or (
                    band_x_span <= 0.16 * diag and xz_dist > 0.015 * diag
                ):
                    heads[ft_idx] = c_ank
                    ankle_moved = True

        knee_moved = False
        if (
            ul_idx is not None
            and ll_idx is not None
            and ft_idx is not None
            and _is_outside_surface(heads[ll_idx])
        ):
            h0 = heads[ul_idx]
            f1 = heads[ft_idx]
            leg_seg = f1 - h0
            leg_sq = float(np.dot(leg_seg, leg_seg))
            if leg_sq > 1e-6:
                t_leg = ((leg_pts - h0[None, :]) @ leg_seg) / leg_sq
                proj_leg = h0[None, :] + t_leg[:, None] * leg_seg[None, :]
                perp_leg = np.linalg.norm(leg_pts - proj_leg, axis=1)
                k_mask = (t_leg >= 0.42) & (t_leg <= 0.58) & (perp_leg <= 0.095 * diag)
                if int(np.sum(k_mask)) >= 4:
                    heads[ll_idx] = np.mean(leg_pts[k_mask], axis=0)
                    knee_moved = True
        if (
            knee_moved
            and ul_idx is not None
            and ll_idx is not None
            and float(np.linalg.norm(heads[ll_idx] - heads[ul_idx])) >= 1e-3
        ):
            tails[ul_idx] = heads[ll_idx]
        if (
            (ankle_moved or knee_moved)
            and ll_idx is not None
            and ft_idx is not None
            and float(np.linalg.norm(heads[ft_idx] - heads[ll_idx])) >= 1e-3
        ):
            tails[ll_idx] = heads[ft_idx]

        if ft_idx is not None and to_idx is not None and any_toe_outside:
            toe_mask = (
                (leg_pts[:, 1] <= vmin[1] + 0.055 * h_span)
                & (leg_pts[:, 2] >= heads[ft_idx, 2] - 0.01 * diag)
            )
            if int(np.sum(toe_mask)) >= 4:
                t_pts = leg_pts[toe_mask]
                max_z = float(np.max(t_pts[:, 2]))
                reach = max_z - float(heads[ft_idx, 2])
                if reach >= 0.015 * diag:
                    mean_x = float(np.mean(t_pts[:, 0]))
                    heads[to_idx] = np.array(
                        [mean_x, vmin[1] + 0.02 * h_span, heads[ft_idx, 2] + 0.52 * reach],
                        dtype=np.float64,
                    )
                    toe_len = float(np.clip(0.35 * reach, 0.015 * h_span, 0.055 * h_span))
                    tails[to_idx] = np.array(
                        [mean_x, vmin[1] + 0.014 * h_span, heads[to_idx, 2] + toe_len],
                        dtype=np.float64,
                    )
        if (
            ft_idx is not None
            and to_idx is not None
            and (ankle_moved or any_toe_outside)
            and float(np.linalg.norm(heads[to_idx] - heads[ft_idx])) >= 1e-3
        ):
            tails[ft_idx] = heads[to_idx]

    # Bilateral leaf-bone tail length parity guard
    for left_name, right_name in (("toe_L", "toe_R"), ("hand_L", "hand_R")):
        l_idx = name_to_id.get(left_name)
        r_idx = name_to_id.get(right_name)
        if l_idx is None or r_idx is None:
            continue
        vec_l = tails[l_idx] - heads[l_idx]
        vec_r = tails[r_idx] - heads[r_idx]
        len_l = float(np.linalg.norm(vec_l))
        len_r = float(np.linalg.norm(vec_r))
        if (
            len_l >= 1e-4
            and len_r >= 1e-4
            and max(len_l, len_r) / max(min(len_l, len_r), 1e-6) > 1.4
        ):
            target_len = 0.5 * (len_l + len_r)
            tails[l_idx] = heads[l_idx] + (vec_l / len_l) * target_len
            tails[r_idx] = heads[r_idx] + (vec_r / len_r) * target_len

    # Step D: Guarantee non-degenerate bone lengths >= 1e-3 across all bones
    for idx in range(len(rig.bones)):
        if float(np.linalg.norm(tails[idx] - heads[idx])) < 1e-3:
            tails[idx] = heads[idx] + np.array([0.0, 1e-2, 0.0], dtype=np.float64)

    return rig.model_copy(
        update={
            "bones": [
                BoneRecord(
                    id=b.id,
                    name=b.name,
                    parent=b.parent,
                    head=(float(heads[idx, 0]), float(heads[idx, 1]), float(heads[idx, 2])),
                    tail=(float(tails[idx, 0]), float(tails[idx, 1]), float(tails[idx, 2])),
                    roll_deg=b.roll_deg,
                    confidence=b.confidence,
                )
                for idx, b in enumerate(rig.bones)
            ]
        }
    )


def _snap_out_of_bounds_joints_to_volume(
    rig: Rig,
    vertices: NDArray[np.float32] | NDArray[np.float64],
) -> Rig:
    """Compatibility wrapper forwarding to _project_joints_into_limb_interior."""
    v32 = np.asarray(vertices, dtype=np.float32)
    if v32.shape[0] == 0:
        return rig
    bmin = np.min(v32, axis=0)
    bmax = np.max(v32, axis=0)
    zeros_n = np.zeros((v32.shape[0], 3), dtype=np.float32)
    dummy_faces = (
        np.zeros((1, 3), dtype=np.int32)
        if v32.shape[0] >= 3
        else np.zeros((0, 3), dtype=np.int32)
    )
    dummy_mesh = CanonicalMesh(
        vertices=v32,
        faces=dummy_faces,
        face_to_polygon=np.zeros((dummy_faces.shape[0],), dtype=np.int32),
        vertex_normals=zeros_n,
        face_normals=np.zeros((dummy_faces.shape[0], 3), dtype=np.float32),
        transform_to_source=np.eye(4, dtype=np.float64),
        meta=CanonicalMeta(
            source_format="glb",
            units="meters",
            bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        ),
    )
    return _project_joints_into_limb_interior(rig, dummy_mesh)


def _run_registry_model_predictor(
    mesh: CanonicalMesh,
    template: TemplateName,
    *,
    registry_path: Path,
    device: str = "auto",
) -> tuple[Rig, SparseSkinWeights, str]:
    """Load checksum-verified safetensors models for joints, rolls, and skin weights."""
    del template  # Learned MVP registry targets H-Core (24 joints)
    torch_device = select_device(device)
    registry = ModelRegistry(registry_path)

    joint_entry = registry.get("joint_predictor_hcore")
    skin_entry = registry.get("skin_weights_hcore")

    roll_entry = None
    try:
        roll_entry = registry.get("roll_residual_hcore")
    except KeyError:
        roll_entry = None

    model_pts = int(joint_entry.config.get("model_points", 512))
    pc = build_point_cloud(mesh, num_points=model_pts, seed=0)
    x_pc = point_cloud_to_tensor(pc, device=torch_device)
    tf = compute_unit_bbox_transform(mesh.vertices.astype(np.float64))

    joint_model = TransformerJointDecoderNet(
        backbone="pointnet2",
        in_channels=8,
        d_model=int(joint_entry.config.get("d_model", 128)),
    ).to(torch_device)
    joint_model.load_state_dict(registry.load_weights(joint_entry, device=str(torch_device)))
    joint_model.eval()

    skin_model = MeshGraphSkinWeightNet(
        node_in_dim=9,
        edge_in_dim=5,
        num_bones=24,
        d_model=int(skin_entry.config.get("d_model", 64)),
    ).to(torch_device)
    skin_model.load_state_dict(registry.load_weights(skin_entry, device=str(torch_device)))
    skin_model.eval()

    amp_ctx: Any = (
        torch.amp.autocast_mode.autocast("cuda", enabled=True)
        if torch_device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode(), amp_ctx:
        pred_h_norm, pred_t_norm, conf_logits = joint_model(x_pc)
        conf_probs = torch.sigmoid(conf_logits.squeeze(0))

    rig = predictions_to_hcore_rig(
        pred_h_norm.squeeze(0),
        pred_t_norm.squeeze(0),
        conf_probs,
        tf.inverse_transform,
        model_name=joint_entry.model_name,
        model_version=joint_entry.model_version,
        input_sha256=mesh.meta.sha256,
    )
    rig = _project_joints_into_limb_interior(rig, mesh)
    rig = apply_rule_based_rolls(rig)

    if roll_entry is not None:
        roll_model = RollResidualNet(
            num_bones=24,
            d_model=int(roll_entry.config.get("d_model", 96)),
        ).to(torch_device)
        roll_model.load_state_dict(registry.load_weights(roll_entry, device=str(torch_device)))
        roll_model.eval()
        heads_arr = np.asarray([b.head for b in rig.bones], dtype=np.float64)
        tails_arr = np.asarray([b.tail for b in rig.bones], dtype=np.float64)
        rule_rolls = np.asarray([b.roll_deg for b in rig.bones], dtype=np.float64)
        heads_n = apply_affine_points(heads_arr, pc.forward_transform)
        tails_n = apply_affine_points(tails_arr, pc.forward_transform)
        bf, gf = extract_bone_roll_features(
            heads_n,
            tails_n,
            rule_rolls,
            points_xyz=pc.xyz,
            points_normals=pc.normals,
        )
        with torch.inference_mode(), amp_ctx:
            pred_rolls, _, _ = roll_model(
                torch.from_numpy(bf).unsqueeze(0).to(torch_device),
                torch.from_numpy(gf).unsqueeze(0).to(torch_device),
                torch.from_numpy(rule_rolls.astype(np.float32)).unsqueeze(0).to(torch_device),
            )
        rolls_np = pred_rolls.squeeze(0).detach().cpu().numpy()
        rig = rig.model_copy(
            update={
                "bones": [
                    BoneRecord(
                        id=b.id,
                        name=b.name,
                        parent=b.parent,
                        head=b.head,
                        tail=b.tail,
                        roll_deg=float(rolls_np[b.id]),
                        confidence=b.confidence,
                    )
                    for b in rig.bones
                ]
            }
        )

    max_skin_verts = int(skin_entry.config.get("max_skin_verts", 4096))
    inv_map: NDArray[np.int64] | None = None
    if int(mesh.vertices.shape[0]) > max_skin_verts:
        skin_mesh, inv_map = _cluster_proxy_mesh_for_skin_inference(mesh, max_skin_verts)
    else:
        skin_mesh = mesh

    mg = build_mesh_graph(skin_mesh, knn_k=8, seed=0)
    heads_norm = (
        np.hstack(
            [
                np.asarray([b.head for b in rig.bones], dtype=np.float64),
                np.ones((len(rig.bones), 1), dtype=np.float64),
            ]
        )
        @ mg.forward_transform.T
    )[:, :3]
    tails_norm = (
        np.hstack(
            [
                np.asarray([b.tail for b in rig.bones], dtype=np.float64),
                np.ones((len(rig.bones), 1), dtype=np.float64),
            ]
        )
        @ mg.forward_transform.T
    )[:, :3]
    name_to_id = {b.name: b.id for b in rig.bones}
    parent_idx = np.asarray(
        [name_to_id[b.parent] if b.parent is not None else -1 for b in rig.bones],
        dtype=np.int64,
    )

    with torch.inference_mode(), amp_ctx:
        dense_w, _ = skin_model(
            torch.from_numpy(mg.node_features).to(torch_device),
            torch.from_numpy(mg.edge_index.astype(np.int64)).to(torch_device),
            torch.from_numpy(mg.edge_features).to(torch_device),
            torch.from_numpy(heads_norm.astype(np.float32)).to(torch_device),
            torch.from_numpy(tails_norm.astype(np.float32)).to(torch_device),
            torch.from_numpy(parent_idx).to(torch_device),
        )
    dense_np = dense_w.detach().cpu().numpy().astype(np.float64)
    if inv_map is not None:
        dense_np = dense_np[inv_map]
    sparse_weights = refine_skin_weights(
        dense_np,
        mesh.faces,
        vertices=mesh.vertices,
        max_influences=4,
        smooth_iters=2 if inv_map is not None else 1,
    )
    version_tag = f"{joint_entry.model_version}+{skin_entry.model_version}"
    return rig, sparse_weights, version_tag


def run_rigging_pipeline(
    mesh: CanonicalMesh,
    *,
    template: TemplateName = "H-Core",
    rollout_mode: RolloutMode = "shadow",
    landmarks: Mapping[str, tuple[float, float, float]] | None = None,
    pose_suite: Literal["12_pose", "16_pose"] = "16_pose",
    registry_path: Path | None = None,
    model_predictor: ModelRigPredictor | None = None,
    device: str = "auto",
) -> RigPipelineOutcome:
    """Run classical baseline + optional shadow/model path with automatic safe fallback."""
    classical = run_classical_rig_path(
        mesh,
        template=template,
        landmarks=landmarks,
        pose_suite=pose_suite,
    )
    if rollout_mode == "classical":
        return RigPipelineOutcome(
            rollout_mode="classical",
            served_path="classical",
            served=classical,
            classical=classical,
            model=None,
            comparison=None,
        )

    model_res: RigPathResult | None = None
    fallback_triggered = False
    fallback_reason: str | None = None

    t0_mdl = time.perf_counter_ns()
    try:
        if model_predictor is not None:
            mdl_rig, mdl_weights, mdl_ver = model_predictor(mesh, template)
        elif registry_path is not None:
            mdl_rig, mdl_weights, mdl_ver = _run_registry_model_predictor(
                mesh,
                template,
                registry_path=registry_path,
                device=device,
            )
        else:
            raise FileNotFoundError("No model registry or predictor configured for model path.")

        mdl_val = validate_rig(
            mdl_rig,
            skin_weights=mdl_weights,
            vertices=mesh.vertices,
            faces=mesh.faces,
            export_mode=False,
        )
        poses = DEFORMATION_POSES_16 if pose_suite == "16_pose" else DEFORMATION_POSES_12
        mdl_deform = run_deformation_suite(
            mesh.vertices,
            mesh.faces,
            mdl_rig,
            mdl_weights,
            poses=poses,
        )
        mdl_err = compute_deformation_error_score(mdl_deform)
        mdl_latency = max(0, (time.perf_counter_ns() - t0_mdl) // 1_000_000)
        model_res = RigPathResult(
            path_name="model",
            rig=mdl_rig,
            weights=mdl_weights,
            validation=mdl_val,
            deformation=mdl_deform,
            mean_deform_error=mdl_err,
            latency_ms=mdl_latency,
            model_version=mdl_ver,
        )
    except Exception as exc:
        fallback_triggered = True
        fallback_reason = f"Model execution failed: {exc}"

    vmin = np.min(mesh.vertices.astype(np.float64), axis=0)
    vmax = np.max(mesh.vertices.astype(np.float64), axis=0)
    diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))

    if model_res is None:
        comparison = ShadowComparison(
            classical_validator_passed=classical.validation.passed,
            model_validator_passed=False,
            classical_deform_error=classical.mean_deform_error,
            model_deform_error=classical.mean_deform_error,
            joint_cd_j2j=0.0,
            classical_latency_ms=classical.latency_ms,
            model_latency_ms=0,
            model_version="unavailable",
            fallback_triggered=True,
            fallback_reason=fallback_reason,
        )
        return RigPipelineOutcome(
            rollout_mode=rollout_mode,
            served_path="classical",
            served=classical,
            classical=classical,
            model=None,
            comparison=comparison,
        )

    cd_j2j = (
        compute_joint_cd_j2j(classical.rig, model_res.rig, diag)
        if len(classical.rig.bones) == len(model_res.rig.bones)
        else 0.0
    )

    if rollout_mode == "shadow":
        comparison = ShadowComparison(
            classical_validator_passed=classical.validation.passed,
            model_validator_passed=model_res.validation.passed,
            classical_deform_error=classical.mean_deform_error,
            model_deform_error=model_res.mean_deform_error,
            joint_cd_j2j=cd_j2j,
            classical_latency_ms=classical.latency_ms,
            model_latency_ms=model_res.latency_ms,
            model_version=model_res.model_version,
            fallback_triggered=False,
            fallback_reason=None,
        )
        return RigPipelineOutcome(
            rollout_mode="shadow",
            served_path="classical",
            served=classical,
            classical=classical,
            model=model_res,
            comparison=comparison,
        )

    # rollout_mode == "model": serve learned model ONLY when all validators pass; else fall back.
    if model_res.validation.passed:
        served = model_res
        served_path: Literal["classical", "model"] = "model"
    else:
        served = classical
        served_path = "classical"
        fallback_triggered = True
        fallback_reason = (
            "Model rig failed validator checks: " + ", ".join(model_res.validation.failed_codes)
        )

    comparison = ShadowComparison(
        classical_validator_passed=classical.validation.passed,
        model_validator_passed=model_res.validation.passed,
        classical_deform_error=classical.mean_deform_error,
        model_deform_error=model_res.mean_deform_error,
        joint_cd_j2j=cd_j2j,
        classical_latency_ms=classical.latency_ms,
        model_latency_ms=model_res.latency_ms,
        model_version=model_res.model_version,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
    )
    return RigPipelineOutcome(
        rollout_mode="model",
        served_path=served_path,
        served=served,
        classical=classical,
        model=model_res,
        comparison=comparison,
    )


def _default_s3_client() -> ObjectStore:
    return cast(
        ObjectStore,
        boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        ),
    )


def _resolve_bucket(bucket: str | None) -> str:
    if bucket is not None:
        return bucket
    env_bucket = os.getenv("S3_BUCKET")
    return env_bucket if env_bucket else "ai3d-assets"


def _fetch_canonical_mesh(
    *,
    s3_client: ObjectStore,
    bucket: str,
    canonical_npz_key: str,
    canonical_json_key: str,
) -> CanonicalMesh:
    npz_bytes = s3_client.get_object(Bucket=bucket, Key=canonical_npz_key)["Body"].read()
    json_bytes = s3_client.get_object(Bucket=bucket, Key=canonical_json_key)["Body"].read()
    return deserialize_canonical_bytes(npz_bytes=npz_bytes, json_bytes=json_bytes)


@celery_app.task(name="gpu_worker.tasks.rigging.auto_rig_asset", bind=True)  # type: ignore[untyped-decorator]
def auto_rig_asset(
    self: Any,
    *,
    job_id: str,
    rig_id: str,
    asset_id: str,
    asset_version_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    template: TemplateName = "H-Core",
    rollout_mode: RolloutMode = "shadow",
    bucket: str | None = None,
    trace_headers: dict[str, str] | None = None,
    s3_client: ObjectStore | None = None,
) -> dict[str, Any]:
    """Celery task executing classical + shadow/model auto-rigging on CanonicalMesh."""
    del asset_id, asset_version_id
    ctx = extract_trace_context(trace_headers or getattr(self.request, "headers", None))
    tracer = trace.get_tracer(__name__)
    target_bucket = _resolve_bucket(bucket)
    store = s3_client or _default_s3_client()

    with tracer.start_as_current_span("gpu.auto_rig_asset", context=ctx):
        mesh = _fetch_canonical_mesh(
            s3_client=store,
            bucket=target_bucket,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
        )
        reg_raw = os.getenv("MODEL_REGISTRY_PATH", "").strip()
        reg_path = Path(reg_raw) if reg_raw else None
        outcome = run_rigging_pipeline(
            mesh,
            template=template,
            rollout_mode=rollout_mode,
            registry_path=reg_path if (reg_path is not None and reg_path.exists()) else None,
            device=os.getenv("RIG_INFERENCE_DEVICE", "auto"),
        )
        base_dir = canonical_npz_key.rsplit("/", 1)[0]
        rig_json_key = f"{base_dir}/rigs/{rig_id}/rig.json"
        store.put_object(
            Bucket=target_bucket,
            Key=rig_json_key,
            Body=outcome.served.rig.model_dump_json(indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        summary = outcome.to_summary_dict()
        summary["job_id"] = job_id
        summary["rig_id"] = rig_id
        summary["rig_json_key"] = rig_json_key
        summary["rig_bones"] = len(outcome.served.rig.bones)
        return summary


@celery_app.task(name="gpu_worker.tasks.rigging.reweight_rig", bind=True)  # type: ignore[untyped-decorator]
def reweight_rig(
    self: Any,
    *,
    job_id: str,
    rig_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    rig_json: dict[str, Any],
    smooth_iterations: int = 3,
    mirror_direction: Literal["none", "L_to_R", "R_to_L"] = "none",
    bucket: str | None = None,
    trace_headers: dict[str, str] | None = None,
    s3_client: ObjectStore | None = None,
) -> dict[str, Any]:
    """Celery task re-solving weights from cached mesh features after joint edits."""
    ctx = extract_trace_context(trace_headers or getattr(self.request, "headers", None))
    tracer = trace.get_tracer(__name__)
    target_bucket = _resolve_bucket(bucket)
    store = s3_client or _default_s3_client()

    with tracer.start_as_current_span("gpu.reweight_rig", context=ctx):
        mesh = _fetch_canonical_mesh(
            s3_client=store,
            bucket=target_bucket,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
        )
        rig = Rig.model_validate(rig_json)
        cached = build_cached_mesh_features(mesh.vertices, mesh.faces)
        weights = resolve_weights_from_cached_features(
            cached,
            rig,
            max_influences=4,
            smooth_iters=smooth_iterations,
        )
        if mirror_direction != "none":
            weights = mirror_skin_weights(weights, mesh.vertices, rig, direction=mirror_direction)
        validation = validate_rig(
            rig,
            skin_weights=weights,
            vertices=mesh.vertices,
            faces=mesh.faces,
        )
        return {
            "job_id": job_id,
            "rig_id": rig_id,
            "validation": validation.to_dict(),
            "vertex_count": weights.num_vertices,
        }


@celery_app.task(name="gpu_worker.tasks.rigging.run_rig_deformation_tests", bind=True)  # type: ignore[untyped-decorator]
def run_rig_deformation_tests(
    self: Any,
    *,
    job_id: str,
    rig_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    rig_json: dict[str, Any],
    pose_suite: Literal["12_pose", "16_pose"] = "16_pose",
    bucket: str | None = None,
    trace_headers: dict[str, str] | None = None,
    s3_client: ObjectStore | None = None,
) -> dict[str, Any]:
    """Celery task running 12-pose or 16-pose LBS deformation regression tests."""
    ctx = extract_trace_context(trace_headers or getattr(self.request, "headers", None))
    tracer = trace.get_tracer(__name__)
    target_bucket = _resolve_bucket(bucket)
    store = s3_client or _default_s3_client()

    with tracer.start_as_current_span("gpu.run_rig_deformation_tests", context=ctx):
        mesh = _fetch_canonical_mesh(
            s3_client=store,
            bucket=target_bucket,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
        )
        rig = Rig.model_validate(rig_json)
        weights = compute_classical_skin_weights(mesh.vertices, mesh.faces, rig, max_influences=4)
        poses = DEFORMATION_POSES_16 if pose_suite == "16_pose" else DEFORMATION_POSES_12
        report = run_deformation_suite(mesh.vertices, mesh.faces, rig, weights, poses=poses)
        return {
            "job_id": job_id,
            "rig_id": rig_id,
            "pose_suite": pose_suite,
            "deformation": report.to_dict(),
        }


@celery_app.task(name="gpu_worker.tasks.rigging.export_rig_asset", bind=True)  # type: ignore[untyped-decorator]
def export_rig_asset(
    self: Any,
    *,
    job_id: str,
    rig_id: str,
    canonical_npz_key: str,
    canonical_json_key: str,
    rig_json: dict[str, Any],
    target: Literal["blender", "unity", "unreal", "canonical"] = "blender",
    bucket: str | None = None,
    trace_headers: dict[str, str] | None = None,
    s3_client: ObjectStore | None = None,
) -> dict[str, Any]:
    """Celery task exporting validated skinned GLB for Blender/Unity/Unreal."""
    ctx = extract_trace_context(trace_headers or getattr(self.request, "headers", None))
    tracer = trace.get_tracer(__name__)
    target_bucket = _resolve_bucket(bucket)
    store = s3_client or _default_s3_client()

    with tracer.start_as_current_span("gpu.export_rig_asset", context=ctx):
        mesh = _fetch_canonical_mesh(
            s3_client=store,
            bucket=target_bucket,
            canonical_npz_key=canonical_npz_key,
            canonical_json_key=canonical_json_key,
        )
        rig = Rig.model_validate(rig_json)
        weights = compute_classical_skin_weights(
            mesh.vertices, mesh.faces, rig, max_influences=4
        ).prepare_export_weights(max_influences=4, prune_threshold=0.01)
        validation = validate_rig(
            rig,
            skin_weights=weights,
            vertices=mesh.vertices,
            faces=mesh.faces,
            export_mode=True,
        )
        if not validation.passed:
            raise ValueError(
                f"Cannot export invalid rig {rig_id}: {', '.join(validation.failed_codes)}"
            )

        target_naming: RetargetTarget = (
            "rigify"
            if target == "blender"
            else (
                "unity"
                if target == "unity"
                else ("unreal" if target == "unreal" else "canonical")
            )
        )
        base_dir = canonical_npz_key.rsplit("/", 1)[0]
        export_key = f"{base_dir}/rigs/{rig_id}/export_{target}.glb"
        glb_bytes = export_skinned_glb(
            mesh.vertices,
            mesh.faces,
            rig,
            weights,
            target_naming=target_naming,
        )
        store.put_object(
            Bucket=target_bucket,
            Key=export_key,
            Body=glb_bytes,
            ContentType="model/gltf-binary",
        )
        return {
            "job_id": job_id,
            "rig_id": rig_id,
            "target": target,
            "export_key": export_key,
        }


__all__ = [
    "ModelRigPredictor",
    "RigPathResult",
    "RigPipelineOutcome",
    "RolloutMode",
    "ShadowComparison",
    "auto_rig_asset",
    "compute_deformation_error_score",
    "compute_joint_cd_j2j",
    "estimate_humanoid_landmarks_from_mesh",
    "export_rig_asset",
    "reweight_rig",
    "run_classical_rig_path",
    "run_rig_deformation_tests",
    "run_rigging_pipeline",
]

"""12-pose LBS deformation test suite and headless pose-strip PNG renderer (P3-05, P3-19)."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from rigcore.schema import Rig, SparseSkinWeights

PoseRotations = Mapping[str, tuple[float, float, float]]

# 12 canonical diagnostic deformation poses covering shoulders, elbows, hips, knees, spine, neck.
DEFORMATION_POSES_12: dict[str, dict[str, tuple[float, float, float]]] = {
    "arm_raise_L": {"upper_arm_L": (0.0, 0.0, 65.0), "shoulder_L": (0.0, 0.0, 15.0)},
    "arm_raise_R": {"upper_arm_R": (0.0, 0.0, -65.0), "shoulder_R": (0.0, 0.0, -15.0)},
    "arms_overhead": {
        "upper_arm_L": (0.0, 0.0, 80.0),
        "upper_arm_R": (0.0, 0.0, -80.0),
    },
    "elbow_bend_90": {
        "lower_arm_L": (0.0, 90.0, 0.0),
        "lower_arm_R": (0.0, -90.0, 0.0),
    },
    "arm_cross_chest": {
        "upper_arm_L": (0.0, -55.0, -30.0),
        "lower_arm_L": (0.0, -45.0, 0.0),
    },
    "hip_flex_L": {"upper_leg_L": (-70.0, 0.0, 0.0), "lower_leg_L": (65.0, 0.0, 0.0)},
    "hip_flex_R": {"upper_leg_R": (-70.0, 0.0, 0.0), "lower_leg_R": (65.0, 0.0, 0.0)},
    "knee_bend_90": {"lower_leg_L": (90.0, 0.0, 0.0), "lower_leg_R": (90.0, 0.0, 0.0)},
    "squat_deep": {
        "spine": (18.0, 0.0, 0.0),
        "upper_leg_L": (-60.0, 0.0, 0.0),
        "lower_leg_L": (75.0, 0.0, 0.0),
        "upper_leg_R": (-60.0, 0.0, 0.0),
        "lower_leg_R": (75.0, 0.0, 0.0),
    },
    "spine_twist": {"spine": (0.0, 22.0, 0.0), "chest": (0.0, 25.0, 0.0)},
    "spine_bend_forward": {"spine": (22.0, 0.0, 0.0), "chest": (20.0, 0.0, 0.0)},
    "head_turn_tilt": {"neck": (10.0, 25.0, 0.0), "head": (-8.0, 20.0, 12.0)},
}

# Extended 16-pose diagnostic suite adding forearm twist, side bend, forward kick, shoulder shrug.
DEFORMATION_POSES_16: dict[str, dict[str, tuple[float, float, float]]] = {
    **DEFORMATION_POSES_12,
    "forearm_twist_90": {
        "lower_arm_L": (90.0, 0.0, 0.0),
        "lower_arm_R": (-90.0, 0.0, 0.0),
    },
    "torso_side_bend": {
        "spine": (0.0, 0.0, 18.0),
        "chest": (0.0, 0.0, 16.0),
    },
    "kick_forward_L": {
        "upper_leg_L": (-55.0, 0.0, 0.0),
        "lower_leg_L": (10.0, 0.0, 0.0),
    },
    "shoulder_shrug": {
        "shoulder_L": (0.0, 0.0, 20.0),
        "shoulder_R": (0.0, 0.0, -20.0),
    },
}


@dataclass(frozen=True)
class DeformationThresholds:
    """Acceptance thresholds for P3-19 deformation quality metrics."""

    max_edge_stretch_p99: float = 1.25
    max_outlier_displacement: float = 2.5
    min_twist_collapse: float = 0.02
    max_volume_change: float = 0.75
    max_self_intersection_delta: float = 0.08


@dataclass(frozen=True)
class PoseDeformationMetric:
    """Deformation quality measurements for one posed character state."""

    pose_name: str
    passed: bool
    edge_stretch_p99: float
    outlier_displacement_ratio: float
    twist_collapse_ratio: float
    volume_change_ratio: float
    self_intersection_ratio: float = 0.0
    new_self_intersection_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pose_name": self.pose_name,
            "passed": self.passed,
            "edge_stretch_p99": self.edge_stretch_p99,
            "outlier_displacement_ratio": self.outlier_displacement_ratio,
            "twist_collapse_ratio": self.twist_collapse_ratio,
            "volume_change_ratio": self.volume_change_ratio,
            "self_intersection_ratio": self.self_intersection_ratio,
            "new_self_intersection_ratio": self.new_self_intersection_ratio,
        }


@dataclass(frozen=True)
class DeformationSuiteReport:
    """Aggregate pass/fail report across all evaluated deformation poses."""

    passed: bool
    poses: list[PoseDeformationMetric]
    rest_self_intersection_ratio: float = 0.0

    @property
    def failed_poses(self) -> list[str]:
        return [p.pose_name for p in self.poses if not p.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "rest_self_intersection_ratio": self.rest_self_intersection_ratio,
            "failed_poses": self.failed_poses,
            "poses": [p.to_dict() for p in self.poses],
        }


def _euler_xyz_deg_to_mat3(rx_deg: float, ry_deg: float, rz_deg: float) -> NDArray[np.float64]:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def _topological_bone_order(rig: Rig) -> list[int]:
    children: dict[str | None, list[int]] = {}
    for bone in rig.bones:
        children.setdefault(bone.parent, []).append(bone.id)
    order: list[int] = []
    queue = list(children.get(None, []))
    while queue:
        bid = queue.pop(0)
        order.append(bid)
        queue.extend(children.get(rig.bones[bid].name, []))
    return order


def evaluate_lbs_pose(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    rig: Rig,
    skin_weights: SparseSkinWeights,
    pose_rotations: PoseRotations,
) -> NDArray[np.float32]:
    """Apply hierarchical FK + Linear Blend Skinning for a pose rotation dict."""
    verts = np.asarray(vertices, dtype=np.float64)
    n_verts = verts.shape[0]
    n_bones = len(rig.bones)
    name_to_id = {b.name: b.id for b in rig.bones}
    order = _topological_bone_order(rig)

    world_pose = np.zeros((n_bones, 4, 4), dtype=np.float64)
    skin_mats = np.zeros((n_bones, 4, 4), dtype=np.float64)

    for bid in order:
        bone = rig.bones[bid]
        head = np.asarray(bone.head, dtype=np.float64)
        if bone.parent is None:
            offset = head
            parent_mat = np.eye(4, dtype=np.float64)
        else:
            p_id = name_to_id[bone.parent]
            p_head = np.asarray(rig.bones[p_id].head, dtype=np.float64)
            offset = head - p_head
            parent_mat = world_pose[p_id]

        rx, ry, rz = pose_rotations.get(bone.name, (0.0, 0.0, 0.0))
        local = np.eye(4, dtype=np.float64)
        local[:3, :3] = _euler_xyz_deg_to_mat3(rx, ry, rz)
        local[:3, 3] = offset
        world_pose[bid] = parent_mat @ local

        # Rest bone matrix is pure translation(head); inv_rest shifts vertex by -head.
        inv_rest = np.eye(4, dtype=np.float64)
        inv_rest[:3, 3] = -head
        skin_mats[bid] = world_pose[bid] @ inv_rest

    idx = skin_weights.indices
    w = skin_weights.weights.astype(np.float64)
    k = idx.shape[1]

    posed = np.zeros((n_verts, 3), dtype=np.float64)
    for slot in range(k):
        mats = skin_mats[idx[:, slot]]
        rot = mats[:, :3, :3]
        trans = mats[:, :3, 3]
        transformed = np.einsum("vij,vj->vi", rot, verts) + trans
        posed += transformed * w[:, slot : slot + 1]

    return np.ascontiguousarray(posed, dtype=np.float32)


def _triangle_areas_and_signed_vol(
    verts: NDArray[np.float64],
    faces: NDArray[np.int32],
) -> tuple[NDArray[np.float64], float]:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    vol = abs(float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0))
    return areas, vol


def _segment_triangle_hit(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Vectorized Moller-Trumbore strict interior intersection test for [M, 3] segments."""
    eps = 1e-4
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    pvec = np.cross(d, e2)
    det = np.sum(e1 * pvec, axis=1)
    valid = np.abs(det) > 1e-10
    safe_det = np.where(valid, det, 1.0)
    inv_det = 1.0 / safe_det

    tvec = p0 - a
    u = np.sum(tvec * pvec, axis=1) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.sum(d * qvec, axis=1) * inv_det
    t = np.sum(e2 * qvec, axis=1) * inv_det
    return np.asarray(
        valid
        & (u > eps)
        & (v > eps)
        & ((u + v) < 1.0 - eps)
        & (t > eps)
        & (t < 1.0 - eps),
        dtype=np.bool_,
    )


def compute_self_intersection_ratio(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    *,
    max_pairs: int = 20000,
) -> tuple[float, int]:
    """Return (intersecting_face_fraction, intersecting_pair_count) via spatial hash + MT."""
    verts64 = np.asarray(vertices, dtype=np.float64)
    faces32 = np.asarray(faces, dtype=np.int32)
    n_faces = int(faces32.shape[0])
    if n_faces < 2 or verts64.shape[0] < 3:
        return 0.0, 0

    tris = verts64[faces32]  # [F, 3, 3]
    tri_min = np.min(tris, axis=1)
    tri_max = np.max(tris, axis=1)
    span = verts64.max(axis=0) - verts64.min(axis=0)
    bbox_diag = float(max(np.linalg.norm(span), 1e-3))

    edge_sample = np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
    med_edge = float(np.median(edge_sample)) if edge_sample.size else bbox_diag * 0.05
    cell_size = max(bbox_diag / 20.0, med_edge * 1.5, 1e-4)

    cmin = np.floor(tri_min / cell_size).astype(np.int64)
    cmax = np.floor(tri_max / cell_size).astype(np.int64)
    grid: dict[tuple[int, int, int], list[int]] = {}
    for f_idx in range(n_faces):
        x0, y0, z0 = int(cmin[f_idx, 0]), int(cmin[f_idx, 1]), int(cmin[f_idx, 2])
        x1, y1, z1 = int(cmax[f_idx, 0]), int(cmax[f_idx, 1]), int(cmax[f_idx, 2])
        # Guard degenerate giant triangles from flooding every grid cell.
        if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 64:
            x1 = min(x1, x0 + 3)
            y1 = min(y1, y0 + 3)
            z1 = min(z1, z0 + 3)
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                for iz in range(z0, z1 + 1):
                    grid.setdefault((ix, iy, iz), []).append(f_idx)

    cand_set: set[tuple[int, int]] = set()
    for bucket in grid.values():
        m = len(bucket)
        if m < 2 or m > 128:
            continue
        for i in range(m):
            fi = bucket[i]
            for j in range(i + 1, m):
                fj = bucket[j]
                cand_set.add((fi, fj) if fi < fj else (fj, fi))
                if len(cand_set) >= max_pairs:
                    break
            if len(cand_set) >= max_pairs:
                break
        if len(cand_set) >= max_pairs:
            break

    if not cand_set:
        return 0.0, 0

    pairs = np.asarray(sorted(cand_set), dtype=np.int32)
    f_a = pairs[:, 0]
    f_b = pairs[:, 1]

    # Exclude pairs sharing any vertex index
    v_a = faces32[f_a]
    v_b = faces32[f_b]
    shared = (
        (v_a[:, 0:1] == v_b).any(axis=1)
        | (v_a[:, 1:2] == v_b).any(axis=1)
        | (v_a[:, 2:3] == v_b).any(axis=1)
    )
    aabb_overlap = np.all(
        (tri_min[f_a] <= tri_max[f_b] + 1e-6) & (tri_min[f_b] <= tri_max[f_a] + 1e-6),
        axis=1,
    )
    keep = (~shared) & aabb_overlap
    if not bool(np.any(keep)):
        return 0.0, 0

    f_a = f_a[keep]
    f_b = f_b[keep]
    t1 = tris[f_a]
    t2 = tris[f_b]

    hits = np.zeros((f_a.shape[0],), dtype=np.bool_)
    for e_i, e_j in ((0, 1), (1, 2), (2, 0)):
        hits |= _segment_triangle_hit(t1[:, e_i], t1[:, e_j], t2[:, 0], t2[:, 1], t2[:, 2])
        hits |= _segment_triangle_hit(t2[:, e_i], t2[:, e_j], t1[:, 0], t1[:, 1], t1[:, 2])

    pair_count = int(np.sum(hits))
    if pair_count == 0:
        return 0.0, 0
    hit_faces = np.unique(np.concatenate([f_a[hits], f_b[hits]]))
    return float(hit_faces.size) / float(n_faces), pair_count


def run_deformation_suite(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    rig: Rig,
    skin_weights: SparseSkinWeights,
    *,
    poses: Mapping[str, PoseRotations] | None = None,
    thresholds: DeformationThresholds | None = None,
) -> DeformationSuiteReport:
    """Evaluate all canonical poses and return geometric + self-intersection deformation metrics."""
    rest_v = np.asarray(vertices, dtype=np.float64)
    faces32 = np.asarray(faces, dtype=np.int32)
    cfg = thresholds if thresholds is not None else DeformationThresholds()
    rest_si_ratio, _ = compute_self_intersection_ratio(rest_v, faces32)
    bbox_span = rest_v.max(axis=0) - rest_v.min(axis=0)
    bbox_diag = float(max(np.linalg.norm(bbox_span), 1e-3))
    bbox_vol = float(max(np.prod(np.maximum(bbox_span, 1e-3)), 1e-4))

    edges = np.unique(
        np.sort(
            np.vstack([faces32[:, [0, 1]], faces32[:, [1, 2]], faces32[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    rest_edge_lens = np.linalg.norm(rest_v[edges[:, 1]] - rest_v[edges[:, 0]], axis=1)
    valid_edges = rest_edge_lens > 1e-6

    rest_areas, rest_vol = _triangle_areas_and_signed_vol(rest_v, faces32)
    valid_faces = rest_areas > 1e-10
    vol_denom = max(rest_vol, bbox_vol * 0.05, 1e-4)

    pose_table = poses if poses is not None else DEFORMATION_POSES_12
    metrics: list[PoseDeformationMetric] = []

    for pose_name, rot_map in pose_table.items():
        posed_v = evaluate_lbs_pose(rest_v, rig, skin_weights, rot_map).astype(np.float64)
        finite_ok = bool(np.all(np.isfinite(posed_v)))
        if not finite_ok:
            metrics.append(
                PoseDeformationMetric(
                    pose_name=pose_name,
                    passed=False,
                    edge_stretch_p99=999.0,
                    outlier_displacement_ratio=999.0,
                    twist_collapse_ratio=0.0,
                    volume_change_ratio=999.0,
                )
            )
            continue

        disp = np.linalg.norm(posed_v - rest_v, axis=1)
        outlier_ratio = float(np.max(disp)) / bbox_diag

        if bool(np.any(valid_edges)):
            posed_edge_lens = np.linalg.norm(
                posed_v[edges[valid_edges, 1]] - posed_v[edges[valid_edges, 0]], axis=1
            )
            stretch = np.abs(posed_edge_lens - rest_edge_lens[valid_edges]) / rest_edge_lens[
                valid_edges
            ]
            stretch_p99 = float(np.percentile(stretch, 99.0))
        else:
            stretch_p99 = 0.0

        posed_areas, posed_vol = _triangle_areas_and_signed_vol(posed_v, faces32)
        if bool(np.any(valid_faces)):
            area_ratios = posed_areas[valid_faces] / rest_areas[valid_faces]
            collapse_p01 = float(np.percentile(area_ratios, 1.0))
        else:
            collapse_p01 = 1.0

        vol_change = abs(posed_vol - rest_vol) / vol_denom
        posed_si_ratio, _ = compute_self_intersection_ratio(posed_v, faces32)
        new_si_ratio = max(0.0, posed_si_ratio - rest_si_ratio)
        pose_ok = (
            stretch_p99 <= cfg.max_edge_stretch_p99
            and outlier_ratio <= cfg.max_outlier_displacement
            and collapse_p01 >= cfg.min_twist_collapse
            and vol_change <= cfg.max_volume_change
            and new_si_ratio <= cfg.max_self_intersection_delta
        )
        metrics.append(
            PoseDeformationMetric(
                pose_name=pose_name,
                passed=pose_ok,
                edge_stretch_p99=stretch_p99,
                outlier_displacement_ratio=outlier_ratio,
                twist_collapse_ratio=collapse_p01,
                volume_change_ratio=vol_change,
                self_intersection_ratio=posed_si_ratio,
                new_self_intersection_ratio=new_si_ratio,
            )
        )

    return DeformationSuiteReport(
        passed=all(m.passed for m in metrics),
        poses=metrics,
        rest_self_intersection_ratio=rest_si_ratio,
    )


def _rasterize_pose_tile(
    verts64: NDArray[np.float64],
    faces32: NDArray[np.int32],
    size: int,
    passed: bool,
) -> NDArray[np.uint8]:
    vmin = np.min(verts64, axis=0)
    vmax = np.max(verts64, axis=0)
    center = 0.5 * (vmin + vmax)
    extent = float(max(np.max(vmax - vmin), 1e-4))
    centered = (verts64 - center) / extent

    yaw = math.radians(24.0)
    pitch = math.radians(12.0)
    ry = np.array(
        [
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ],
        dtype=np.float64,
    )
    rot = rx @ ry
    cam_v = centered @ rot.T

    v0 = cam_v[faces32[:, 0]]
    v1 = cam_v[faces32[:, 1]]
    v2 = cam_v[faces32[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    unit_fn = fn / fn_len

    span = size * 0.76
    sx = cam_v[:, 0] * span + size * 0.5
    sy = -cam_v[:, 1] * span + size * 0.5
    sz = cam_v[:, 2]

    canvas = np.full((size, size, 3), 26, dtype=np.uint8)
    zbuf = np.full((size, size), -np.inf, dtype=np.float64)
    light_dir = np.array([0.4, 0.7, 0.6], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    base_rgb = np.array([150.0, 195.0, 235.0] if passed else [235.0, 120.0, 120.0])

    # Sort coarse back-to-front or write per-pixel Z-buffer
    for f_idx in range(faces32.shape[0]):
        i0, i1, i2 = int(faces32[f_idx, 0]), int(faces32[f_idx, 1]), int(faces32[f_idx, 2])
        x0, y0, z0 = float(sx[i0]), float(sy[i0]), float(sz[i0])
        x1, y1, z1 = float(sx[i1]), float(sy[i1]), float(sz[i1])
        x2, y2, z2 = float(sx[i2]), float(sy[i2]), float(sz[i2])

        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-4:
            continue

        min_x = max(0, math.floor(min(x0, x1, x2)))
        max_x = min(size - 1, math.ceil(max(x0, x1, x2)))
        min_y = max(0, math.floor(min(y0, y1, y2)))
        max_y = min(size - 1, math.ceil(max(y0, y1, y2)))
        if min_x > max_x or min_y > max_y:
            continue

        px = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        py = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5

        w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / area
        w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        depth = w0 * z0 + w1 * z1 + w2 * z2
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        vis = inside & (depth > sub_z)
        if not np.any(vis):
            continue

        sub_z[vis] = depth[vis]
        ndotl = max(0.0, float(np.dot(unit_fn[f_idx], light_dir)))
        intensity = max(0.22, min(1.0, 0.25 + 0.75 * ndotl))
        rgb = np.clip(base_rgb * intensity, 0, 255).astype(np.uint8)
        canvas[min_y : max_y + 1, min_x : max_x + 1][vis] = rgb

    # Thin pass/fail border frame on each tile
    border_col = np.array([62, 180, 120] if passed else [220, 70, 70], dtype=np.uint8)
    canvas[0:2, :] = border_col
    canvas[-2:, :] = border_col
    canvas[:, 0:2] = border_col
    canvas[:, -2:] = border_col
    return canvas


def render_pose_strip_png(
    vertices: NDArray[np.float32] | NDArray[np.float64],
    faces: NDArray[np.int32] | NDArray[np.int64],
    rig: Rig,
    skin_weights: SparseSkinWeights,
    *,
    poses: Mapping[str, PoseRotations] | None = None,
    tile_size: int = 192,
) -> bytes:
    """Render a headless 4x3 contact-strip PNG of all 12 deformation poses."""
    suite = run_deformation_suite(vertices, faces, rig, skin_weights, poses=poses)
    pose_table = poses if poses is not None else DEFORMATION_POSES_12
    faces32 = np.asarray(faces, dtype=np.int32)

    cols = 4
    n_poses = len(suite.poses)
    rows = max(1, (n_poses + cols - 1) // cols)
    grid = np.full((rows * tile_size, cols * tile_size, 3), 18, dtype=np.uint8)

    for idx, metric in enumerate(suite.poses):
        posed = evaluate_lbs_pose(vertices, rig, skin_weights, pose_table[metric.pose_name]).astype(
            np.float64
        )
        tile = _rasterize_pose_tile(posed, faces32, tile_size, metric.passed)
        r = idx // cols
        c = idx % cols
        grid[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size] = tile

    img = Image.fromarray(grid, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

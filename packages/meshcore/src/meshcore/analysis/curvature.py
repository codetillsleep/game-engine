"""Float64 discrete curvature, Gauss-Bonnet integral, and normal quality checks (P2-04)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh


@dataclass(frozen=True)
class VertexCurvatureFields:
    """Per-vertex float64 curvature fields and geometric validity masks."""

    mean_curvature: NDArray[np.float64]
    gaussian_curvature: NDArray[np.float64]
    unit_vertex_normals: NDArray[np.float64]
    mixed_area: NDArray[np.float64]
    angle_deficit: NDArray[np.float64]
    wn_lens: NDArray[np.float64]
    referenced: NDArray[np.bool_]
    is_boundary: NDArray[np.bool_]
    interior_mask: NDArray[np.bool_]


@dataclass(frozen=True)
class ScalarHistogram:
    """Histogram of scalar values over interior vertices."""

    bin_edges: list[float]
    counts: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_edges": self.bin_edges,
            "counts": self.counts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScalarHistogram:
        return cls(
            bin_edges=[float(x) for x in data["bin_edges"]],
            counts=[int(c) for c in data["counts"]],
        )


@dataclass(frozen=True)
class CurvatureDistribution:
    """Summary statistics and histogram for a scalar curvature field."""

    min: float
    max: float
    mean: float
    std: float
    p05: float
    p50: float
    p95: float
    histogram: ScalarHistogram

    def to_dict(self) -> dict[str, Any]:
        return {
            "min": self.min,
            "max": self.max,
            "mean": self.mean,
            "std": self.std,
            "p05": self.p05,
            "p50": self.p50,
            "p95": self.p95,
            "histogram": self.histogram.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CurvatureDistribution:
        return cls(
            min=float(data["min"]),
            max=float(data["max"]),
            mean=float(data["mean"]),
            std=float(data["std"]),
            p05=float(data["p05"]),
            p50=float(data["p50"]),
            p95=float(data["p95"]),
            histogram=ScalarHistogram.from_dict(data["histogram"]),
        )


@dataclass(frozen=True)
class CurvatureMetrics:
    """Discrete float64 mean & Gaussian curvature metrics and normal validation."""

    interior_vertex_count: int
    boundary_vertex_count: int
    mean_curvature: CurvatureDistribution
    gaussian_curvature: CurvatureDistribution
    gauss_bonnet_integral: float
    non_unit_vertex_normals: int
    non_unit_face_normals: int
    mean_normal_deviation_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "interior_vertex_count": self.interior_vertex_count,
            "boundary_vertex_count": self.boundary_vertex_count,
            "mean_curvature": self.mean_curvature.to_dict(),
            "gaussian_curvature": self.gaussian_curvature.to_dict(),
            "gauss_bonnet_integral": self.gauss_bonnet_integral,
            "non_unit_vertex_normals": self.non_unit_vertex_normals,
            "non_unit_face_normals": self.non_unit_face_normals,
            "mean_normal_deviation_deg": self.mean_normal_deviation_deg,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CurvatureMetrics:
        return cls(
            interior_vertex_count=int(data["interior_vertex_count"]),
            boundary_vertex_count=int(data["boundary_vertex_count"]),
            mean_curvature=CurvatureDistribution.from_dict(data["mean_curvature"]),
            gaussian_curvature=CurvatureDistribution.from_dict(data["gaussian_curvature"]),
            gauss_bonnet_integral=float(data["gauss_bonnet_integral"]),
            non_unit_vertex_normals=int(data["non_unit_vertex_normals"]),
            non_unit_face_normals=int(data["non_unit_face_normals"]),
            mean_normal_deviation_deg=float(data["mean_normal_deviation_deg"]),
        )


def _summarize_distribution(
    values: NDArray[np.float64],
    *,
    bins: int,
) -> CurvatureDistribution:
    """Build quantile summary and fixed-bin histogram for a float64 array."""
    if values.size == 0:
        return CurvatureDistribution(
            min=0.0,
            max=0.0,
            mean=0.0,
            std=0.0,
            p05=0.0,
            p50=0.0,
            p95=0.0,
            histogram=ScalarHistogram(bin_edges=[0.0, 0.0], counts=[0]),
        )

    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if abs(vmax - vmin) < 1e-12:
        counts, edges = np.histogram(values, bins=bins, range=(vmin - 1e-6, vmax + 1e-6))
    else:
        counts, edges = np.histogram(values, bins=bins)

    return CurvatureDistribution(
        min=vmin,
        max=vmax,
        mean=float(np.mean(values)),
        std=float(np.std(values)),
        p05=float(np.percentile(values, 5.0)),
        p50=float(np.percentile(values, 50.0)),
        p95=float(np.percentile(values, 95.0)),
        histogram=ScalarHistogram(
            bin_edges=[float(e) for e in edges],
            counts=[int(c) for c in counts],
        ),
    )


def _corner_angles_and_cotangents(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    cross_norm: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute interior corner angle (radians) and clamped cotangent between two vectors."""
    dots = np.sum(a * b, axis=1)
    angles = np.arctan2(cross_norm, dots)
    safe_denom = np.maximum(cross_norm, 1e-15)
    cots = np.clip(dots / safe_denom, -1e6, 1e6)
    return np.asarray(angles, dtype=np.float64), np.asarray(cots, dtype=np.float64)


def compute_vertex_curvatures(
    mesh: CanonicalMesh,
    *,
    boundary_vertices: frozenset[int] | None = None,
) -> VertexCurvatureFields:
    """Compute float64 discrete mean & Gaussian curvature arrays per vertex (P2-04, P2-14)."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces
    n_verts = int(verts64.shape[0])

    if faces.shape[0] == 0 or n_verts == 0:
        empty_f64 = np.zeros((n_verts,), dtype=np.float64)
        empty_b = np.zeros((n_verts,), dtype=bool)
        return VertexCurvatureFields(
            mean_curvature=empty_f64,
            gaussian_curvature=empty_f64.copy(),
            unit_vertex_normals=np.zeros((n_verts, 3), dtype=np.float64),
            mixed_area=empty_f64.copy(),
            angle_deficit=empty_f64.copy(),
            wn_lens=empty_f64.copy(),
            referenced=empty_b,
            is_boundary=empty_b.copy(),
            interior_mask=empty_b.copy(),
        )

    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    face_cross = np.asarray(np.cross(e01, -e20), dtype=np.float64)
    cross_norm = np.asarray(np.linalg.norm(face_cross, axis=1), dtype=np.float64)
    face_areas = 0.5 * cross_norm
    safe_face_norms = np.maximum(cross_norm, 1e-18)[:, None]
    unit_face_normals = np.where(
        cross_norm[:, None] > 1e-18,
        face_cross / safe_face_norms,
        0.0,
    )

    # Interior corner angles at i0, i1, i2.
    angle0, cot0 = _corner_angles_and_cotangents(e01, -e20, cross_norm)
    angle1, cot1 = _corner_angles_and_cotangents(-e01, e12, cross_norm)
    angle2, cot2 = _corner_angles_and_cotangents(e20, -e12, cross_norm)

    # Angle-weighted vertex normals in float64.
    weighted_normals = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(weighted_normals, faces[:, 0], unit_face_normals * angle0[:, None])
    np.add.at(weighted_normals, faces[:, 1], unit_face_normals * angle1[:, None])
    np.add.at(weighted_normals, faces[:, 2], unit_face_normals * angle2[:, None])
    wn_lens = np.asarray(np.linalg.norm(weighted_normals, axis=1), dtype=np.float64)
    unit_vertex_normals = np.where(
        wn_lens[:, None] > 1e-18,
        weighted_normals / np.maximum(wn_lens, 1e-18)[:, None],
        0.0,
    )

    # Meyer et al. (2003) mixed Voronoi vertex area in float64.
    len01_sq = np.sum(e01 * e01, axis=1)
    len12_sq = np.sum(e12 * e12, axis=1)
    len20_sq = np.sum(e20 * e20, axis=1)

    obtuse0 = angle0 > (0.5 * np.pi)
    obtuse1 = angle1 > (0.5 * np.pi)
    obtuse2 = angle2 > (0.5 * np.pi)
    any_obtuse = obtuse0 | obtuse1 | obtuse2

    vor0 = 0.125 * (len01_sq * cot2 + len20_sq * cot1)
    vor1 = 0.125 * (len01_sq * cot2 + len12_sq * cot0)
    vor2 = 0.125 * (len12_sq * cot0 + len20_sq * cot1)

    area0 = np.where(
        any_obtuse,
        np.where(obtuse0, 0.5 * face_areas, 0.25 * face_areas),
        vor0,
    )
    area1 = np.where(
        any_obtuse,
        np.where(obtuse1, 0.5 * face_areas, 0.25 * face_areas),
        vor1,
    )
    area2 = np.where(
        any_obtuse,
        np.where(obtuse2, 0.5 * face_areas, 0.25 * face_areas),
        vor2,
    )

    mixed_area = np.zeros((n_verts,), dtype=np.float64)
    np.add.at(mixed_area, faces[:, 0], np.maximum(area0, 0.0))
    np.add.at(mixed_area, faces[:, 1], np.maximum(area1, 0.0))
    np.add.at(mixed_area, faces[:, 2], np.maximum(area2, 0.0))

    # Cotangent Laplace-Beltrami operator accumulators: sum_j (cot a + cot b) (x_i - x_j).
    laplace_num = np.zeros((n_verts, 3), dtype=np.float64)
    # Edge (0, 1) opposite vertex 2 (cot2): contributes cot2 * (v0 - v1) to v0.
    np.add.at(laplace_num, faces[:, 0], -e01 * cot2[:, None])
    np.add.at(laplace_num, faces[:, 1], e01 * cot2[:, None])
    # Edge (1, 2) opposite vertex 0 (cot0).
    np.add.at(laplace_num, faces[:, 1], -e12 * cot0[:, None])
    np.add.at(laplace_num, faces[:, 2], e12 * cot0[:, None])
    # Edge (2, 0) opposite vertex 1 (cot1).
    np.add.at(laplace_num, faces[:, 2], -e20 * cot1[:, None])
    np.add.at(laplace_num, faces[:, 0], e20 * cot1[:, None])

    # Interior angle sum for Gaussian curvature & Gauss-Bonnet integral.
    angle_sum = np.zeros((n_verts,), dtype=np.float64)
    np.add.at(angle_sum, faces[:, 0], angle0)
    np.add.at(angle_sum, faces[:, 1], angle1)
    np.add.at(angle_sum, faces[:, 2], angle2)

    referenced = np.zeros((n_verts,), dtype=bool)
    referenced[faces.reshape(-1)] = True
    is_boundary = np.zeros((n_verts,), dtype=bool)
    if boundary_vertices:
        for bvi in boundary_vertices:
            if 0 <= bvi < n_verts:
                is_boundary[bvi] = True

    interior_mask = referenced & (~is_boundary) & (mixed_area > 1e-18) & (wn_lens > 1e-18)
    safe_area = np.maximum(mixed_area, 1e-18)
    # K(v_i) = (1 / (2 * A_mixed)) * laplace_num; H = 0.5 * K . n = 0.25 * laplace_num . n / A_mixed
    mean_curv_all = np.asarray(
        0.25 * np.sum(laplace_num * unit_vertex_normals, axis=1) / safe_area,
        dtype=np.float64,
    )
    angle_deficit_all = np.asarray((2.0 * np.pi) - angle_sum, dtype=np.float64)
    gauss_curv_all = np.asarray(angle_deficit_all / safe_area, dtype=np.float64)

    return VertexCurvatureFields(
        mean_curvature=mean_curv_all,
        gaussian_curvature=gauss_curv_all,
        unit_vertex_normals=np.asarray(unit_vertex_normals, dtype=np.float64),
        mixed_area=mixed_area,
        angle_deficit=angle_deficit_all,
        wn_lens=wn_lens,
        referenced=referenced,
        is_boundary=is_boundary,
        interior_mask=interior_mask,
    )


def analyze_curvature(
    mesh: CanonicalMesh,
    *,
    boundary_vertices: frozenset[int] | None = None,
    histogram_bins: int = 16,
) -> CurvatureMetrics:
    """Compute float64 mean curvature, Gaussian curvature, and normal quality checks (P2-04)."""
    fields = compute_vertex_curvatures(mesh, boundary_vertices=boundary_vertices)

    mean_interior = np.asarray(
        fields.mean_curvature[fields.interior_mask],
        dtype=np.float64,
    )
    gauss_interior = np.asarray(
        fields.gaussian_curvature[fields.interior_mask],
        dtype=np.float64,
    )
    gauss_bonnet = float(np.sum(fields.angle_deficit[fields.referenced & (~fields.is_boundary)]))

    # Validate stored canonical normals against float64 norms and angle-weighted normals.
    stored_vn = mesh.vertex_normals.astype(np.float64)
    stored_fn = mesh.face_normals.astype(np.float64)
    vn_lens = np.linalg.norm(stored_vn, axis=1)
    fn_lens = np.linalg.norm(stored_fn, axis=1)
    non_unit_vn = int(np.sum(np.abs(vn_lens - 1.0) > 1e-3))
    non_unit_fn = int(np.sum(np.abs(fn_lens - 1.0) > 1e-3))

    valid_ref = fields.referenced & (fields.wn_lens > 1e-18) & (vn_lens > 1e-12)
    if np.any(valid_ref):
        stored_vn_unit = stored_vn[valid_ref] / vn_lens[valid_ref, None]
        dots = np.clip(
            np.sum(stored_vn_unit * fields.unit_vertex_normals[valid_ref], axis=1),
            -1.0,
            1.0,
        )
        mean_dev_deg = float(np.mean(np.degrees(np.arccos(dots))))
    else:
        mean_dev_deg = 0.0

    return CurvatureMetrics(
        interior_vertex_count=int(np.sum(fields.interior_mask)),
        boundary_vertex_count=int(np.sum(fields.referenced & fields.is_boundary)),
        mean_curvature=_summarize_distribution(mean_interior, bins=histogram_bins),
        gaussian_curvature=_summarize_distribution(gauss_interior, bins=histogram_bins),
        gauss_bonnet_integral=gauss_bonnet,
        non_unit_vertex_normals=non_unit_vn,
        non_unit_face_normals=non_unit_fn,
        mean_normal_deviation_deg=mean_dev_deg,
    )

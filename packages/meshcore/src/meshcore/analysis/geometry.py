"""Geometric measurements, PCA orientation, and bilateral symmetry detection (P2-03)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh


@dataclass(frozen=True)
class GeometryMetrics:
    """Geometric measurements and symmetry analysis for a CanonicalMesh."""

    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    bbox_extents: tuple[float, float, float]
    bbox_diagonal: float
    surface_area: float
    signed_volume: float
    volume: float | None
    centroid: tuple[float, float, float]
    pca_axes: list[list[float]]
    pca_eigenvalues: tuple[float, float, float]
    symmetry_plane_point: tuple[float, float, float]
    symmetry_plane_normal: tuple[float, float, float]
    symmetry_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize geometry metrics to a JSON-compatible dict."""
        return {
            "bbox_min": list(self.bbox_min),
            "bbox_max": list(self.bbox_max),
            "bbox_extents": list(self.bbox_extents),
            "bbox_diagonal": self.bbox_diagonal,
            "surface_area": self.surface_area,
            "signed_volume": self.signed_volume,
            "volume": self.volume,
            "centroid": list(self.centroid),
            "pca_axes": self.pca_axes,
            "pca_eigenvalues": list(self.pca_eigenvalues),
            "symmetry_plane_point": list(self.symmetry_plane_point),
            "symmetry_plane_normal": list(self.symmetry_plane_normal),
            "symmetry_score": self.symmetry_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeometryMetrics:
        """Reconstruct GeometryMetrics from a JSON dict."""
        bmin = data["bbox_min"]
        bmax = data["bbox_max"]
        bext = data["bbox_extents"]
        cent = data["centroid"]
        eigs = data["pca_eigenvalues"]
        sp_pt = data["symmetry_plane_point"]
        sp_n = data["symmetry_plane_normal"]
        vol_raw = data.get("volume")
        return cls(
            bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            bbox_extents=(float(bext[0]), float(bext[1]), float(bext[2])),
            bbox_diagonal=float(data["bbox_diagonal"]),
            surface_area=float(data["surface_area"]),
            signed_volume=float(data["signed_volume"]),
            volume=float(vol_raw) if vol_raw is not None else None,
            centroid=(float(cent[0]), float(cent[1]), float(cent[2])),
            pca_axes=[[float(x) for x in row] for row in data["pca_axes"]],
            pca_eigenvalues=(float(eigs[0]), float(eigs[1]), float(eigs[2])),
            symmetry_plane_point=(float(sp_pt[0]), float(sp_pt[1]), float(sp_pt[2])),
            symmetry_plane_normal=(float(sp_n[0]), float(sp_n[1]), float(sp_n[2])),
            symmetry_score=float(data["symmetry_score"]),
        )


def _sample_symmetry_points(
    verts64: NDArray[np.float64],
    faces: NDArray[np.int32],
    areas: NDArray[np.float64],
    max_samples: int,
) -> NDArray[np.float64]:
    """Deterministically extract representative points for bilateral symmetry evaluation."""
    if verts64.shape[0] <= max_samples:
        return verts64

    total_area = float(np.sum(areas))
    rng = np.random.default_rng(0)
    if total_area <= 1e-18:
        idx = rng.choice(verts64.shape[0], size=max_samples, replace=False)
        return np.asarray(verts64[idx], dtype=np.float64)

    probs = areas / total_area
    face_idx = rng.choice(faces.shape[0], size=max_samples, replace=True, p=probs)
    u = rng.random(max_samples)
    v = rng.random(max_samples)
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w = 1.0 - u - v

    f_sel = faces[face_idx]
    sampled = (
        w[:, None] * verts64[f_sel[:, 0]]
        + u[:, None] * verts64[f_sel[:, 1]]
        + v[:, None] * verts64[f_sel[:, 2]]
    )
    return np.asarray(sampled, dtype=np.float64)


def _mean_reflection_distance(
    points: NDArray[np.float64],
    plane_point: NDArray[np.float64],
    normal: NDArray[np.float64],
) -> float:
    """Compute mean nearest-neighbor distance from reflected points back to point set."""
    signed_dist = np.asarray((points - plane_point) @ normal, dtype=np.float64)
    reflected = points - (2.0 * signed_dist)[:, None] * normal[None, :]

    n = points.shape[0]
    if n == 0:
        return 0.0

    min_sq_dists = np.empty((n,), dtype=np.float64)
    batch = 512
    for start in range(0, n, batch):
        end = min(start + batch, n)
        diff = reflected[start:end, None, :] - points[None, :, :]
        sq_dists = np.sum(diff * diff, axis=2)
        min_sq_dists[start:end] = np.min(sq_dists, axis=1)

    return float(np.mean(np.sqrt(np.maximum(min_sq_dists, 0.0))))


def _detect_symmetry_plane(
    points: NDArray[np.float64],
    centroid: NDArray[np.float64],
    pca_rows: NDArray[np.float64],
    bbox_diagonal: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Evaluate canonical and PCA candidate planes and pick highest symmetry score."""
    candidates: list[NDArray[np.float64]] = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.asarray(pca_rows[0], dtype=np.float64),
        np.asarray(pca_rows[1], dtype=np.float64),
        np.asarray(pca_rows[2], dtype=np.float64),
    ]

    # Deduplicate near-identical normals (up to sign).
    unique_normals: list[NDArray[np.float64]] = []
    for vec in candidates:
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            continue
        unit = vec / norm
        # Canonicalize sign so first non-zero component is positive.
        for val in unit:
            if abs(val) > 1e-8:
                if val < 0:
                    unit = -unit
                break
        if any(abs(float(np.dot(unit, prev))) > 0.9999 for prev in unique_normals):
            continue
        unique_normals.append(unit)

    scale = max(bbox_diagonal, 1e-12)
    best_score = -1.0
    best_point = centroid
    best_normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for normal in unique_normals:
        proj = np.asarray(points @ normal, dtype=np.float64)
        mean_proj = float(np.mean(proj))
        mid_proj = 0.5 * (float(np.min(proj)) + float(np.max(proj)))
        centroid_proj = float(np.dot(centroid, normal))

        for target_offset in (centroid_proj, mean_proj, mid_proj):
            plane_pt = centroid + (target_offset - centroid_proj) * normal
            mean_dist = _mean_reflection_distance(points, plane_pt, normal)
            score = float(np.clip(np.exp(-10.0 * mean_dist / scale), 0.0, 1.0))
            if score > best_score:
                best_score = score
                best_point = plane_pt
                best_normal = normal

    return (
        (float(best_point[0]), float(best_point[1]), float(best_point[2])),
        (float(best_normal[0]), float(best_normal[1]), float(best_normal[2])),
        max(0.0, best_score),
    )


def analyze_geometry(
    mesh: CanonicalMesh,
    *,
    is_watertight: bool,
    symmetry_samples: int = 2048,
) -> GeometryMetrics:
    """Compute float64 bbox, area, volume, centroid, PCA axes, and symmetry score (P2-03)."""
    verts64 = mesh.vertices.astype(np.float64)
    faces = mesh.faces

    bmin = np.min(verts64, axis=0)
    bmax = np.max(verts64, axis=0)
    extents = bmax - bmin
    bbox_diagonal = float(np.linalg.norm(extents))

    v0 = verts64[faces[:, 0]]
    v1 = verts64[faces[:, 1]]
    v2 = verts64[faces[:, 2]]
    cross = np.asarray(np.cross(v1 - v0, v2 - v0), dtype=np.float64)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    surface_area = float(np.sum(areas))
    signed_volume = float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)
    volume: float | None = abs(signed_volume) if is_watertight else None

    if surface_area > 1e-18:
        face_centers = (v0 + v1 + v2) / 3.0
        centroid_vec = np.sum(face_centers * areas[:, None], axis=0) / surface_area
    else:
        centroid_vec = np.mean(verts64, axis=0)

    v_mean = np.mean(verts64, axis=0)
    centered = verts64 - v_mean
    cov = np.asarray((centered.T @ centered) / max(verts64.shape[0], 1), dtype=np.float64)
    eigvals_raw, eigvecs_raw = np.linalg.eigh(cov)
    eigvals = np.asarray(eigvals_raw, dtype=np.float64)[::-1]
    # Columns of eigvecs_raw are eigenvectors; transpose to rows sorted descending.
    pca_rows = np.asarray(eigvecs_raw[:, ::-1].T, dtype=np.float64).copy()
    if float(np.linalg.det(pca_rows)) < 0.0:
        pca_rows[2] = -pca_rows[2]

    sample_pts = _sample_symmetry_points(verts64, faces, areas, symmetry_samples)
    sym_pt, sym_norm, sym_score = _detect_symmetry_plane(
        sample_pts,
        centroid_vec,
        pca_rows,
        bbox_diagonal,
    )

    return GeometryMetrics(
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        bbox_extents=(float(extents[0]), float(extents[1]), float(extents[2])),
        bbox_diagonal=bbox_diagonal,
        surface_area=surface_area,
        signed_volume=signed_volume,
        volume=volume,
        centroid=(float(centroid_vec[0]), float(centroid_vec[1]), float(centroid_vec[2])),
        pca_axes=[[float(x) for x in row] for row in pca_rows],
        pca_eigenvalues=(float(eigvals[0]), float(eigvals[1]), float(eigvals[2])),
        symmetry_plane_point=sym_pt,
        symmetry_plane_normal=sym_norm,
        symmetry_score=sym_score,
    )

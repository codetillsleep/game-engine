"""Deterministic sparse voxel / SDF grid feature builder (64^3..128^3) (P2-14)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from meshcore.analysis.topology import build_topology_adjacency
from meshcore.canonical import CanonicalMesh, compute_canonical_hash
from meshcore.features.transforms import (
    FEATURE_PIPELINE_VERSION,
    FEATURE_SCHEMA_VERSION,
    apply_affine_points,
    compose_voxel_transforms,
    compute_unit_bbox_transform,
)

VoxelMode = Literal["occupancy", "sdf"]
MIN_VOXEL_RESOLUTION = 64
MAX_VOXEL_RESOLUTION = 128


@dataclass(frozen=True)
class VoxelGridFeature:
    """Sparse occupancy or truncated SDF voxel representation in [64^3..128^3]."""

    coords: NDArray[np.int32]
    values: NDArray[np.float32]
    resolution: int
    mode: VoxelMode
    truncation_voxels: int
    voxel_size_meters: float
    is_signed: bool
    forward_transform: NDArray[np.float64]
    inverse_transform: NDArray[np.float64]
    seed: int
    input_sha256: str
    schema_version: str = FEATURE_SCHEMA_VERSION
    pipeline_version: str = FEATURE_PIPELINE_VERSION

    def to_dense(self) -> NDArray[np.float32]:
        """Expand sparse (coords, values) into a dense [R, R, R] grid."""
        fill = 1.0 if self.mode == "sdf" else 0.0
        dense = np.full(
            (self.resolution, self.resolution, self.resolution),
            fill,
            dtype=np.float32,
        )
        if self.coords.shape[0] > 0:
            dense[self.coords[:, 0], self.coords[:, 1], self.coords[:, 2]] = self.values
        return dense


def _mark_points(
    grid: NDArray[np.bool_],
    pts_vox: NDArray[np.float64],
    resolution: int,
) -> None:
    """Mark voxel cells overlapping 3D voxel-space points (clipped cleanly for padding=0)."""
    if pts_vox.shape[0] == 0:
        return
    rounded = np.rint(pts_vox).astype(np.int32)
    in_bounds = np.all((rounded >= -1) & (rounded <= resolution), axis=1)
    if not np.any(in_bounds):
        return
    valid = np.clip(rounded[in_bounds], 0, resolution - 1)
    grid[valid[:, 0], valid[:, 1], valid[:, 2]] = True


def _rasterize_surface(
    tri_vox: NDArray[np.float64],
    resolution: int,
) -> NDArray[np.bool_]:
    """Rasterize triangle surfaces densely onto a boolean [R, R, R] voxel grid."""
    surface = np.zeros((resolution, resolution, resolution), dtype=bool)
    if tri_vox.shape[0] == 0:
        return surface

    v0 = tri_vox[:, 0, :]
    v1 = tri_vox[:, 1, :]
    v2 = tri_vox[:, 2, :]

    e01 = np.linalg.norm(v1 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    e20 = np.linalg.norm(v0 - v2, axis=1)
    max_edge = np.maximum(np.maximum(e01, e12), e20)

    # At least two samples per voxel edge length so no surface voxel is skipped.
    subdivs = np.clip(np.ceil(max_edge * 2.0).astype(np.int32), 1, resolution)

    for n in np.unique(subdivs):
        mask = subdivs == n
        tv0 = v0[mask]
        tv1 = v1[mask]
        tv2 = v2[mask]

        ii, jj = np.nonzero(np.add.outer(np.arange(n + 1), np.arange(n + 1)) <= n)
        u = (ii.astype(np.float64) / float(n))[:, None]  # [K_n, 1]
        v = (jj.astype(np.float64) / float(n))[:, None]  # [K_n, 1]
        w = 1.0 - u - v

        k_pts = int(u.shape[0])
        chunk_tris = max(1, 200_000 // max(k_pts, 1))
        for start in range(0, tv0.shape[0], chunk_tris):
            end = min(start + chunk_tris, tv0.shape[0])
            c0 = tv0[start:end][:, None, :]
            c1 = tv1[start:end][:, None, :]
            c2 = tv2[start:end][:, None, :]
            samples = c0 * w[None, :, :] + c1 * u[None, :, :] + c2 * v[None, :, :]
            _mark_points(surface, samples.reshape(-1, 3), resolution)

    return surface


def _fill_interior_scanline(
    tri_vox: NDArray[np.float64],
    resolution: int,
) -> NDArray[np.bool_]:
    """Parity Z-scanline voxel interior fill on closed meshes."""
    if tri_vox.shape[0] == 0:
        return np.zeros((resolution, resolution, resolution), dtype=bool)

    x_coords = tri_vox[:, :, 0]
    y_coords = tri_vox[:, :, 1]
    z_coords = tri_vox[:, :, 2]

    # Small irrational-ish offsets keep integer voxel centers off triangle edges/vertices.
    off_x = 1.234e-4
    off_y = 2.345e-4

    tri_xmin = np.floor(np.min(x_coords, axis=1) - off_x).astype(np.int32)
    tri_xmax = np.ceil(np.max(x_coords, axis=1) - off_x).astype(np.int32)
    tri_ymin = np.min(y_coords, axis=1)
    tri_ymax = np.max(y_coords, axis=1)

    x0 = x_coords[:, 0]
    x1 = x_coords[:, 1]
    x2 = x_coords[:, 2]
    y0 = y_coords[:, 0]
    y1 = y_coords[:, 1]
    y2 = y_coords[:, 2]
    z0 = z_coords[:, 0]
    z1 = z_coords[:, 1]
    z2 = z_coords[:, 2]

    area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    non_vertical = np.abs(area2) > 1e-12

    crossings = np.zeros((resolution, resolution, resolution), dtype=np.int32)
    for iy in range(resolution):
        py = float(iy) + off_y
        active = np.flatnonzero(
            non_vertical
            & (tri_ymin <= py)
            & (tri_ymax >= py)
            & (tri_xmax >= 0)
            & (tri_xmin < resolution)
        )
        if active.size == 0:
            continue

        x_lo = np.maximum(tri_xmin[active], 0)
        x_hi = np.minimum(tri_xmax[active], resolution - 1)
        counts = np.maximum(x_hi - x_lo + 1, 0)
        total = int(np.sum(counts))
        if total == 0:
            continue

        tri_ids = np.repeat(active, counts)
        starts = np.repeat(x_lo, counts)
        # Segmented offset within each triangle's X-span [0 .. count-1].
        group_offsets = np.repeat(np.cumsum(counts) - counts, counts)
        ix_vals = starts + (np.arange(total, dtype=np.int32) - group_offsets)
        px = ix_vals.astype(np.float64) + off_x

        tx0 = x0[tri_ids]
        tx1 = x1[tri_ids]
        tx2 = x2[tri_ids]
        ty0 = y0[tri_ids]
        ty1 = y1[tri_ids]
        ty2 = y2[tri_ids]
        inv_a = 1.0 / area2[tri_ids]

        w0 = ((tx1 - px) * (ty2 - py) - (tx2 - px) * (ty1 - py)) * inv_a
        w1 = ((tx2 - px) * (ty0 - py) - (tx0 - px) * (ty2 - py)) * inv_a
        w2 = 1.0 - w0 - w1

        hits = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not np.any(hits):
            continue

        hit_tri = tri_ids[hits]
        hit_ix = ix_vals[hits]
        hit_z = w0[hits] * z0[hit_tri] + w1[hits] * z1[hit_tri] + w2[hits] * z2[hit_tri]
        hit_iz = np.ceil(hit_z).astype(np.int32)

        valid_z = hit_iz < resolution
        if np.any(valid_z):
            clamped_iz = np.maximum(hit_iz[valid_z], 0)
            np.add.at(crossings[:, iy, :], (hit_ix[valid_z], clamped_iz), 1)

    return np.asarray((np.cumsum(crossings, axis=2) % 2) == 1, dtype=bool)


def _compute_narrow_band_distances(
    surface_grid: NDArray[np.bool_],
    truncation_voxels: int,
) -> NDArray[np.float32]:
    """Compute Euclidean distance in voxel units up to truncation_voxels via 3D slices."""
    resolution = int(surface_grid.shape[0])
    dist_grid = np.full(
        (resolution, resolution, resolution),
        float(truncation_voxels + 1),
        dtype=np.float32,
    )
    t_range = range(-truncation_voxels, truncation_voxels + 1)
    t_sq = truncation_voxels * truncation_voxels

    for dx in t_range:
        for dy in t_range:
            rem_sq = t_sq - (dx * dx) - (dy * dy)
            if rem_sq < 0:
                continue
            max_dz = int(np.floor(np.sqrt(float(rem_sq))))
            for dz in range(-max_dz, max_dz + 1):
                dist = float(np.sqrt(float(dx * dx + dy * dy + dz * dz)))
                src_x = slice(max(0, -dx), min(resolution, resolution - dx))
                dst_x = slice(max(0, dx), min(resolution, resolution + dx))
                src_y = slice(max(0, -dy), min(resolution, resolution - dy))
                dst_y = slice(max(0, dy), min(resolution, resolution + dy))
                src_z = slice(max(0, -dz), min(resolution, resolution - dz))
                dst_z = slice(max(0, dz), min(resolution, resolution + dz))

                src_mask = surface_grid[src_x, src_y, src_z]
                if not np.any(src_mask):
                    continue
                target_slice = dist_grid[dst_x, dst_y, dst_z]
                target_slice[src_mask] = np.minimum(target_slice[src_mask], dist)

    return dist_grid


def build_voxel_grid(
    mesh: CanonicalMesh,
    *,
    resolution: int = 64,
    mode: VoxelMode = "occupancy",
    truncation_voxels: int = 3,
    padding: float = 0.05,
    fill_interior: bool = True,
    seed: int = 0,
) -> VoxelGridFeature:
    """Build deterministic sparse occupancy or truncated SDF voxel grid in [64^3..128^3]."""
    if not (MIN_VOXEL_RESOLUTION <= resolution <= MAX_VOXEL_RESOLUTION):
        msg = (
            f"resolution must be in "
            f"[{MIN_VOXEL_RESOLUTION}, {MAX_VOXEL_RESOLUTION}], got {resolution}."
        )
        raise ValueError(msg)
    if mode not in ("occupancy", "sdf"):
        raise ValueError(f"mode must be 'occupancy' or 'sdf', got {mode!r}.")
    if truncation_voxels < 1:
        raise ValueError("truncation_voxels must be >= 1.")
    if padding < 0.0:
        raise ValueError("padding must be non-negative.")

    bbox_tf = compute_unit_bbox_transform(mesh.vertices, padding=padding)
    world_to_voxel, voxel_to_world, voxel_size_meters = compose_voxel_transforms(
        bbox_tf, resolution
    )
    input_sha256 = mesh.meta.sha256 or compute_canonical_hash(mesh)

    if mesh.faces.shape[0] == 0 or mesh.vertices.shape[0] == 0:
        return VoxelGridFeature(
            coords=np.zeros((0, 3), dtype=np.int32),
            values=np.zeros((0,), dtype=np.float32),
            resolution=int(resolution),
            mode=mode,
            truncation_voxels=int(truncation_voxels),
            voxel_size_meters=voxel_size_meters,
            is_signed=False,
            forward_transform=world_to_voxel,
            inverse_transform=voxel_to_world,
            seed=int(seed),
            input_sha256=input_sha256,
        )

    verts_vox = apply_affine_points(mesh.vertices, world_to_voxel)
    tri_vox = verts_vox[mesh.faces]
    surface_grid = _rasterize_surface(tri_vox, resolution)

    adj = build_topology_adjacency(mesh.faces, int(mesh.vertices.shape[0]))
    is_closed = bool(fill_interior and adj.boundary_edges.shape[0] == 0)
    if is_closed:
        interior_grid = _fill_interior_scanline(tri_vox, resolution)
    else:
        interior_grid = np.zeros((resolution, resolution, resolution), dtype=bool)

    if mode == "occupancy":
        occupied = surface_grid | interior_grid
        coords = np.argwhere(occupied).astype(np.int32)
        values = np.ones((coords.shape[0],), dtype=np.float32)
    else:
        dist_grid = _compute_narrow_band_distances(surface_grid, truncation_voxels)
        active = dist_grid <= float(truncation_voxels)
        coords = np.argwhere(active).astype(np.int32)
        norm_dist = dist_grid[active] / float(truncation_voxels)
        if is_closed:
            neg_mask = interior_grid[active] & (~surface_grid[active])
            norm_dist = np.where(neg_mask, -norm_dist, norm_dist)
        values = norm_dist.astype(np.float32)

    return VoxelGridFeature(
        coords=coords,
        values=values,
        resolution=int(resolution),
        mode=mode,
        truncation_voxels=int(truncation_voxels),
        voxel_size_meters=voxel_size_meters,
        is_signed=is_closed,
        forward_transform=world_to_voxel,
        inverse_transform=voxel_to_world,
        seed=int(seed),
        input_sha256=input_sha256,
    )

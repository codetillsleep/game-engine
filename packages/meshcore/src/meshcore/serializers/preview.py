"""Preview GLB export and headless 512px WebP thumbnail rendering (P1-17)."""

from __future__ import annotations

import io

import numpy as np
import trimesh
from PIL import Image

from meshcore.canonical import CanonicalMesh


def export_preview_glb(mesh: CanonicalMesh) -> bytes:
    """Export a CanonicalMesh into a browser-ready glTF 2.0 binary (preview.glb)."""
    tm = trimesh.Trimesh(
        vertices=mesh.vertices,
        faces=mesh.faces,
        vertex_normals=mesh.vertex_normals,
        process=False,
    )
    if mesh.vertex_colors is not None:
        tm.visual = trimesh.visual.ColorVisuals(mesh=tm, vertex_colors=mesh.vertex_colors)
    elif mesh.materials:
        bcf = mesh.materials[0].base_color_factor
        rgba = np.array(
            [
                int(max(0, min(255, round(bcf[0] * 255)))),
                int(max(0, min(255, round(bcf[1] * 255)))),
                int(max(0, min(255, round(bcf[2] * 255)))),
                int(max(0, min(255, round(bcf[3] * 255)))),
            ],
            dtype=np.uint8,
        )
        tm.visual = trimesh.visual.ColorVisuals(
            mesh=tm,
            vertex_colors=np.tile(rgba, (len(mesh.vertices), 1)),
        )
    exported = tm.export(file_type="glb")
    if not isinstance(exported, (bytes, bytearray)):
        raise ValueError("Unexpected GLB export output type.")
    return bytes(exported)


def render_thumbnail_webp(mesh: CanonicalMesh, *, size: int = 512) -> bytes:
    """Render a headless 512x512 WebP studio preview thumbnail using NumPy + Pillow."""
    verts = mesh.vertices.astype(np.float64)
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    extent = float(np.max(verts.max(axis=0) - verts.min(axis=0)))
    scale = 1.0 / max(extent, 1e-6)
    centered = (verts - center) * scale

    yaw = np.deg2rad(30.0)
    pitch = np.deg2rad(18.0)
    ry = np.array(
        [[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(pitch), -np.sin(pitch)],
            [0.0, np.sin(pitch), np.cos(pitch)],
        ],
        dtype=np.float64,
    )
    rot = rx @ ry
    cam_verts = centered @ rot.T
    cam_normals = mesh.face_normals.astype(np.float64) @ rot.T

    margin = size * 0.14
    span = (size - 2.0 * margin) * 0.72
    sx = cam_verts[:, 0] * span + size * 0.5
    sy = -cam_verts[:, 1] * span + size * 0.5
    sz = cam_verts[:, 2]

    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    zbuf = np.full((size, size), -np.inf, dtype=np.float64)

    light_dir = np.array([0.4, 0.7, 0.6], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    base_rgb = np.array([185.0, 198.0, 215.0], dtype=np.float64)
    if mesh.materials:
        bcf = mesh.materials[0].base_color_factor
        base_rgb = np.array([bcf[0] * 255.0, bcf[1] * 255.0, bcf[2] * 255.0], dtype=np.float64)

    faces = mesh.faces
    for f_idx in range(faces.shape[0]):
        i0, i1, i2 = int(faces[f_idx, 0]), int(faces[f_idx, 1]), int(faces[f_idx, 2])
        x0, y0, z0 = float(sx[i0]), float(sy[i0]), float(sz[i0])
        x1, y1, z1 = float(sx[i1]), float(sy[i1]), float(sz[i1])
        x2, y2, z2 = float(sx[i2]), float(sy[i2]), float(sz[i2])

        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-4:
            continue

        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5

        w0 = ((x1 - xs) * (y2 - ys) - (y1 - ys) * (x2 - xs)) / area
        w1 = ((x2 - xs) * (y0 - ys) - (y2 - ys) * (x0 - xs)) / area
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if not np.any(inside):
            continue

        z_vals = w0 * z0 + w1 * z1 + w2 * z2
        z_slice = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        vis = inside & (z_vals > z_slice)
        if not np.any(vis):
            continue

        z_slice[vis] = z_vals[vis]
        ndotl = float(abs(np.dot(cam_normals[f_idx], light_dir)))
        shade = 0.25 + 0.75 * ndotl
        color = np.clip(base_rgb * shade, 0.0, 255.0).astype(np.uint8)
        canvas[min_y : max_y + 1, min_x : max_x + 1][vis] = color

    out = io.BytesIO()
    Image.fromarray(canvas, mode="RGB").save(out, format="WEBP", quality=88)
    return out.getvalue()

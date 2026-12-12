"""Frozen CC0-1.0 procedural golden test set generator and verifier (P2-12)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import trimesh

from meshcore.analysis import analyze_mesh
from meshcore.parsers import SupportedFormat, parse_mesh_bytes


def _open_cylinder_obj(radius: float = 0.5, height: float = 1.6, segs: int = 24) -> bytes:
    lines: list[str] = []
    for y in (-0.5 * height, 0.0, 0.5 * height):
        for i in range(segs):
            th = 2.0 * math.pi * i / segs
            lines.append(f"v {radius * math.cos(th):.6f} {y:.6f} {radius * math.sin(th):.6f}")
    for ring in range(2):
        r0 = ring * segs + 1
        r1 = (ring + 1) * segs + 1
        for i in range(segs):
            inext = (i + 1) % segs
            a, b, c, d = r0 + i, r0 + inext, r1 + i, r1 + inext
            lines.append(f"f {a} {c} {b}")
            lines.append(f"f {b} {c} {d}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _open_cube_obj(size: float = 1.0) -> bytes:
    h = 0.5 * size
    verts = [
        (-h, -h, -h),
        (h, -h, -h),
        (h, h, -h),
        (-h, h, -h),
        (-h, -h, h),
        (h, -h, h),
        (h, h, h),
        (-h, h, h),
    ]
    faces = [
        (1, 3, 2),
        (1, 4, 3),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 4, 8),
        (3, 8, 7),
        (4, 1, 5),
        (4, 5, 8),
    ]
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _humanoid_proxy_glb() -> bytes:
    pelvis = trimesh.creation.box(extents=[0.32, 0.16, 0.20])
    pelvis.apply_translation([0.0, 0.92, 0.0])
    torso = trimesh.creation.box(extents=[0.38, 0.44, 0.22])
    torso.apply_translation([0.0, 1.24, 0.0])
    head = trimesh.creation.icosphere(subdivisions=2, radius=0.13)
    head.apply_translation([0.0, 1.63, 0.0])
    arm_l = trimesh.creation.box(extents=[0.52, 0.09, 0.09])
    arm_l.apply_translation([0.46, 1.38, 0.0])
    arm_r = trimesh.creation.box(extents=[0.52, 0.09, 0.09])
    arm_r.apply_translation([-0.46, 1.38, 0.0])
    leg_l = trimesh.creation.box(extents=[0.12, 0.80, 0.12])
    leg_l.apply_translation([0.11, 0.40, 0.0])
    leg_r = trimesh.creation.box(extents=[0.12, 0.80, 0.12])
    leg_r.apply_translation([-0.11, 0.40, 0.0])
    combined = cast(
        trimesh.Trimesh,
        trimesh.util.concatenate([pelvis, torso, head, arm_l, arm_r, leg_l, leg_r]),
    )
    exported = combined.export(file_type="glb")
    if not isinstance(exported, bytes):
        raise TypeError("Expected binary GLB output from trimesh export.")
    return exported


def generate_golden_meshes(output_dir: Path) -> Path:
    """Create deterministic CC0-1.0 golden meshes, manifest.jsonl, and manifest.sha256."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, str, bytes, SupportedFormat]] = [
        ("golden_humanoid_proxy", "humanoid_proxy.glb", _humanoid_proxy_glb(), SupportedFormat.GLB),
        (
            "golden_sphere_r1",
            "sphere_r1.glb",
            bytes(trimesh.creation.icosphere(subdivisions=3, radius=1.0).export(file_type="glb")),
            SupportedFormat.GLB,
        ),
        (
            "golden_torus_g1",
            "torus_g1.glb",
            bytes(
                trimesh.creation.torus(
                    major_radius=1.0,
                    minor_radius=0.35,
                    major_sections=32,
                    minor_sections=16,
                ).export(file_type="glb")
            ),
            SupportedFormat.GLB,
        ),
        (
            "golden_cube_unit",
            "cube_unit.glb",
            bytes(trimesh.creation.box(extents=[1.0, 1.0, 1.0]).export(file_type="glb")),
            SupportedFormat.GLB,
        ),
        ("golden_cylinder_open", "cylinder_open.obj", _open_cylinder_obj(), SupportedFormat.OBJ),
        ("golden_open_cube", "repair_target_open.obj", _open_cube_obj(), SupportedFormat.OBJ),
    ]

    manifest_rows: list[dict[str, Any]] = []
    checksum_lines: list[str] = []

    for item_id, filename, raw_bytes, fmt in specs:
        target = output_dir / filename
        target.write_bytes(raw_bytes)
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        mesh = parse_mesh_bytes(raw_bytes, source_format=fmt)
        report = analyze_mesh(mesh)

        row = {
            "item_id": item_id,
            "file_path": filename,
            "source_asset_id": item_id,
            "artist_id": "ai3d_synthetic_golden",
            "category": "humanoid" if "humanoid" in item_id else "prop",
            "license_id": "CC0-1.0",
            "license_verified": True,
            "source_type": "synthetic",
            "is_golden": True,
            "raw_sha256": raw_sha,
            "canonical_sha256": mesh.meta.sha256,
            "vertex_count": report.topology.vertex_count,
            "face_count": report.topology.face_count,
            "genus": report.topology.genus,
            "is_watertight": report.topology.is_watertight,
        }
        manifest_rows.append(row)
        checksum_lines.append(f"{raw_sha}  {filename}")

    manifest_path = output_dir / "manifest.jsonl"
    manifest_bytes = (
        "\n".join(json.dumps(r, sort_keys=True) for r in manifest_rows) + "\n"
    ).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    checksum_lines.append(f"{manifest_sha}  manifest.jsonl")

    lock_path = output_dir / "manifest.sha256"
    lock_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    _ = np.float32  # Keep numpy referenced cleanly if needed later
    return manifest_path


def verify_frozen_golden_set(output_dir: Path) -> bool:
    """Verify every frozen golden fixture & manifest.jsonl against manifest.sha256."""
    lock_path = output_dir / "manifest.sha256"
    if not lock_path.exists():
        return False

    entries = [
        line.strip() for line in lock_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not entries:
        return False

    for line in entries:
        expected_sha, rel_name = line.split(maxsplit=1)
        file_path = output_dir / rel_name.strip()
        if not file_path.exists():
            return False
        actual_sha = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            return False
    return True

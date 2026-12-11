"""Deterministic NPZ + JSON sidecar serialization for CanonicalMesh (P1-13)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import (
    SCHEMA_VERSION,
    CanonicalMesh,
    CanonicalMeta,
    MaterialInfo,
    SkeletonSkinInfo,
    compute_canonical_hash,
)


def serialize_canonical_bytes(mesh: CanonicalMesh) -> tuple[bytes, bytes]:
    """Serialize CanonicalMesh into (canonical.npz bytes, canonical.json bytes)."""
    arrays: dict[str, NDArray[Any]] = {
        "vertices": mesh.vertices,
        "faces": mesh.faces,
        "face_to_polygon": mesh.face_to_polygon,
        "vertex_normals": mesh.vertex_normals,
        "face_normals": mesh.face_normals,
        "transform_to_source": mesh.transform_to_source,
    }
    if mesh.uv is not None and mesh.loop_to_vertex is not None:
        arrays["uv"] = mesh.uv
        arrays["loop_to_vertex"] = mesh.loop_to_vertex
    if mesh.vertex_colors is not None:
        arrays["vertex_colors"] = mesh.vertex_colors
    if mesh.skeleton is not None:
        arrays["bone_parents"] = mesh.skeleton.bone_parents
        arrays["rest_matrices"] = mesh.skeleton.rest_matrices
        arrays["skin_idx"] = mesh.skeleton.skin_idx
        arrays["skin_w"] = mesh.skeleton.skin_w

    npz_buf = io.BytesIO()
    savez_fn: Any = np.savez_compressed
    savez_fn(npz_buf, **arrays)

    sidecar: dict[str, Any] = {
        "meta": mesh.meta.to_dict(),
        "materials": [mat.to_dict() for mat in mesh.materials],
        "skeleton_meta": (
            {
                "bone_names": mesh.skeleton.bone_names,
                "animation_names": mesh.skeleton.animation_names,
            }
            if mesh.skeleton is not None
            else None
        ),
    }
    if not mesh.meta.sha256:
        sidecar["meta"]["sha256"] = compute_canonical_hash(mesh)
    json_bytes = json.dumps(sidecar, sort_keys=True, indent=2).encode("utf-8")
    return npz_buf.getvalue(), json_bytes


def deserialize_canonical_bytes(npz_bytes: bytes, json_bytes: bytes) -> CanonicalMesh:
    """Deserialize CanonicalMesh from canonical.npz + canonical.json and verify hash."""
    sidecar = json.loads(json_bytes.decode("utf-8"))
    meta = CanonicalMeta.from_dict(sidecar["meta"])
    if meta.schema_version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported CanonicalMesh schema_version: {meta.schema_version}")

    materials = [MaterialInfo.from_dict(item) for item in sidecar.get("materials", [])]
    skeleton_meta = sidecar.get("skeleton_meta")

    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as archive:
        uv = archive["uv"].astype(np.float32) if "uv" in archive else None
        loop_to_vertex = (
            archive["loop_to_vertex"].astype(np.int32) if "loop_to_vertex" in archive else None
        )
        vertex_colors = (
            archive["vertex_colors"].astype(np.uint8) if "vertex_colors" in archive else None
        )
        skeleton: SkeletonSkinInfo | None = None
        if skeleton_meta is not None and "bone_parents" in archive:
            skeleton = SkeletonSkinInfo(
                bone_names=[str(b) for b in skeleton_meta["bone_names"]],
                bone_parents=archive["bone_parents"].astype(np.int32),
                rest_matrices=archive["rest_matrices"].astype(np.float32),
                skin_idx=archive["skin_idx"].astype(np.int32),
                skin_w=archive["skin_w"].astype(np.float32),
                animation_names=[str(a) for a in skeleton_meta.get("animation_names", [])],
            )

        mesh = CanonicalMesh(
            vertices=archive["vertices"].astype(np.float32),
            faces=archive["faces"].astype(np.int32),
            face_to_polygon=archive["face_to_polygon"].astype(np.int32),
            vertex_normals=archive["vertex_normals"].astype(np.float32),
            face_normals=archive["face_normals"].astype(np.float32),
            transform_to_source=archive["transform_to_source"].astype(np.float64),
            meta=meta,
            uv=uv,
            loop_to_vertex=loop_to_vertex,
            vertex_colors=vertex_colors,
            materials=materials,
            skeleton=skeleton,
        )

    actual_hash = compute_canonical_hash(mesh)
    if meta.sha256 and actual_hash != meta.sha256:
        raise ValueError("CanonicalMesh SHA-256 checksum mismatch.")
    return mesh


def save_canonical_mesh(mesh: CanonicalMesh, output_dir: Path) -> tuple[Path, Path]:
    """Write canonical.npz and canonical.json into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_bytes, json_bytes = serialize_canonical_bytes(mesh)
    npz_path = output_dir / "canonical.npz"
    json_path = output_dir / "canonical.json"
    npz_path.write_bytes(npz_bytes)
    json_path.write_bytes(json_bytes)
    return npz_path, json_path


def load_canonical_mesh(input_dir: Path) -> CanonicalMesh:
    """Load and verify CanonicalMesh from canonical.npz + canonical.json in input_dir."""
    return deserialize_canonical_bytes(
        (input_dir / "canonical.npz").read_bytes(),
        (input_dir / "canonical.json").read_bytes(),
    )

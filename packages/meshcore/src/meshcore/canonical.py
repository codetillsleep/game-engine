"""CanonicalMesh contract and deterministic hashing per AI_3D_PLATFORM.prd Section 5.1."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = "1.0.0"


def _le_bytes(arr: NDArray[Any]) -> bytes:
    """Return deterministic little-endian C-contiguous raw bytes for hashing."""
    contiguous = np.ascontiguousarray(arr)
    if contiguous.dtype.byteorder == ">" or (
        contiguous.dtype.byteorder == "=" and np.little_endian is False
    ):
        contiguous = contiguous.byteswap()
    return contiguous.tobytes()


@dataclass(frozen=True)
class MaterialInfo:
    """Extracted PBR metallic-roughness material metadata."""

    name: str
    base_color_factor: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    metallic_factor: float = 0.0
    roughness_factor: float = 0.8
    base_color_texture: str | None = None
    normal_texture: str | None = None
    metallic_roughness_texture: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_color_factor": list(self.base_color_factor),
            "metallic_factor": self.metallic_factor,
            "roughness_factor": self.roughness_factor,
            "base_color_texture": self.base_color_texture,
            "normal_texture": self.normal_texture,
            "metallic_roughness_texture": self.metallic_roughness_texture,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaterialInfo:
        bcf = data.get("base_color_factor", [0.8, 0.8, 0.8, 1.0])
        return cls(
            name=str(data.get("name", "default")),
            base_color_factor=(float(bcf[0]), float(bcf[1]), float(bcf[2]), float(bcf[3])),
            metallic_factor=float(data.get("metallic_factor", 0.0)),
            roughness_factor=float(data.get("roughness_factor", 0.8)),
            base_color_texture=data.get("base_color_texture"),
            normal_texture=data.get("normal_texture"),
            metallic_roughness_texture=data.get("metallic_roughness_texture"),
        )


@dataclass
class SkeletonSkinInfo:
    """Read-only existing skeleton, skin weights (K<=8), and animation names."""

    bone_names: list[str]
    bone_parents: NDArray[np.int32]
    rest_matrices: NDArray[np.float32]
    skin_idx: NDArray[np.int32]
    skin_w: NDArray[np.float32]
    animation_names: list[str] = field(default_factory=list)

    def validate(self, num_vertices: int) -> None:
        num_joints = len(self.bone_names)
        if num_joints == 0:
            raise ValueError("Skeleton must define at least one bone.")
        if self.bone_parents.shape != (num_joints,) or self.bone_parents.dtype != np.int32:
            raise ValueError("bone_parents must be int32 [J].")
        if self.rest_matrices.shape != (num_joints, 4, 4) or self.rest_matrices.dtype != np.float32:
            raise ValueError("rest_matrices must be float32 [J, 4, 4].")
        if self.skin_idx.ndim != 2 or self.skin_idx.shape[0] != num_vertices:
            raise ValueError("skin_idx must have shape [N, K].")
        k = self.skin_idx.shape[1]
        if not 1 <= k <= 8:
            raise ValueError("Skin weight influences per vertex must satisfy 1 <= K <= 8.")
        if self.skin_idx.dtype != np.int32:
            raise ValueError("skin_idx must be int32.")
        if self.skin_w.shape != (num_vertices, k) or self.skin_w.dtype != np.float32:
            raise ValueError("skin_w must be float32 [N, K].")
        if not np.all(np.isfinite(self.skin_w)) or not np.all(np.isfinite(self.rest_matrices)):
            raise ValueError("Skeleton arrays must be finite.")


@dataclass
class CanonicalMeta:
    """Sidecar metadata stored in canonical.json."""

    source_format: str
    units: str = "meters"
    sha256: str = ""
    schema_version: str = SCHEMA_VERSION
    source_units: str = "meters"
    source_up: str = "+Y"
    bbox_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    topology_stats: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    has_skeleton: bool = False
    has_animation: bool = False
    animation_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_format": self.source_format,
            "units": self.units,
            "sha256": self.sha256,
            "source_units": self.source_units,
            "source_up": self.source_up,
            "bbox_min": list(self.bbox_min),
            "bbox_max": list(self.bbox_max),
            "topology_stats": self.topology_stats,
            "warnings": self.warnings,
            "has_skeleton": self.has_skeleton,
            "has_animation": self.has_animation,
            "animation_names": self.animation_names,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CanonicalMeta:
        bmin = data.get("bbox_min", [0.0, 0.0, 0.0])
        bmax = data.get("bbox_max", [0.0, 0.0, 0.0])
        return cls(
            schema_version=str(data["schema_version"]),
            source_format=str(data["source_format"]),
            units=str(data.get("units", "meters")),
            sha256=str(data.get("sha256", "")),
            source_units=str(data.get("source_units", "meters")),
            source_up=str(data.get("source_up", "+Y")),
            bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
            bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
            topology_stats={str(k): int(v) for k, v in data.get("topology_stats", {}).items()},
            warnings=[str(w) for w in data.get("warnings", [])],
            has_skeleton=bool(data.get("has_skeleton", False)),
            has_animation=bool(data.get("has_animation", False)),
            animation_names=[str(a) for a in data.get("animation_names", [])],
        )


@dataclass
class CanonicalMesh:
    """Canonical normalized 3D mesh representation (right-handed, +Y up, +Z forward, meters)."""

    vertices: NDArray[np.float32]
    faces: NDArray[np.int32]
    face_to_polygon: NDArray[np.int32]
    vertex_normals: NDArray[np.float32]
    face_normals: NDArray[np.float32]
    transform_to_source: NDArray[np.float64]
    meta: CanonicalMeta
    uv: NDArray[np.float32] | None = None
    loop_to_vertex: NDArray[np.int32] | None = None
    vertex_colors: NDArray[np.uint8] | None = None
    materials: list[MaterialInfo] = field(default_factory=list)
    skeleton: SkeletonSkinInfo | None = None

    def __post_init__(self) -> None:
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or self.vertices.shape[0] == 0:
            raise ValueError("vertices must be non-empty [N, 3].")
        if self.vertices.dtype != np.float32:
            raise ValueError("vertices must be float32.")
        if not np.all(np.isfinite(self.vertices)):
            raise ValueError("vertices contain NaN or Inf values.")

        n_verts = self.vertices.shape[0]
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or self.faces.shape[0] == 0:
            raise ValueError("faces must be non-empty [M, 3].")
        if self.faces.dtype != np.int32:
            raise ValueError("faces must be int32.")
        if int(np.min(self.faces)) < 0 or int(np.max(self.faces)) >= n_verts:
            raise ValueError("faces contain out-of-range vertex indices.")

        n_faces = self.faces.shape[0]
        if self.face_to_polygon.shape != (n_faces,) or self.face_to_polygon.dtype != np.int32:
            raise ValueError("face_to_polygon must be int32 [M].")
        if self.vertex_normals.shape != (n_verts, 3) or self.vertex_normals.dtype != np.float32:
            raise ValueError("vertex_normals must be float32 [N, 3].")
        if self.face_normals.shape != (n_faces, 3) or self.face_normals.dtype != np.float32:
            raise ValueError("face_normals must be float32 [M, 3].")
        if not np.all(np.isfinite(self.vertex_normals)) or not np.all(
            np.isfinite(self.face_normals)
        ):
            raise ValueError("normals must be finite.")

        if (self.uv is None) != (self.loop_to_vertex is None):
            raise ValueError("uv and loop_to_vertex must both be provided or both be None.")
        if self.uv is not None and self.loop_to_vertex is not None:
            if self.uv.ndim != 2 or self.uv.shape[1] != 2 or self.uv.dtype != np.float32:
                raise ValueError("uv must be float32 [L, 2].")
            if (
                self.loop_to_vertex.shape != (self.uv.shape[0],)
                or self.loop_to_vertex.dtype != np.int32
            ):
                raise ValueError("loop_to_vertex must be int32 [L].")
            if self.uv.shape[0] > 0 and (
                int(np.min(self.loop_to_vertex)) < 0 or int(np.max(self.loop_to_vertex)) >= n_verts
            ):
                raise ValueError("loop_to_vertex contains out-of-range vertex indices.")

        if self.vertex_colors is not None and (
            self.vertex_colors.shape != (n_verts, 4) or self.vertex_colors.dtype != np.uint8
        ):
            raise ValueError("vertex_colors must be uint8 [N, 4].")

        if (
            self.transform_to_source.shape != (4, 4)
            or self.transform_to_source.dtype != np.float64
            or not np.all(np.isfinite(self.transform_to_source))
        ):
            raise ValueError("transform_to_source must be finite float64 [4, 4].")

        if self.skeleton is not None:
            self.skeleton.validate(n_verts)


def compute_canonical_hash(mesh: CanonicalMesh) -> str:
    """Compute deterministic SHA-256 hash over canonical mesh arrays in fixed order."""
    h = hashlib.sha256()
    for name, arr in (
        ("vertices", mesh.vertices),
        ("faces", mesh.faces),
        ("face_to_polygon", mesh.face_to_polygon),
        ("vertex_normals", mesh.vertex_normals),
        ("face_normals", mesh.face_normals),
        ("transform_to_source", mesh.transform_to_source),
    ):
        h.update(name.encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(_le_bytes(arr))

    if mesh.uv is not None and mesh.loop_to_vertex is not None:
        h.update(b"uv")
        h.update(_le_bytes(mesh.uv))
        h.update(b"loop_to_vertex")
        h.update(_le_bytes(mesh.loop_to_vertex))

    if mesh.vertex_colors is not None:
        h.update(b"vertex_colors")
        h.update(_le_bytes(mesh.vertex_colors))

    if mesh.skeleton is not None:
        h.update(b"skeleton")
        h.update(_le_bytes(mesh.skeleton.bone_parents))
        h.update(_le_bytes(mesh.skeleton.rest_matrices))
        h.update(_le_bytes(mesh.skeleton.skin_idx))
        h.update(_le_bytes(mesh.skeleton.skin_w))

    return h.hexdigest()


def source_bbox(mesh: CanonicalMesh) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Transform canonical vertices back into source coordinates and return (min, max)."""
    verts64 = mesh.vertices.astype(np.float64)
    ones = np.ones((verts64.shape[0], 1), dtype=np.float64)
    hom = np.hstack([verts64, ones])
    restored = (hom @ mesh.transform_to_source.T)[:, :3]
    return restored.min(axis=0), restored.max(axis=0)

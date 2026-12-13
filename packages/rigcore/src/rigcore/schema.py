"""Rig contract, sparse skin weights, and deterministic serialization (PRD Section 5.4, P3-01)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "1.0.0"

TemplateName = Literal["H-Core", "H-Full"]


class BoneRecord(BaseModel):
    """Single canonical skeleton bone definition in rest pose (+Y up, +Z forward, meters)."""

    id: int = Field(ge=0)
    name: str = Field(min_length=1, max_length=64)
    parent: str | None = None
    head: tuple[float, float, float]
    tail: tuple[float, float, float]
    roll_deg: float = 0.0
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_geometry(self) -> BoneRecord:
        coords = (*self.head, *self.tail, self.roll_deg, self.confidence)
        if not all(math.isfinite(val) for val in coords):
            raise ValueError(f"Bone '{self.name}' contains non-finite coordinates or attributes.")
        if math.dist(self.head, self.tail) <= 1e-6:
            raise ValueError(f"Bone '{self.name}' has degenerate zero length (head == tail).")
        return self


class SkinBindingRef(BaseModel):
    """Reference to sparse per-vertex skin weights stored alongside rig.json."""

    format: Literal["sparse"] = "sparse"
    max_influences: int = Field(default=8, ge=1, le=8)
    file: str = Field(default="weights.npz", min_length=1)


class RigProvenance(BaseModel):
    """Model/pipeline provenance attached to every generated or canonicalized rig."""

    model: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    input_sha256: str = Field(default="")


class Rig(BaseModel):
    """Validated canonical rig contract matching PRD Section 5.4."""

    schema_version: str = SCHEMA_VERSION
    template: TemplateName
    units: Literal["meters"] = "meters"
    up: Literal["+Y"] = "+Y"
    forward: Literal["+Z"] = "+Z"
    bones: list[BoneRecord] = Field(min_length=1)
    skin: SkinBindingRef = Field(default_factory=SkinBindingRef)
    provenance: RigProvenance

    @model_validator(mode="after")
    def _validate_hierarchy(self) -> Rig:
        names: list[str] = []
        seen_names: set[str] = set()
        for expected_id, bone in enumerate(self.bones):
            if bone.id != expected_id:
                raise ValueError(
                    f"Bone '{bone.name}' id={bone.id} must match sequential index {expected_id}."
                )
            if bone.name in seen_names:
                raise ValueError(f"Duplicate bone name '{bone.name}' in rig.")
            seen_names.add(bone.name)
            names.append(bone.name)

        roots = [bone for bone in self.bones if bone.parent is None]
        if len(roots) != 1 or roots[0].name != "hips":
            root_names = [b.name for b in roots]
            raise ValueError(f"Rig must have single root named 'hips', got roots={root_names}.")

        parent_by_name = {bone.name: bone.parent for bone in self.bones}
        for bone in self.bones:
            if bone.parent is not None:
                if bone.parent == bone.name:
                    raise ValueError(f"Bone '{bone.name}' cannot parent itself.")
                if bone.parent not in seen_names:
                    raise ValueError(
                        f"Bone '{bone.name}' references missing parent '{bone.parent}'."
                    )

        max_steps = len(names) + 1
        for bone in self.bones:
            curr: str | None = bone.name
            steps = 0
            while curr is not None:
                steps += 1
                if steps > max_steps:
                    raise ValueError(f"Cycle detected in bone hierarchy involving '{bone.name}'.")
                curr = parent_by_name[curr]

        return self


@dataclass(frozen=True)
class SparseSkinWeights:
    """Per-vertex sparse skinning arrays indices [N, K] (int32) and weights [N, K] (float32)."""

    indices: NDArray[np.int32]
    weights: NDArray[np.float32]

    @property
    def num_vertices(self) -> int:
        return int(self.indices.shape[0])

    @property
    def max_influences(self) -> int:
        return int(self.indices.shape[1])

    def validate(self, num_bones: int, *, weight_tol: float = 1e-3) -> None:
        """Verify shapes, dtypes, finite bounds, valid bone IDs, and per-vertex sum=1."""
        if self.indices.ndim != 2:
            raise ValueError("indices must be a 2D array [N, K].")
        n, k = self.indices.shape
        if n == 0 or not 1 <= k <= 8:
            raise ValueError(f"Invalid skin array shape {self.indices.shape}; need N>=1, 1<=K<=8.")
        if self.indices.dtype != np.int32:
            raise ValueError(f"indices dtype must be int32, got {self.indices.dtype}.")
        if self.weights.shape != (n, k) or self.weights.dtype != np.float32:
            raise ValueError(
                f"weights must be float32 with shape {(n, k)}, got "
                f"{self.weights.dtype} {self.weights.shape}."
            )
        if not np.all(np.isfinite(self.weights)):
            raise ValueError("Skin weights contain NaN or Inf.")
        if np.any(self.weights < -1e-7):
            raise ValueError("Skin weights cannot be negative.")
        if num_bones <= 0:
            raise ValueError("num_bones must be positive.")

        bad_idx = (self.indices < 0) | (self.indices >= num_bones)
        if np.any(bad_idx):
            raise ValueError(f"Skin indices out of valid range [0, {num_bones}).")

        row_sums = np.sum(self.weights.astype(np.float64), axis=1)
        if np.any(np.abs(row_sums - 1.0) > weight_tol):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"Vertex skin weights must sum to 1.0 +- {weight_tol} (max err {max_err})."
            )

    def prepare_export_weights(
        self,
        *,
        max_influences: int = 4,
        prune_threshold: float = 0.01,
    ) -> SparseSkinWeights:
        """Prune tiny weights (<0.01), cap to max_influences (<=4), and renormalize sum=1."""
        if not 1 <= max_influences <= 8:
            raise ValueError("max_influences must be within [1, 8].")
        n, k_in = self.indices.shape
        k_out = max(1, min(max_influences, k_in))

        out_idx = np.zeros((n, k_out), dtype=np.int32)
        out_w = np.zeros((n, k_out), dtype=np.float32)

        for vi in range(n):
            merged: dict[int, float] = {}
            for slot in range(k_in):
                w_val = float(self.weights[vi, slot])
                if w_val <= 0.0 or not math.isfinite(w_val):
                    continue
                b_idx = int(self.indices[vi, slot])
                merged[b_idx] = merged.get(b_idx, 0.0) + w_val

            if not merged:
                out_idx[vi, 0] = 0
                out_w[vi, 0] = 1.0
                continue

            sorted_pairs = sorted(merged.items(), key=lambda pair: (-pair[1], pair[0]))
            kept = [
                (b_idx, w_val)
                for b_idx, w_val in sorted_pairs[:k_out]
                if w_val >= prune_threshold
            ]
            if not kept:
                kept = [sorted_pairs[0]]

            total = sum(w_val for _, w_val in kept)
            if total <= 0.0:
                kept = [(kept[0][0], 1.0)]
                total = 1.0

            for slot, (b_idx, w_val) in enumerate(kept):
                out_idx[vi, slot] = b_idx
                out_w[vi, slot] = float(w_val / total)

        return SparseSkinWeights(
            indices=np.ascontiguousarray(out_idx, dtype=np.int32),
            weights=np.ascontiguousarray(out_w, dtype=np.float32),
        )

    def save_npz(self, path: str | Path) -> Path:
        """Save sparse skin weights deterministically to compressed NPZ."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            indices=np.ascontiguousarray(self.indices, dtype=np.int32),
            weights=np.ascontiguousarray(self.weights, dtype=np.float32),
        )
        return out_path

    @classmethod
    def load_npz(cls, path: str | Path) -> SparseSkinWeights:
        """Load sparse skin weights from NPZ without pickle deserialization."""
        with np.load(Path(path), allow_pickle=False) as archive:
            indices = np.asarray(archive["indices"], dtype=np.int32)
            weights = np.asarray(archive["weights"], dtype=np.float32)
        return cls(
            indices=np.ascontiguousarray(indices, dtype=np.int32),
            weights=np.ascontiguousarray(weights, dtype=np.float32),
        )


def compute_rig_sha256(rig: Rig) -> str:
    """Compute canonical SHA-256 digest over serialized rig.json."""
    payload = json.dumps(rig.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_rig_json(rig: Rig, path: str | Path) -> Path:
    """Write validated Rig to formatted JSON file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(rig.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_rig_json(path: str | Path) -> Rig:
    """Load and validate Rig from rig.json file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("rig.json payload must be a JSON object.")
    return Rig.model_validate(raw)


def filter_rig_metadata(data: dict[str, Any]) -> Rig:
    """Validate an untrusted dictionary against the Rig contract."""
    return Rig.model_validate(data)

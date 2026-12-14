"""Rig version history, structural/weight diff, and byte-identical revert (P3-25)."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from rigcore.schema import Rig, SparseSkinWeights


def _weights_to_canonical_npz_bytes(skin_weights: SparseSkinWeights) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        indices=np.ascontiguousarray(skin_weights.indices, dtype=np.int32),
        weights=np.ascontiguousarray(skin_weights.weights, dtype=np.float32),
    )
    return buf.getvalue()


def _weights_from_npz_bytes(payload: bytes) -> SparseSkinWeights:
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        return SparseSkinWeights(
            indices=np.asarray(data["indices"], dtype=np.int32),
            weights=np.asarray(data["weights"], dtype=np.float32),
        )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RigVersionSnapshot:
    """Immutable byte-exact rig + weights snapshot for versioning and lossless revert."""

    version_id: str
    created_at_iso: str
    note: str
    rig_json_bytes: bytes
    rig_sha256: str
    weights_npz_bytes: bytes
    weights_sha256: str


@dataclass(frozen=True)
class RigVersionDiff:
    """Structured difference between two rig snapshots."""

    from_version: str
    to_version: str
    moved_bones: dict[str, float]
    roll_changes_deg: dict[str, float]
    reparented_bones: dict[str, tuple[str | None, str | None]]
    renamed_bones: list[str]
    mean_weight_l1: float
    max_weight_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "moved_bones": self.moved_bones,
            "roll_changes_deg": self.roll_changes_deg,
            "reparented_bones": {
                k: [v[0], v[1]] for k, v in self.reparented_bones.items()
            },
            "renamed_bones": self.renamed_bones,
            "mean_weight_l1": self.mean_weight_l1,
            "max_weight_delta": self.max_weight_delta,
        }


class RigVersionHistory:
    """In-memory version ledger supporting diffing and byte-identical snapshot revert."""

    def __init__(self) -> None:
        self._snapshots: list[RigVersionSnapshot] = []
        self._by_id: dict[str, RigVersionSnapshot] = {}

    def commit_version(
        self,
        rig: Rig,
        skin_weights: SparseSkinWeights,
        *,
        note: str = "",
    ) -> RigVersionSnapshot:
        """Persist a new immutable rig + skin_weights snapshot with SHA-256 digests."""
        skin_weights.validate(len(rig.bones))
        version_id = f"v{len(self._snapshots) + 1}"
        rig_bytes = rig.model_dump_json(indent=2).encode("utf-8")
        weights_bytes = _weights_to_canonical_npz_bytes(skin_weights)
        snap = RigVersionSnapshot(
            version_id=version_id,
            created_at_iso=datetime.now(UTC).isoformat(),
            note=note,
            rig_json_bytes=rig_bytes,
            rig_sha256=_sha256_bytes(rig_bytes),
            weights_npz_bytes=weights_bytes,
            weights_sha256=_sha256_bytes(weights_bytes),
        )
        self._snapshots.append(snap)
        self._by_id[version_id] = snap
        return snap

    def list_versions(self) -> list[RigVersionSnapshot]:
        return list(self._snapshots)

    def get_snapshot(self, version_id: str) -> RigVersionSnapshot:
        snap = self._by_id.get(version_id)
        if snap is None:
            raise KeyError(f"Rig version '{version_id}' not found.")
        return snap

    def diff_versions(self, from_version: str, to_version: str) -> RigVersionDiff:
        """Compute joint displacement, roll delta, hierarchy changes, and weight L1 diff."""
        s_from = self.get_snapshot(from_version)
        s_to = self.get_snapshot(to_version)

        rig_a = Rig.model_validate_json(s_from.rig_json_bytes.decode("utf-8"))
        rig_b = Rig.model_validate_json(s_to.rig_json_bytes.decode("utf-8"))
        w_a = _weights_from_npz_bytes(s_from.weights_npz_bytes)
        w_b = _weights_from_npz_bytes(s_to.weights_npz_bytes)

        bones_a = {b.id: b for b in rig_a.bones}
        bones_b = {b.id: b for b in rig_b.bones}

        moved_bones: dict[str, float] = {}
        roll_changes: dict[str, float] = {}
        reparented: dict[str, tuple[str | None, str | None]] = {}
        renamed: list[str] = []

        for bid, ba in bones_a.items():
            bb = bones_b.get(bid)
            if bb is None:
                continue
            if ba.name != bb.name:
                renamed.append(f"{ba.name}->{bb.name}")
            head_disp = math.dist(ba.head, bb.head)
            tail_disp = math.dist(ba.tail, bb.tail)
            disp = max(head_disp, tail_disp)
            if disp > 1e-6:
                moved_bones[bb.name] = float(disp)
            roll_delta = ((bb.roll_deg - ba.roll_deg + 180.0) % 360.0) - 180.0
            if abs(roll_delta) > 1e-5:
                roll_changes[bb.name] = float(roll_delta)
            if ba.parent != bb.parent:
                reparented[bb.name] = (ba.parent, bb.parent)

        n_v = w_a.num_vertices
        n_b = max(len(rig_a.bones), len(rig_b.bones))
        mean_l1 = 0.0
        max_delta = 0.0
        if n_v == w_b.num_vertices and n_v > 0:
            dense_a = np.zeros((n_v, n_b), dtype=np.float64)
            dense_b = np.zeros((n_v, n_b), dtype=np.float64)
            rows = np.arange(n_v)[:, None]
            np.add.at(dense_a, (rows, w_a.indices), w_a.weights.astype(np.float64))
            np.add.at(dense_b, (rows, w_b.indices), w_b.weights.astype(np.float64))
            diff = np.abs(dense_a - dense_b)
            mean_l1 = float(np.mean(np.sum(diff, axis=1)))
            max_delta = float(np.max(diff))

        return RigVersionDiff(
            from_version=from_version,
            to_version=to_version,
            moved_bones=moved_bones,
            roll_changes_deg=roll_changes,
            reparented_bones=reparented,
            renamed_bones=renamed,
            mean_weight_l1=mean_l1,
            max_weight_delta=max_delta,
        )

    def revert_to_version(
        self, version_id: str
    ) -> tuple[Rig, SparseSkinWeights, RigVersionSnapshot]:
        """Restore byte-identical Rig, SparseSkinWeights, and exact snapshot bytes."""
        snap = self.get_snapshot(version_id)
        rig = Rig.model_validate_json(snap.rig_json_bytes.decode("utf-8"))
        weights = _weights_from_npz_bytes(snap.weights_npz_bytes)
        return rig, weights, snap

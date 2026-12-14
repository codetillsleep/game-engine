"""License-gated real rigged humanoid corpus discovery & H-Core canonicalizer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from meshcore.canonical import CanonicalMesh
from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from ml.dataset.licenses import approved_components_from_ledger, verify_item_license
from ml.dataset.splits import build_leakage_free_splits
from rigcore import (
    Rig,
    SourceRig,
    canonicalize_ground_truth_rig,
)


@dataclass(frozen=True)
class RawRigCorpusRecord:
    """Metadata descriptor pointing to one raw rigged humanoid file on disk."""

    item_id: str
    path: Path
    source_dataset: str
    source_asset_id: str
    artist_id: str
    license_id: str
    license_url: str = ""
    source_type: str = "dataset"
    consent_granted: bool | None = None
    slice_tag: str = "general"
    source_units: str = "meters"
    source_up: str = "+Y"


@dataclass(frozen=True)
class RealRigTrainingSample:
    """Canonicalized H-Core rigged character ready for joint, roll, and skin training."""

    item_id: str
    source_asset_id: str
    artist_id: str
    split: str
    slice_tag: str
    mesh: CanonicalMesh
    rig: Rig
    weights_dense: NDArray[np.float32]  # [V, 24]
    gt_heads_world: NDArray[np.float64]  # [24, 3]
    gt_tails_world: NDArray[np.float64]  # [24, 3]
    gt_rolls_deg: NDArray[np.float32]  # [24]
    bbox_diag_world: float


@dataclass(frozen=True)
class RealRigCorpusLoadReport:
    """Audit summary + accepted samples produced by load_and_canonicalize_rig_corpus."""

    samples: list[RealRigTrainingSample]
    accepted_count: int
    rejected_count: int
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)


def discover_rig_corpus_records(
    corpus_dir: Path,
    *,
    manifest_path: Path | None = None,
    default_license: str = "",
    default_dataset: str = "",
    default_artist: str = "",
) -> list[RawRigCorpusRecord]:
    """Load corpus items from manifest.jsonl or recursive *.glb/*.gltf discovery."""
    m_path = manifest_path if manifest_path is not None else (corpus_dir / "manifest.jsonl")
    records: list[RawRigCorpusRecord] = []

    if m_path.exists():
        for idx, raw_line in enumerate(m_path.read_text(encoding="utf-8").splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            rel_or_abs = Path(str(row["path"]))
            file_path = rel_or_abs if rel_or_abs.is_absolute() else (corpus_dir / rel_or_abs)
            stem = file_path.stem
            records.append(
                RawRigCorpusRecord(
                    item_id=str(row.get("item_id") or f"item_{idx}_{stem}"),
                    path=file_path,
                    source_dataset=str(row.get("source_dataset") or default_dataset or "local"),
                    source_asset_id=str(row.get("source_asset_id") or stem),
                    artist_id=str(row.get("artist_id") or default_artist or "unknown_artist"),
                    license_id=str(row.get("license_id") or default_license or ""),
                    license_url=str(row.get("license_url") or ""),
                    source_type=str(row.get("source_type") or "dataset"),
                    consent_granted=(
                        bool(row["consent_granted"])
                        if row.get("consent_granted") is not None
                        else None
                    ),
                    slice_tag=str(row.get("slice_tag") or "general"),
                    source_units=str(row.get("source_units") or "meters"),
                    source_up=str(row.get("source_up") or "+Y"),
                )
            )
        return records

    model_files = sorted(
        [*corpus_dir.rglob("*.glb"), *corpus_dir.rglob("*.gltf")],
        key=lambda p: p.as_posix(),
    )
    for idx, fpath in enumerate(model_files):
        meta_file = fpath.with_suffix(".metadata.json")
        meta: dict[str, Any] = {}
        if meta_file.exists():
            parsed = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                meta = parsed
        stem = fpath.stem
        records.append(
            RawRigCorpusRecord(
                item_id=str(meta.get("item_id") or f"item_{idx}_{stem}"),
                path=fpath,
                source_dataset=str(
                    meta.get("source_dataset") or default_dataset or fpath.parent.name
                ),
                source_asset_id=str(meta.get("source_asset_id") or stem),
                artist_id=str(meta.get("artist_id") or default_artist or fpath.parent.name),
                license_id=str(meta.get("license_id") or default_license or ""),
                license_url=str(meta.get("license_url") or ""),
                source_type=str(meta.get("source_type") or "dataset"),
                consent_granted=(
                    bool(meta["consent_granted"])
                    if meta.get("consent_granted") is not None
                    else None
                ),
                slice_tag=str(meta.get("slice_tag") or "general"),
                source_units=str(meta.get("source_units") or "meters"),
                source_up=str(meta.get("source_up") or "+Y"),
            )
        )
    return records


def load_and_canonicalize_rig_corpus(
    records: list[RawRigCorpusRecord],
    *,
    licenses_ledger_path: Path = Path("docs/licenses.md"),
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> RealRigCorpusLoadReport:
    """Verify commercial licenses, parse rigged GLB/GLTFs, canonicalize to H-Core, & split."""
    approved_names = approved_components_from_ledger(licenses_ledger_path)
    rejection_counts: dict[str, int] = {}

    def _bump_reject(reason: str) -> None:
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    staged: list[tuple[RawRigCorpusRecord, CanonicalMesh, Rig, NDArray[np.float32], str]] = []

    for rec in records:
        lic_ok, lic_reason = verify_item_license(
            license_id=rec.license_id,
            license_url=rec.license_url,
            source_type=rec.source_type,
            consent_granted=rec.consent_granted,
            approved_dataset_names=approved_names,
            dataset_name=rec.source_dataset,
        )
        if not lic_ok:
            _bump_reject(f"license:{lic_reason or 'unapproved'}")
            continue

        if not rec.path.exists():
            _bump_reject("io:missing_file")
            continue

        raw_bytes = rec.path.read_bytes()
        raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        fmt = SupportedFormat.GLTF if rec.path.suffix.lower() == ".gltf" else SupportedFormat.GLB

        try:
            mesh = parse_mesh_bytes(
                raw_bytes,
                source_format=fmt,
                source_units=rec.source_units,
                source_up=rec.source_up,
            )
        except Exception:
            _bump_reject("parse:invalid_mesh")
            continue

        if mesh.skeleton is None:
            _bump_reject("skeleton:missing")
            continue

        src_rig = SourceRig(
            asset_id=rec.item_id,
            bone_names=list(mesh.skeleton.bone_names),
            bone_parents=mesh.skeleton.bone_parents,
            rest_matrices=mesh.skeleton.rest_matrices,
            skin_idx=mesh.skeleton.skin_idx,
            skin_w=mesh.skeleton.skin_w,
            input_sha256=mesh.meta.sha256,
        )
        canon_res = canonicalize_ground_truth_rig(src_rig, template="H-Core")
        if not canon_res.accepted or canon_res.rig is None or canon_res.skin_weights is None:
            code = canon_res.rejection_code.value if canon_res.rejection_code else "UNKNOWN"
            _bump_reject(f"canonicalize:{code}")
            continue

        n_verts = int(mesh.vertices.shape[0])
        n_bones = len(canon_res.rig.bones)
        dense_w = np.zeros((n_verts, n_bones), dtype=np.float32)
        rows = np.arange(n_verts)[:, None]
        np.add.at(dense_w, (rows, canon_res.skin_weights.indices), canon_res.skin_weights.weights)
        row_sums = np.maximum(np.sum(dense_w, axis=1, keepdims=True), 1e-8)
        dense_w = (dense_w / row_sums).astype(np.float32)

        staged.append((rec, mesh, canon_res.rig, dense_w, raw_sha256))

    if not staged:
        return RealRigCorpusLoadReport(
            samples=[],
            accepted_count=0,
            rejected_count=len(records),
            rejection_reasons=rejection_counts,
            split_counts={},
        )

    distinct_artists = {rec.artist_id for rec, *_ in staged}
    split_records: list[dict[str, Any]] = []
    for rec, mesh, _, _, raw_sha in staged:
        split_artist = (
            rec.artist_id
            if len(distinct_artists) >= 3
            else f"{rec.artist_id}__{rec.source_asset_id}"
        )
        split_records.append(
            {
                "item_id": rec.item_id,
                "source_asset_id": rec.source_asset_id,
                "artist_id": split_artist,
                "canonical_sha256": mesh.meta.sha256,
                "raw_sha256": raw_sha,
                "license_id": rec.license_id,
                "license_verified": True,
                "source_type": rec.source_type,
                "consent_granted": rec.consent_granted,
            }
        )

    split_out = build_leakage_free_splits(
        split_records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    split_by_item: dict[str, str] = {
        str(row["item_id"]): str(row["split"]) for row in split_out["assignments"]
    }

    samples: list[RealRigTrainingSample] = []
    split_counts: dict[str, int] = {}
    for rec, mesh, rig, dense_w, _ in staged:
        split_name = split_by_item.get(rec.item_id, "train")
        split_counts[split_name] = split_counts.get(split_name, 0) + 1
        vmin = np.min(mesh.vertices.astype(np.float64), axis=0)
        vmax = np.max(mesh.vertices.astype(np.float64), axis=0)
        bbox_diag = float(max(np.linalg.norm(vmax - vmin), 1e-3))

        heads = np.asarray([b.head for b in rig.bones], dtype=np.float64)
        tails = np.asarray([b.tail for b in rig.bones], dtype=np.float64)
        rolls = np.asarray([b.roll_deg for b in rig.bones], dtype=np.float32)

        samples.append(
            RealRigTrainingSample(
                item_id=rec.item_id,
                source_asset_id=rec.source_asset_id,
                artist_id=rec.artist_id,
                split=split_name,
                slice_tag=rec.slice_tag,
                mesh=mesh,
                rig=rig,
                weights_dense=dense_w,
                gt_heads_world=heads,
                gt_tails_world=tails,
                gt_rolls_deg=rolls,
                bbox_diag_world=bbox_diag,
            )
        )

    return RealRigCorpusLoadReport(
        samples=samples,
        accepted_count=len(samples),
        rejected_count=len(records) - len(samples),
        rejection_reasons=rejection_counts,
        split_counts=split_counts,
    )

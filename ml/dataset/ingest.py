"""License-gated, deduplicated, quality-filtered offline ingestion pipeline (P2-10)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from meshcore.analysis import analyze_mesh
from meshcore.parsers import (
    MeshParseError,
    SupportedFormat,
    detect_format_from_bytes,
    parse_mesh_bytes,
)
from meshcore.serializers import serialize_canonical_bytes
from ml.dataset.licenses import approved_components_from_ledger, verify_item_license


@dataclass(frozen=True)
class CandidateItem:
    """Raw input candidate metadata passed to the dataset ingestion CLI."""

    item_id: str
    file_path: str
    source_asset_id: str
    artist_id: str
    category: str = "unknown"
    license_id: str | None = None
    license_url: str | None = None
    source_type: str = "dataset"
    consent_granted: bool | None = None
    dataset_name: str | None = None
    source_units: str = "meters"
    source_up: str | None = None
    is_golden: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateItem:
        consent_raw = data.get("consent_granted")
        return cls(
            item_id=str(data["item_id"]),
            file_path=str(data["file_path"]),
            source_asset_id=str(data["source_asset_id"]),
            artist_id=str(data["artist_id"]),
            category=str(data.get("category", "unknown")),
            license_id=str(data["license_id"]) if data.get("license_id") is not None else None,
            license_url=str(data["license_url"]) if data.get("license_url") is not None else None,
            source_type=str(data.get("source_type", "dataset")),
            consent_granted=bool(consent_raw) if consent_raw is not None else None,
            dataset_name=str(data["dataset_name"])
            if data.get("dataset_name") is not None
            else None,
            source_units=str(data.get("source_units", "meters")),
            source_up=str(data["source_up"]) if data.get("source_up") is not None else None,
            is_golden=bool(data.get("is_golden", False)),
        )


@dataclass(frozen=True)
class IngestedRecord:
    """Verified, deduplicated, canonicalized dataset record stored in manifest.jsonl."""

    item_id: str
    source_asset_id: str
    artist_id: str
    category: str
    license_id: str
    license_url: str | None
    license_verified: bool
    source_type: str
    consent_granted: bool | None
    is_golden: bool
    raw_sha256: str
    canonical_sha256: str
    source_format: str
    vertex_count: int
    face_count: int
    rig_readiness_score: int
    canonical_npz_path: str
    canonical_json_path: str
    analysis_json_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExcludedRecord:
    """Audit record for a candidate rejected during license, dedupe, or quality checks."""

    item_id: str
    source_asset_id: str
    artist_id: str
    reason: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IngestSummary:
    """Aggregate summary of a dataset ingestion run."""

    total_candidates: int
    ingested_count: int
    excluded_count: int
    exclusion_reasons: dict[str, int]
    manifest_path: str
    excluded_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_candidates_jsonl(path: Path) -> list[CandidateItem]:
    """Load CandidateItem records from a JSONL file (resolving relative paths to parent)."""
    items: list[CandidateItem] = []
    base = path.parent
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        data = json.loads(line)
        fp = Path(str(data["file_path"]))
        if not fp.is_absolute():
            data["file_path"] = str((base / fp).resolve())
        items.append(CandidateItem.from_dict(data))
    return items


def ingest_dataset(
    candidates: Sequence[CandidateItem],
    *,
    output_dir: Path,
    licenses_md_path: Path | None = None,
    min_faces: int = 12,
    max_faces: int = 500_000,
    min_readiness_score: int = 40,
    min_bbox_diag: float = 0.05,
    max_bbox_diag: float = 20.0,
) -> IngestSummary:
    """Run license gate, raw & canonical deduplication, and quality filtering (P2-10)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    items_dir = output_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    approved_names = (
        approved_components_from_ledger(licenses_md_path) if licenses_md_path is not None else None
    )

    seen_raw_hashes: set[str] = set()
    seen_canonical_hashes: set[str] = set()
    ingested: list[IngestedRecord] = []
    excluded: list[ExcludedRecord] = []
    reason_counts: dict[str, int] = {}

    def record_exclusion(cand: CandidateItem, reason: str, detail: str) -> None:
        excluded.append(
            ExcludedRecord(
                item_id=cand.item_id,
                source_asset_id=cand.source_asset_id,
                artist_id=cand.artist_id,
                reason=reason,
                detail=detail,
            )
        )
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    for cand in sorted(candidates, key=lambda c: c.item_id):
        # 1. Strict license & user-consent gate first
        lic_ok, lic_reason = verify_item_license(
            license_id=cand.license_id,
            license_url=cand.license_url,
            source_type=cand.source_type,
            consent_granted=cand.consent_granted,
            approved_dataset_names=approved_names,
            dataset_name=cand.dataset_name,
        )
        if not lic_ok:
            record_exclusion(
                cand,
                lic_reason or "missing_license_record",
                f"Rejected license={cand.license_id!r}, source_type={cand.source_type!r}",
            )
            continue

        file_path = Path(cand.file_path)
        if not file_path.exists():
            record_exclusion(cand, "missing_file", f"File not found: {file_path}")
            continue

        raw_bytes = file_path.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        if raw_sha in seen_raw_hashes:
            record_exclusion(cand, "duplicate_raw_file", f"Duplicate raw SHA-256 {raw_sha}")
            continue

        sniff = detect_format_from_bytes(raw_bytes)
        if sniff.detected_format is None or sniff.detected_format == SupportedFormat.FBX:
            record_exclusion(
                cand,
                "unsupported_or_invalid_format",
                f"Format detection failed ({sniff.detail})",
            )
            continue

        try:
            mesh = parse_mesh_bytes(
                raw_bytes,
                source_format=sniff.detected_format,
                source_units=cand.source_units,
                source_up=cand.source_up,
            )
        except (MeshParseError, ValueError) as exc:
            record_exclusion(cand, "parse_error", str(exc))
            continue

        canon_sha = mesh.meta.sha256
        if canon_sha in seen_canonical_hashes:
            record_exclusion(
                cand,
                "duplicate_canonical_mesh",
                f"Duplicate canonical SHA-256 {canon_sha}",
            )
            continue

        report = analyze_mesh(mesh)
        if report.topology.face_count < min_faces or report.topology.face_count > max_faces:
            record_exclusion(
                cand,
                "quality_face_budget",
                f"face_count={report.topology.face_count} outside [{min_faces}, {max_faces}]",
            )
            continue
        if (
            report.geometry.bbox_diagonal < min_bbox_diag
            or report.geometry.bbox_diagonal > max_bbox_diag
        ):
            record_exclusion(
                cand,
                "quality_scale_outlier",
                f"bbox_diagonal={report.geometry.bbox_diagonal:.4f} outside "
                f"[{min_bbox_diag}, {max_bbox_diag}]",
            )
            continue
        if report.rig_readiness.score < min_readiness_score:
            record_exclusion(
                cand,
                "quality_low_readiness",
                f"rig_readiness={report.rig_readiness.score} < {min_readiness_score}",
            )
            continue

        seen_raw_hashes.add(raw_sha)
        seen_canonical_hashes.add(canon_sha)

        item_dir = items_dir / cand.item_id
        item_dir.mkdir(parents=True, exist_ok=True)
        canon_npz, canon_json = serialize_canonical_bytes(mesh)
        npz_path = item_dir / "canonical.npz"
        json_path = item_dir / "canonical.json"
        analysis_path = item_dir / "analysis.json"
        npz_path.write_bytes(canon_npz)
        json_path.write_bytes(canon_json)
        analysis_path.write_text(report.to_json(), encoding="utf-8")

        ingested.append(
            IngestedRecord(
                item_id=cand.item_id,
                source_asset_id=cand.source_asset_id,
                artist_id=cand.artist_id,
                category=cand.category,
                license_id=str(cand.license_id),
                license_url=cand.license_url,
                license_verified=True,
                source_type=cand.source_type,
                consent_granted=cand.consent_granted,
                is_golden=cand.is_golden,
                raw_sha256=raw_sha,
                canonical_sha256=canon_sha,
                source_format=sniff.detected_format.value,
                vertex_count=report.topology.vertex_count,
                face_count=report.topology.face_count,
                rig_readiness_score=report.rig_readiness.score,
                canonical_npz_path=str(npz_path.relative_to(output_dir)).replace("\\", "/"),
                canonical_json_path=str(json_path.relative_to(output_dir)).replace("\\", "/"),
                analysis_json_path=str(analysis_path.relative_to(output_dir)).replace("\\", "/"),
            )
        )

    manifest_path = output_dir / "manifest.jsonl"
    excluded_path = output_dir / "excluded.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r.to_dict(), sort_keys=True) for r in ingested)
        + ("\n" if ingested else ""),
        encoding="utf-8",
    )
    excluded_path.write_text(
        "\n".join(json.dumps(r.to_dict(), sort_keys=True) for r in excluded)
        + ("\n" if excluded else ""),
        encoding="utf-8",
    )

    summary = IngestSummary(
        total_candidates=len(candidates),
        ingested_count=len(ingested),
        excluded_count=len(excluded),
        exclusion_reasons=reason_counts,
        manifest_path=str(manifest_path),
        excluded_path=str(excluded_path),
    )
    (output_dir / "ingest_summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary

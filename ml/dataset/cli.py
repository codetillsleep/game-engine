"""CLI entrypoint for dataset ingestion, leakage-free splitting, and golden set seeding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ml.dataset.features import extract_features_offline
from ml.dataset.golden import generate_golden_meshes, verify_frozen_golden_set
from ml.dataset.ingest import ingest_dataset, load_candidates_jsonl
from ml.dataset.licenses import approved_components_from_ledger, verify_item_license
from ml.dataset.splits import build_leakage_free_splits, check_split_leakage, load_manifest_jsonl


def _cmd_ingest(args: argparse.Namespace) -> int:
    candidates = load_candidates_jsonl(Path(args.candidates))
    summary = ingest_dataset(
        candidates,
        output_dir=Path(args.output_dir),
        licenses_md_path=Path(args.licenses_md) if args.licenses_md else None,
        min_faces=args.min_faces,
        max_faces=args.max_faces,
        min_readiness_score=args.min_readiness_score,
        min_bbox_diag=args.min_bbox_diag,
        max_bbox_diag=args.max_bbox_diag,
    )
    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    records = load_manifest_jsonl(Path(args.manifest))
    golden_ids: set[str] = set()
    if args.golden_manifest:
        golden_path = Path(args.golden_manifest)
        if golden_path.exists():
            golden_ids = {str(r["item_id"]) for r in load_manifest_jsonl(golden_path)}

    result = build_leakage_free_splits(
        records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        golden_item_ids=golden_ids,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result["leakage"], indent=2, sort_keys=True))
    return 0 if result["leakage"]["is_clean"] else 1


def _cmd_check_leakage(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    report = check_split_leakage(payload.get("assignments", []))
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.is_clean else 1


def _cmd_verify_licenses(args: argparse.Namespace) -> int:
    records = load_manifest_jsonl(Path(args.manifest))
    approved = approved_components_from_ledger(Path(args.licenses_md)) if args.licenses_md else None
    failures: list[dict[str, str]] = []
    for rec in records:
        ok, reason = verify_item_license(
            license_id=rec.get("license_id"),
            license_url=rec.get("license_url"),
            source_type=str(rec.get("source_type", "dataset")),
            consent_granted=rec.get("consent_granted"),
            approved_dataset_names=approved,
            dataset_name=rec.get("dataset_name"),
        )
        if not ok:
            failures.append({"item_id": str(rec["item_id"]), "reason": str(reason)})
    print(json.dumps({"checked": len(records), "failures": failures}, indent=2))
    return 0 if not failures else 1


def _cmd_seed_golden(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    manifest_path = generate_golden_meshes(out_dir)
    verified = verify_frozen_golden_set(out_dir)
    print(json.dumps({"manifest": str(manifest_path), "verified": verified}, indent=2))
    return 0 if verified else 1


def _cmd_build_features(args: argparse.Namespace) -> int:
    saved = extract_features_offline(
        Path(args.canonical_npz),
        Path(args.canonical_json),
        Path(args.output_dir),
        metadata_format=args.metadata_format,
        seed=args.seed,
        num_points=args.num_points,
        knn_k=args.knn_k,
        voxel_resolution=args.voxel_resolution,
        voxel_mode=args.voxel_mode,
        voxel_truncation=args.voxel_truncation,
    )
    summary = {k: {"npz": str(v[0]), "meta": str(v[1])} for k, v in saved.items()}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI 3D Platform offline dataset CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Run license-gated, deduplicated ingestion.")
    p_ing.add_argument("--candidates", required=True)
    p_ing.add_argument("--output-dir", required=True)
    p_ing.add_argument("--licenses-md", default="docs/licenses.md")
    p_ing.add_argument("--min-faces", type=int, default=12)
    p_ing.add_argument("--max-faces", type=int, default=500_000)
    p_ing.add_argument("--min-readiness-score", type=int, default=40)
    p_ing.add_argument("--min-bbox-diag", type=float, default=0.05)
    p_ing.add_argument("--max-bbox-diag", type=float, default=20.0)
    p_ing.set_defaults(func=_cmd_ingest)

    p_sp = sub.add_parser("split", help="Build asset/artist-grouped leakage-free splits.")
    p_sp.add_argument("--manifest", required=True)
    p_sp.add_argument("--output", required=True)
    p_sp.add_argument("--golden-manifest", default=None)
    p_sp.add_argument("--train-ratio", type=float, default=0.70)
    p_sp.add_argument("--val-ratio", type=float, default=0.15)
    p_sp.add_argument("--test-ratio", type=float, default=0.15)
    p_sp.add_argument("--seed", type=int, default=42)
    p_sp.set_defaults(func=_cmd_split)

    p_lk = sub.add_parser("check-leakage", help="Verify zero leakage across splits.json.")
    p_lk.add_argument("--splits", required=True)
    p_lk.set_defaults(func=_cmd_check_leakage)

    p_vl = sub.add_parser("verify-licenses", help="Verify 100% manifest license compliance.")
    p_vl.add_argument("--manifest", required=True)
    p_vl.add_argument("--licenses-md", default="docs/licenses.md")
    p_vl.set_defaults(func=_cmd_verify_licenses)

    p_gd = sub.add_parser("seed-golden", help="Generate and freeze CC0 golden mesh set.")
    p_gd.add_argument("--output-dir", default="tests/golden_meshes")
    p_gd.set_defaults(func=_cmd_seed_golden)

    p_bf = sub.add_parser(
        "build-features",
        help="Extract point cloud, mesh graph, and voxel features via meshcore.",
    )
    p_bf.add_argument("--canonical-npz", required=True)
    p_bf.add_argument("--canonical-json", required=True)
    p_bf.add_argument("--output-dir", required=True)
    p_bf.add_argument("--metadata-format", choices=["json", "yaml"], default="yaml")
    p_bf.add_argument("--seed", type=int, default=0)
    p_bf.add_argument("--num-points", type=int, choices=[2048, 4096, 8192, 16384], default=2048)
    p_bf.add_argument("--knn-k", type=int, default=8)
    p_bf.add_argument("--voxel-resolution", type=int, default=64)
    p_bf.add_argument("--voxel-mode", choices=["occupancy", "sdf"], default="occupancy")
    p_bf.add_argument("--voxel-truncation", type=int, default=3)
    p_bf.set_defaults(func=_cmd_build_features)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

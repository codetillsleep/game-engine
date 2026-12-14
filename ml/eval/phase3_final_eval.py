"""Reproducible Phase 3 final end-to-end evaluation & latency harness (P3-30)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import trimesh

from api.db import utcnow
from api.modules.analysis.models import AssetAnalysis, AssetClassification, AssetLandmarks
from api.modules.rigs.eligibility import evaluate_rig_eligibility
from gpu_worker.tasks.rigging import run_rigging_pipeline
from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from ml.eval.golden_rig_regression import GOLDEN_CHARACTER_SPECS, _build_golden_character
from rigcore import (
    export_skinned_glb,
    verify_glb_engine_import,
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _build_heavy_humanoid_mesh_under_100k(
    target_subdivs: int = 4,
) -> tuple[bytes, dict[str, tuple[float, float, float]]]:
    """Build an articulated ~80k-96k-triangle CC0 humanoid GLB + oracle landmarks."""
    parts: list[trimesh.Trimesh] = []

    def _add_heavy_box(
        extents: tuple[float, float, float],
        center: tuple[float, float, float],
    ) -> None:
        m = trimesh.creation.box(extents=extents)
        for _ in range(target_subdivs):
            m = m.subdivide()
        m.apply_translation(center)
        parts.append(cast(trimesh.Trimesh, m))

    _add_heavy_box((0.30, 0.56, 0.18), (0.0, 1.20, 0.0))
    _add_heavy_box((0.20, 0.22, 0.20), (0.0, 1.61, 0.01))
    _add_heavy_box((0.64, 0.09, 0.09), (0.49, 1.42, 0.0))
    _add_heavy_box((0.64, 0.09, 0.09), (-0.49, 1.42, 0.0))
    _add_heavy_box((0.12, 0.92, 0.12), (0.10, 0.49, 0.0))
    _add_heavy_box((0.12, 0.92, 0.12), (-0.10, 0.49, 0.0))
    _add_heavy_box((0.12, 0.08, 0.22), (0.10, 0.04, 0.08))
    _add_heavy_box((0.12, 0.08, 0.22), (-0.10, 0.04, 0.08))

    combined = trimesh.util.concatenate(parts)
    landmarks: dict[str, tuple[float, float, float]] = {
        "pelvis": (0.0, 0.96, 0.0),
        "mid_spine": (0.0, 1.15, 0.0),
        "chest": (0.0, 1.32, 0.0),
        "neck_base": (0.0, 1.46, 0.0),
        "chin": (0.0, 1.54, 0.05),
        "head_top": (0.0, 1.71, 0.01),
        "shoulder_L": (0.17, 1.42, -0.01),
        "shoulder_R": (-0.17, 1.42, -0.01),
        "elbow_L": (0.43, 1.42, -0.01),
        "elbow_R": (-0.43, 1.42, -0.01),
        "wrist_L": (0.68, 1.42, 0.01),
        "wrist_R": (-0.68, 1.42, 0.01),
        "hand_tip_L": (0.80, 1.42, 0.01),
        "hand_tip_R": (-0.80, 1.42, 0.01),
        "hip_L": (0.10, 0.94, 0.0),
        "hip_R": (-0.10, 0.94, 0.0),
        "knee_L": (0.10, 0.50, 0.0),
        "knee_R": (-0.10, 0.50, 0.0),
        "ankle_L": (0.10, 0.08, 0.0),
        "ankle_R": (-0.10, 0.08, 0.0),
        "toe_L": (0.10, 0.03, 0.16),
        "toe_R": (-0.10, 0.03, 0.16),
    }
    raw_glb = combined.export(file_type="glb")
    glb_bytes = raw_glb if isinstance(raw_glb, bytes) else bytes(raw_glb)
    return glb_bytes, landmarks


def _evaluate_adversarial_eligibility_cases() -> dict[str, Any]:
    """Verify adversarial non-humanoid, OOD, low-conf, unrepairable, & wrong-pose inputs decline."""
    now = utcnow()

    def _cls(
        predicted_class: str = "humanoid",
        confidence: float = 0.95,
        is_ood: bool = False,
    ) -> AssetClassification:
        return AssetClassification(
            id="cls",
            org_id="org",
            asset_id="asset",
            asset_version_id="ver",
            predicted_class=predicted_class,
            probabilities_json=json.dumps({predicted_class: confidence}),
            confidence=confidence,
            temperature=1.0,
            is_ood=is_ood,
            ood_json="{}",
            model_name="sparse_conv",
            model_version="0.1.0",
            input_sha256="a" * 64,
            created_at=now,
            updated_at=now,
        )

    def _analysis(
        score: int = 92,
        grade: str = "ready",
        issues: list[dict[str, Any]] | None = None,
    ) -> AssetAnalysis:
        return AssetAnalysis(
            id="an",
            org_id="org",
            asset_id="asset",
            asset_version_id="ver",
            input_sha256="a" * 64,
            pipeline_version="0.2.0",
            schema_version="1.1.0",
            storage_key="an.json",
            report_json=json.dumps(
                {
                    "rig_readiness": {"score": score, "grade": grade, "deductions": []},
                    "issues": issues or [],
                }
            ),
            compute_time_ms=10,
            created_at=now,
            updated_at=now,
        )

    def _landmarks(pose: str = "t_pose", pose_confidence: float = 0.90) -> AssetLandmarks:
        return AssetLandmarks(
            id="lm",
            org_id="org",
            asset_id="asset",
            asset_version_id="ver",
            landmarks_json="[]",
            pose=pose,
            pose_confidence=pose_confidence,
            up_axis="+Y",
            up_axis_confidence=0.99,
            facing="+Z",
            facing_confidence=0.99,
            model_name="pointnet2",
            model_version="0.1.0",
            input_sha256="a" * 64,
            created_at=now,
            updated_at=now,
        )

    cases = [
        (
            "non_humanoid_prop",
            _cls(predicted_class="prop", confidence=0.96),
            _analysis(),
            _landmarks(),
            "NON_HUMANOID_CLASS",
        ),
        (
            "ood_outlier",
            _cls(predicted_class="humanoid", confidence=0.92, is_ood=True),
            _analysis(),
            _landmarks(),
            "OOD_ASSET",
        ),
        (
            "low_class_conf",
            _cls(predicted_class="humanoid", confidence=0.45),
            _analysis(),
            _landmarks(),
            "LOW_CLASS_CONFIDENCE",
        ),
        (
            "fatal_geometry",
            _cls(),
            _analysis(
                score=12,
                grade="blocked",
                issues=[{"code": "TOO_FEW_TRIANGLES", "severity": "error"}],
            ),
            _landmarks(),
            "UNREPAIRABLE_GEOMETRY",
        ),
        (
            "non_canonical_pose",
            _cls(),
            _analysis(),
            _landmarks(pose="other", pose_confidence=0.88),
            "NON_CANONICAL_POSE",
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, cls_row, an_row, lm_row, expected_code in cases:
        verdict = evaluate_rig_eligibility(
            classification=cls_row,
            analysis=an_row,
            landmarks=lm_row,
        )
        codes = [r.code for r in verdict.reasons]
        results.append(
            {
                "case": name,
                "declined": not verdict.eligible,
                "reason_codes": codes,
                "matched_expected": expected_code in codes,
            }
        )

    declined_count = sum(1 for r in results if r["declined"] and r["matched_expected"])
    return {
        "total": len(results),
        "declined_correctly": declined_count,
        "decline_rate": declined_count / max(1, len(results)),
        "cases": results,
    }


def run_phase3_final_evaluation(*, include_heavy_100k: bool = True) -> dict[str, Any]:
    """Run full Phase 3 Done-When evaluation across humanoids, heavy mesh, & adversaries."""
    humanoid_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    eval_items: list[tuple[str, bytes, dict[str, tuple[float, float, float]]]] = [
        (spec.character_id, *_build_golden_character(spec)) for spec in GOLDEN_CHARACTER_SPECS
    ]
    if include_heavy_100k:
        heavy_bytes, heavy_lm = _build_heavy_humanoid_mesh_under_100k(target_subdivs=5)
        eval_items.append(("heavy_humanoid_under_100k", heavy_bytes, heavy_lm))

    engine_imports_passed = 0
    engine_imports_total = 0

    for item_id, glb_bytes, landmarks in eval_items:
        mesh = parse_mesh_bytes(glb_bytes, source_format=SupportedFormat.GLB)
        t0 = time.perf_counter_ns()
        outcome = run_rigging_pipeline(
            mesh,
            template="H-Core",
            rollout_mode="classical",
            landmarks=landmarks,
            pose_suite="16_pose",
        )
        elapsed_ms = max(0.0, (time.perf_counter_ns() - t0) / 1_000_000.0)
        latencies_ms.append(elapsed_ms)

        val_ok = outcome.served.validation.passed
        def_ok = outcome.served.deformation.passed

        if item_id != "heavy_humanoid_under_100k":
            export_w = outcome.served.weights.prepare_export_weights(
                max_influences=4,
                prune_threshold=0.01,
            )
            for target_naming, engine in (
                ("rigify", "blender"),
                ("unity", "unity"),
                ("unreal", "unreal"),
            ):
                engine_imports_total += 1
                exp_glb = export_skinned_glb(
                    mesh.vertices,
                    mesh.faces,
                    outcome.served.rig,
                    export_w,
                    target_naming=target_naming,  # type: ignore[arg-type]
                )
                imp = verify_glb_engine_import(
                    exp_glb,
                    outcome.served.rig,
                    export_w,
                    engine=engine,  # type: ignore[arg-type]
                )
                if imp.passed:
                    engine_imports_passed += 1

        humanoid_results.append(
            {
                "id": item_id,
                "vertices": int(mesh.vertices.shape[0]),
                "triangles": int(mesh.faces.shape[0]),
                "validators_passed": val_ok,
                "deformation_16pose_passed": def_ok,
                "mean_deform_error": outcome.served.mean_deform_error,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    passed_all = sum(
        1
        for r in humanoid_results
        if r["validators_passed"] and r["deformation_16pose_passed"]
    )
    adversarial = _evaluate_adversarial_eligibility_cases()

    median_ms = statistics.median(latencies_ms) if latencies_ms else 0.0
    p95_ms = _percentile(latencies_ms, 95.0)
    max_tris = max((r["triangles"] for r in humanoid_results), default=0)

    return {
        "schema_version": "1.0.0",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "heldout_humanoid_count": len(humanoid_results),
        "heldout_pass_count": passed_all,
        "heldout_pass_rate": passed_all / max(1, len(humanoid_results)),
        "max_triangles_evaluated": max_tris,
        "median_latency_ms": round(median_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "median_latency_s": round(median_ms / 1000.0, 3),
        "p95_latency_s": round(p95_ms / 1000.0, 3),
        "engine_imports_passed": engine_imports_passed,
        "engine_imports_total": engine_imports_total,
        "adversarial": adversarial,
        "characters": humanoid_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 final M8 evaluation report.")
    parser.add_argument("--no-heavy", action="store_true", help="Skip 100k-tri stress mesh.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    summary = run_phase3_final_evaluation(include_heavy_100k=not args.no_heavy)
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

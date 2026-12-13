"""CI tests for P3-20 frozen Golden Characters regression suite."""

from __future__ import annotations

from pathlib import Path

from ml.eval.golden_rig_regression import (
    compare_golden_regression,
    run_golden_rig_regression,
    verify_golden_characters_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_CHARS_DIR = REPO_ROOT / "tests" / "golden_characters"


def test_golden_characters_manifest_integrity_and_license() -> None:
    assert (GOLDEN_CHARS_DIR / "manifest.jsonl").exists()
    assert (GOLDEN_CHARS_DIR / "manifest.sha256").exists()
    assert (GOLDEN_CHARS_DIR / "baseline_regression.json").exists()

    integrity = verify_golden_characters_manifest(GOLDEN_CHARS_DIR)
    assert integrity["is_valid"] is True
    assert integrity["count"] >= 6
    assert integrity["mismatched_hashes"] == []
    assert integrity["missing_files"] == []
    assert integrity["non_cc0_items"] == []


def test_golden_characters_release_regression_gate() -> None:
    report = run_golden_rig_regression(GOLDEN_CHARS_DIR)
    assert report["passed"] is True, f"Golden regressions: {report.get('regressions')}"
    assert report["regressions"] == []
    summary = report["summary"]
    assert summary["total_characters"] >= 6
    assert summary["validator_pass_rate"] == 1.0
    assert summary["deformation_pass_rate"] == 1.0
    assert summary["engine_import_pass_rate"] == 1.0


def test_regression_comparator_detects_metric_drop() -> None:
    baseline = {
        "summary": {
            "validator_pass_rate": 1.0,
            "deformation_pass_rate": 1.0,
            "engine_import_pass_rate": 1.0,
            "max_edge_stretch_p99": 0.40,
            "max_volume_change_ratio": 0.15,
            "max_new_self_intersection_ratio": 0.0,
        }
    }
    degraded = {
        "summary": {
            "validator_pass_rate": 0.8333,
            "deformation_pass_rate": 1.0,
            "engine_import_pass_rate": 1.0,
            "max_edge_stretch_p99": 0.42,
            "max_volume_change_ratio": 0.16,
            "max_new_self_intersection_ratio": 0.08,
        }
    }
    cmp = compare_golden_regression(degraded, baseline)
    assert cmp["passed"] is False
    assert len(cmp["regressions"]) >= 2

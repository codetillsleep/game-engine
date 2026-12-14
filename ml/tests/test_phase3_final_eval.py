"""Tests for Phase 3 M8 final evaluation suite (P3-30)."""

from __future__ import annotations

from ml.eval.phase3_final_eval import run_phase3_final_evaluation


def test_phase3_final_evaluation_passes_validators_adversaries_and_engines() -> None:
    report = run_phase3_final_evaluation(include_heavy_100k=False)
    assert report["heldout_humanoid_count"] == 6
    assert report["heldout_pass_rate"] == 1.0
    assert report["engine_imports_passed"] == report["engine_imports_total"]
    assert report["engine_imports_total"] == 18
    assert report["adversarial"]["decline_rate"] == 1.0
    assert report["median_latency_s"] < 180.0
    assert report["p95_latency_s"] < 480.0

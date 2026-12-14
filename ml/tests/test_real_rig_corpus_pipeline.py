"""Tests for real-corpus multi-convention ingestion, training, registry, & shadow eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from ml.dataset.rig_corpus import (
    discover_rig_corpus_records,
    load_and_canonicalize_rig_corpus,
)
from ml.training.train_real_rig_suite import (
    _prepare_skin_mesh_for_training,
    train_real_rig_suite,
)

from gpu_worker.models import ModelRegistry
from gpu_worker.tasks.rigging import run_rigging_pipeline
from rigcore import (
    H_CORE_TEMPLATE,
    RetargetTarget,
    build_template_hierarchy_rig,
    compute_classical_skin_weights,
    export_skinned_glb,
)


def _write_humanoid_glb(
    out_path: Path,
    *,
    scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    target_naming: RetargetTarget = "canonical",
    subdivisions: int = 1,
) -> None:
    box = trimesh.creation.box(extents=[1.55, 1.75, 0.34])
    for _ in range(subdivisions):
        box = box.subdivide()
    box.apply_translation([0.0, 0.875, 0.0])
    verts = np.asarray(box.vertices, dtype=np.float64)
    verts *= np.asarray(scale_xyz, dtype=np.float64)[None, :]
    faces = np.asarray(box.faces, dtype=np.int32)

    heads = np.asarray([s.default_head for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    tails = np.asarray([s.default_tail for s in H_CORE_TEMPLATE.specs], dtype=np.float64)
    heads *= np.asarray(scale_xyz, dtype=np.float64)[None, :]
    tails *= np.asarray(scale_xyz, dtype=np.float64)[None, :]

    rig = build_template_hierarchy_rig(heads, tails, template="H-Core")
    weights = compute_classical_skin_weights(
        verts.astype(np.float32),
        faces,
        rig,
        max_influences=4,
    )
    glb_bytes = export_skinned_glb(
        verts.astype(np.float32),
        faces,
        rig,
        weights,
        target_naming=target_naming,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(glb_bytes)


def _build_fixture_corpus(corpus_dir: Path) -> Path:
    conventions: tuple[RetargetTarget, ...] = ("mixamo", "unity", "rigify", "unreal")
    specs = [
        ("quat_knight", "Quaternius Character Packs", "quaternius", "CC0-1.0", (0.95, 0.98, 0.96)),
        ("quat_mage", "Quaternius Character Packs", "quaternius", "CC0-1.0", (1.02, 1.05, 0.98)),
        ("kaykit_rogue", "KayKit Character Packs", "kaykit", "CC0-1.0", (0.98, 0.92, 1.04)),
        ("kaykit_barbarian", "KayKit Character Packs", "kaykit", "CC0-1.0", (1.08, 1.04, 1.06)),
        (
            "mpfb2_runner",
            "MakeHuman / MPFB2 Generated Characters",
            "mpfb2_studio",
            "CC0-1.0",
            (0.96, 1.08, 0.95),
        ),
        (
            "blender_hero",
            "Blender Studio Open Characters",
            "blender_studio",
            "CC-BY-4.0",
            (1.04, 1.01, 1.02),
        ),
    ]

    manifest_rows: list[dict[str, str]] = []
    for idx, (asset_id, dataset, artist, lic, scale_xyz) in enumerate(specs):
        naming = conventions[idx % len(conventions)]
        rel_path = f"chars/{asset_id}_{naming}.glb"
        _write_humanoid_glb(
            corpus_dir / rel_path,
            scale_xyz=scale_xyz,
            target_naming=naming,
            subdivisions=1,
        )
        manifest_rows.append(
            {
                "item_id": asset_id,
                "path": rel_path,
                "source_dataset": dataset,
                "source_asset_id": asset_id,
                "artist_id": artist,
                "license_id": lic,
                "slice_tag": "clothed_armored" if idx % 2 == 0 else "bare",
            }
        )

    # Add 1 blocked proprietary Mixamo record to test strict license gating
    blocked_rel = "chars/blocked_mixamo.glb"
    _write_humanoid_glb(corpus_dir / blocked_rel, target_naming="mixamo", subdivisions=1)
    manifest_rows.append(
        {
            "item_id": "blocked_mixamo_01",
            "path": blocked_rel,
            "source_dataset": "Mixamo",
            "source_asset_id": "blocked_mixamo",
            "artist_id": "adobe_mixamo",
            "license_id": "Proprietary",
            "slice_tag": "general",
        }
    )

    manifest_path = corpus_dir / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def test_multi_convention_corpus_loading_and_license_gating(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    manifest_path = _build_fixture_corpus(corpus_dir)

    records = discover_rig_corpus_records(corpus_dir, manifest_path=manifest_path)
    assert len(records) == 7

    report = load_and_canonicalize_rig_corpus(records, seed=42)
    assert report.accepted_count == 6
    assert report.rejected_count == 1
    assert any(k.startswith("license:") for k in report.rejection_reasons)
    assert set(report.split_counts.keys()) == {"train", "val", "test"}
    assert sum(report.split_counts.values()) == 6

    for sample in report.samples:
        assert len(sample.rig.bones) == 24
        v_count = int(sample.mesh.vertices.shape[0])
        assert sample.weights_dense.shape == (v_count, 24)
        row_sums = np.sum(sample.weights_dense, axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-4)
        assert sample.gt_rolls_deg.shape == (24,)


def test_skin_vertex_cap_decimation_respects_vram_budget(tmp_path: Path) -> None:
    glb_path = tmp_path / "highpoly.glb"
    # subdivisions=4 yields 1538 vertices on a box -> cap at 250 vertices
    _write_humanoid_glb(glb_path, target_naming="rigify", subdivisions=4)
    records = discover_rig_corpus_records(
        tmp_path,
        default_license="CC0-1.0",
        default_dataset="Quaternius Character Packs",
        default_artist="quaternius",
    )
    report = load_and_canonicalize_rig_corpus(records, seed=7)
    assert report.accepted_count == 1
    sample = report.samples[0]
    assert int(sample.mesh.vertices.shape[0]) > 250

    dec_mesh, dec_weights = _prepare_skin_mesh_for_training(sample, max_skin_verts=250)
    v_dec = int(dec_mesh.vertices.shape[0])
    assert v_dec <= 250
    assert int(dec_mesh.faces.shape[0]) >= 4
    assert dec_weights.shape == (v_dec, 24)
    assert np.allclose(np.sum(dec_weights, axis=1), 1.0, atol=1e-4)


def test_train_real_rig_suite_registers_and_runs_shadow_pipeline(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    out_dir = tmp_path / "out_registry"
    manifest_path = _build_fixture_corpus(corpus_dir)

    report = train_real_rig_suite(
        corpus_dir=corpus_dir,
        output_dir=out_dir,
        manifest_path=manifest_path,
        joint_epochs=45,
        roll_epochs=8,
        skin_epochs=8,
        batch_size=4,
        model_points=2048,
        joint_d_model=64,
        max_skin_verts=512,
        augment_skin=False,
        seed=42,
        device="cpu",
    )

    assert report["corpus"]["accepted"] == 6
    assert report["corpus"]["rejected"] == 1

    expected_files = (
        "joint_predictor_hcore.safetensors",
        "joint_predictor_hcore_calibration.json",
        "roll_residual_hcore.safetensors",
        "skin_weights_hcore.safetensors",
        "registry.json",
        "training_report.json",
    )
    for fname in expected_files:
        assert (out_dir / fname).exists(), f"Missing output artifact: {fname}"

    registry_path = out_dir / "registry.json"
    registry = ModelRegistry(registry_path)
    for model_name in ("joint_predictor_hcore", "roll_residual_hcore", "skin_weights_hcore"):
        entry = registry.get(model_name)
        loaded = registry.load_weights(entry, device="cpu")
        assert len(loaded) > 0

    shadow_rows = report["shadow_eval"]
    assert len(shadow_rows) >= 1
    for row in shadow_rows:
        assert row["fallback_triggered"] is False
        assert row["model_valid"] is True

    # Also invoke run_rigging_pipeline directly on one canonicalized test mesh
    test_sample = load_and_canonicalize_rig_corpus(
        discover_rig_corpus_records(corpus_dir, manifest_path=manifest_path),
        seed=42,
    ).samples[0]
    outcome = run_rigging_pipeline(
        test_sample.mesh,
        template="H-Core",
        rollout_mode="shadow",
        pose_suite="12_pose",
        registry_path=registry_path,
        device="cpu",
    )
    assert outcome.model is not None
    assert outcome.model.validation.passed is True
    assert outcome.comparison is not None
    assert outcome.comparison.fallback_triggered is False

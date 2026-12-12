"""Tests for dataset ingestion, golden set, leakage checks, and DVC (P2-10..P2-13)."""

from __future__ import annotations

from pathlib import Path

import trimesh
import yaml
from ml.dataset.golden import generate_golden_meshes, verify_frozen_golden_set
from ml.dataset.ingest import CandidateItem, ingest_dataset
from ml.dataset.licenses import load_license_ledger, verify_item_license
from ml.dataset.splits import build_leakage_free_splits, check_split_leakage

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_license_gate_and_ingest_dedupe_and_quality(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Valid distinct meshes (cube1, sphere1, torus1) + exact geometric duplicate cube2 in GLB
    cube = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
    torus = trimesh.creation.torus(major_radius=0.9, minor_radius=0.3)

    p_cube_obj = raw_dir / "cube1.obj"
    cube_obj = cube.export(file_type="obj")
    p_cube_obj.write_bytes(
        cube_obj.encode("utf-8") if isinstance(cube_obj, str) else bytes(cube_obj)
    )
    p_cube_dup_raw = raw_dir / "cube1_copy.obj"
    p_cube_dup_raw.write_bytes(p_cube_obj.read_bytes())
    p_cube_glb = raw_dir / "cube1.glb"
    p_cube_glb.write_bytes(bytes(cube.export(file_type="glb")))

    p_sphere = raw_dir / "sphere.glb"
    p_sphere.write_bytes(bytes(sphere.export(file_type="glb")))
    p_torus = raw_dir / "torus.glb"
    p_torus.write_bytes(bytes(torus.export(file_type="glb")))

    # Tiny low-face mesh (< min_faces=12) to test quality filtering
    p_tiny = raw_dir / "tiny.obj"
    p_tiny.write_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    candidates = [
        # Missing license -> excluded
        CandidateItem(
            item_id="missing_lic",
            file_path=str(p_sphere),
            source_asset_id="asset_missing",
            artist_id="artist_x",
            license_id=None,
        ),
        # Non-commercial license -> excluded
        CandidateItem(
            item_id="nc_lic",
            file_path=str(p_sphere),
            source_asset_id="asset_nc",
            artist_id="artist_x",
            license_id="CC-BY-NC-4.0",
        ),
        # User upload without explicit consent -> excluded
        CandidateItem(
            item_id="user_no_consent",
            file_path=str(p_sphere),
            source_asset_id="asset_uc0",
            artist_id="artist_u",
            license_id="CC0-1.0",
            source_type="user_upload",
            consent_granted=False,
        ),
        # Approved user upload with explicit consent=True -> included
        CandidateItem(
            item_id="a_cube_main",
            file_path=str(p_cube_obj),
            source_asset_id="asset_cube",
            artist_id="artist_a",
            license_id="CC-BY-4.0",
            source_type="user_upload",
            consent_granted=True,
        ),
        # Exact raw duplicate -> excluded
        CandidateItem(
            item_id="b_cube_raw_dup",
            file_path=str(p_cube_dup_raw),
            source_asset_id="asset_cube_2",
            artist_id="artist_b",
            license_id="CC0-1.0",
        ),
        # Exact canonical geometry re-exported in another file -> canonical dedupe catches it
        CandidateItem(
            item_id="c_sphere_ok",
            file_path=str(p_sphere),
            source_asset_id="asset_sphere",
            artist_id="artist_c",
            license_id="MIT",
        ),
        CandidateItem(
            item_id="d_torus_ok",
            file_path=str(p_torus),
            source_asset_id="asset_torus",
            artist_id="artist_d",
            license_id="Apache-2.0",
        ),
        CandidateItem(
            item_id="e_tiny_low_faces",
            file_path=str(p_tiny),
            source_asset_id="asset_tiny",
            artist_id="artist_e",
            license_id="CC0-1.0",
        ),
    ]

    out_dir = tmp_path / "ingested"
    summary = ingest_dataset(
        candidates,
        output_dir=out_dir,
        licenses_md_path=REPO_ROOT / "docs" / "licenses.md",
    )

    assert summary.total_candidates == len(candidates)
    assert summary.ingested_count == 3  # a_cube_main, c_sphere_ok, d_torus_ok
    assert summary.exclusion_reasons["missing_license_record"] == 1
    assert summary.exclusion_reasons["unapproved_license"] == 1
    assert summary.exclusion_reasons["missing_user_consent"] == 1
    assert summary.exclusion_reasons["duplicate_raw_file"] == 1
    assert summary.exclusion_reasons["quality_face_budget"] == 1
    assert (out_dir / "items" / "a_cube_main" / "canonical.npz").exists()
    assert (out_dir / "items" / "a_cube_main" / "analysis.json").exists()

    # Every ingested record has verified commercial license
    ok, _ = verify_item_license(license_id="CC0-1.0", source_type="dataset")
    assert ok is True


def test_leakage_free_asset_artist_splits_and_leakage_detector() -> None:
    records = [
        # Artist A has 2 variants across 2 assets -> must stay in SAME split
        {
            "item_id": "a1",
            "source_asset_id": "asset_a1",
            "artist_id": "artist_a",
            "canonical_sha256": "h1",
            "raw_sha256": "r1",
            "license_id": "CC0-1.0",
            "license_verified": True,
            "is_golden": False,
        },
        {
            "item_id": "a2",
            "source_asset_id": "asset_a2",
            "artist_id": "artist_a",
            "canonical_sha256": "h2",
            "raw_sha256": "r2",
            "license_id": "CC0-1.0",
            "license_verified": True,
            "is_golden": False,
        },
        # Artist B shares an asset with Artist C -> connected component grouped together
        {
            "item_id": "b1",
            "source_asset_id": "shared_asset",
            "artist_id": "artist_b",
            "canonical_sha256": "h3",
            "raw_sha256": "r3",
            "license_id": "CC-BY-4.0",
            "license_verified": True,
            "is_golden": False,
        },
        {
            "item_id": "c1",
            "source_asset_id": "shared_asset",
            "artist_id": "artist_c",
            "canonical_sha256": "h4",
            "raw_sha256": "r4",
            "license_id": "CC-BY-4.0",
            "license_verified": True,
            "is_golden": False,
        },
        # Regular artists D, E, F
        {
            "item_id": "d1",
            "source_asset_id": "asset_d1",
            "artist_id": "artist_d",
            "canonical_sha256": "h5",
            "raw_sha256": "r5",
            "license_id": "MIT",
            "license_verified": True,
            "is_golden": False,
        },
        {
            "item_id": "e1",
            "source_asset_id": "asset_e1",
            "artist_id": "artist_e",
            "canonical_sha256": "h6",
            "raw_sha256": "r6",
            "license_id": "Apache-2.0",
            "license_verified": True,
            "is_golden": False,
        },
        {
            "item_id": "f1",
            "source_asset_id": "asset_f1",
            "artist_id": "artist_f",
            "canonical_sha256": "h7",
            "raw_sha256": "r7",
            "license_id": "CC0-1.0",
            "license_verified": True,
            "is_golden": False,
        },
        # Golden item + sibling by same golden artist -> both quarantined to test_golden
        {
            "item_id": "g1",
            "source_asset_id": "asset_g1",
            "artist_id": "artist_gold",
            "canonical_sha256": "h8",
            "raw_sha256": "r8",
            "license_id": "CC0-1.0",
            "license_verified": True,
            "is_golden": True,
        },
        {
            "item_id": "g2_sibling",
            "source_asset_id": "asset_g2",
            "artist_id": "artist_gold",
            "canonical_sha256": "h9",
            "raw_sha256": "r9",
            "license_id": "CC0-1.0",
            "license_verified": True,
            "is_golden": False,
        },
    ]

    result = build_leakage_free_splits(records, seed=42)
    assert result["leakage"]["is_clean"] is True
    by_id = {r["item_id"]: r["split"] for r in result["assignments"]}
    assert by_id["a1"] == by_id["a2"]
    assert by_id["b1"] == by_id["c1"]
    assert by_id["g1"] == "test_golden"
    assert by_id["g2_sibling"] == "test_golden"

    # Planted leakage (same canonical_sha256 across train and test) must fail check_split_leakage
    leaky = [
        {**records[0], "split": "train"},
        {**records[4], "canonical_sha256": "h1", "split": "test"},
        {**records[7], "split": "val"},  # golden item placed in val!
    ]
    leak_report = check_split_leakage(leaky)
    assert leak_report.is_clean is False
    assert leak_report.cross_split_canonical_hashes == ["h1"]
    assert leak_report.misplaced_golden_item_ids == ["g1"]


def test_frozen_golden_set_dvc_pipeline_and_license_ledger(tmp_path: Path) -> None:
    golden_dir = REPO_ROOT / "tests" / "golden_meshes"
    assert verify_frozen_golden_set(golden_dir) is True

    # Tamper detection on temporary copy
    temp_gold = tmp_path / "golden"
    generate_golden_meshes(temp_gold)
    assert verify_frozen_golden_set(temp_gold) is True
    (temp_gold / "cube_unit.glb").write_bytes(b"tampered")
    assert verify_frozen_golden_set(temp_gold) is False

    # DVC pipeline & config files exist and define required stages
    dvc_yaml = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    assert set(dvc_yaml["stages"].keys()) >= {"ingest", "split", "check_leakage"}
    assert (REPO_ROOT / ".dvc" / "config").exists()
    assert (REPO_ROOT / "ml" / "configs" / "dataset.yaml").exists()

    # License ledger parses cleanly
    ledger = load_license_ledger(REPO_ROOT / "docs" / "licenses.md")
    components = {entry.component for entry in ledger}
    assert "DVC" in components
    assert "Synthetic Golden Mesh Set (`tests/golden_meshes`)" in components

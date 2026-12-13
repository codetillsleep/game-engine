"""Frozen CC0-1.0 Golden Characters regression set generator & verifier (P3-20)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import trimesh
from numpy.typing import NDArray

from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from rigcore import (
    DEFORMATION_POSES_16,
    DeformationThresholds,
    compute_classical_skin_weights,
    export_skinned_glb,
    fit_template_joints_from_landmarks,
    run_deformation_suite,
    validate_rig,
    verify_glb_engine_import,
)


@dataclass(frozen=True)
class GoldenCharacterSpec:
    """Configuration defining one procedural CC0-1.0 golden humanoid character."""

    character_id: str
    category: str
    scale: float
    torso_width: float
    leg_height: float
    arm_length: float
    arm_drop_rad: float
    head_radius: float
    has_armor: bool = False
    has_accessory: bool = False


GOLDEN_CHARACTER_SPECS: tuple[GoldenCharacterSpec, ...] = (
    GoldenCharacterSpec(
        character_id="hero_tpose_standard",
        category="standard_t_pose",
        scale=1.0,
        torso_width=0.32,
        leg_height=0.84,
        arm_length=0.58,
        arm_drop_rad=0.0,
        head_radius=0.115,
    ),
    GoldenCharacterSpec(
        character_id="runner_apose_athletic",
        category="athletic_a_pose",
        scale=1.06,
        torso_width=0.28,
        leg_height=0.92,
        arm_length=0.60,
        arm_drop_rad=-0.48,
        head_radius=0.11,
    ),
    GoldenCharacterSpec(
        character_id="knight_armored_pauldrons",
        category="armored_clothed",
        scale=1.02,
        torso_width=0.36,
        leg_height=0.84,
        arm_length=0.58,
        arm_drop_rad=-0.22,
        head_radius=0.12,
        has_armor=True,
    ),
    GoldenCharacterSpec(
        character_id="heavy_broad_shoulders",
        category="broad_heavy_proportions",
        scale=1.08,
        torso_width=0.42,
        leg_height=0.82,
        arm_length=0.60,
        arm_drop_rad=-0.18,
        head_radius=0.125,
    ),
    GoldenCharacterSpec(
        character_id="compact_relaxed_arms",
        category="compact_relaxed",
        scale=0.88,
        torso_width=0.31,
        leg_height=0.74,
        arm_length=0.50,
        arm_drop_rad=-0.62,
        head_radius=0.11,
    ),
    GoldenCharacterSpec(
        character_id="asymmetric_prop_accessory",
        category="hip_accessory",
        scale=1.0,
        torso_width=0.33,
        leg_height=0.84,
        arm_length=0.57,
        arm_drop_rad=-0.32,
        head_radius=0.115,
        has_accessory=True,
    ),
)


def _limb_box(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    width: float,
    depth: float,
) -> trimesh.Trimesh:
    vec = p1 - p0
    length = max(float(np.linalg.norm(vec)), 0.02)
    mid = 0.5 * (p0 + p1)
    box = trimesh.creation.box(extents=[width, length, depth]).subdivide()
    rot = trimesh.geometry.align_vectors(np.array([0.0, 1.0, 0.0]), vec / length)
    box.apply_transform(rot)
    box.apply_translation(mid)
    return cast(trimesh.Trimesh, box)


def _rodrigues_z(angle_rad: float) -> NDArray[np.float64]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _build_golden_character(
    spec: GoldenCharacterSpec,
) -> tuple[bytes, dict[str, tuple[float, float, float]]]:
    s = spec.scale
    torso_w = spec.torso_width * s
    shoulder_half = 0.54 * torso_w
    hip_x = 0.30 * torso_w
    leg_h = spec.leg_height * s
    arm_len = spec.arm_length * s
    head_r = spec.head_radius * s

    pelvis_y = leg_h + 0.06 * s
    mid_spine_y = pelvis_y + 0.18 * s
    chest_y = mid_spine_y + 0.16 * s
    neck_y = chest_y + 0.13 * s
    chin_y = neck_y + 0.07 * s
    head_center_y = chin_y + head_r * 0.9
    head_top_y = head_center_y + head_r
    shoulder_y = chest_y + 0.05 * s

    parts: list[trimesh.Trimesh] = []

    def _add_box(extents: tuple[float, float, float], center: tuple[float, float, float]) -> None:
        b = trimesh.creation.box(extents=extents).subdivide()
        b.apply_translation(center)
        parts.append(cast(trimesh.Trimesh, b))

    _add_box((torso_w * 0.90, 0.14 * s, 0.18 * s), (0.0, pelvis_y + 0.02 * s, 0.0))
    _add_box((torso_w, 0.38 * s, 0.20 * s), (0.0, mid_spine_y + 0.09 * s, 0.0))
    _add_box((0.10 * s, 0.11 * s, 0.10 * s), (0.0, neck_y + 0.02 * s, 0.0))

    head = trimesh.creation.icosphere(subdivisions=2, radius=head_r)
    head.apply_translation([0.0, head_center_y, 0.01 * s])
    parts.append(cast(trimesh.Trimesh, head))

    landmarks: dict[str, tuple[float, float, float]] = {
        "pelvis": (0.0, pelvis_y, 0.0),
        "mid_spine": (0.0, mid_spine_y, 0.0),
        "chest": (0.0, chest_y, 0.02 * s),
        "neck_base": (0.0, neck_y, 0.0),
        "chin": (0.0, chin_y, 0.06 * s),
        "head_top": (0.0, head_top_y, 0.01 * s),
    }

    for side, suffix in ((1.0, "L"), (-1.0, "R")):
        sh = np.array([side * shoulder_half, shoulder_y, 0.0], dtype=np.float64)
        rot = _rodrigues_z(side * spec.arm_drop_rad)
        ua_dir = rot @ np.array([side, 0.0, 0.0], dtype=np.float64)
        elbow = sh + ua_dir * (0.44 * arm_len)
        wrist = sh + ua_dir * (0.84 * arm_len)
        tip = sh + ua_dir * arm_len

        parts.append(_limb_box(sh, tip, 0.09 * s, 0.09 * s))
        landmarks[f"shoulder_{suffix}"] = (float(sh[0]), float(sh[1]), float(sh[2]))
        landmarks[f"elbow_{suffix}"] = (float(elbow[0]), float(elbow[1]), float(elbow[2]))
        landmarks[f"wrist_{suffix}"] = (float(wrist[0]), float(wrist[1]), float(wrist[2]))
        landmarks[f"hand_tip_{suffix}"] = (float(tip[0]), float(tip[1]), float(tip[2]))

        hip = np.array([side * hip_x, leg_h * 0.96, 0.0], dtype=np.float64)
        knee = np.array([side * hip_x, leg_h * 0.50, 0.01 * s], dtype=np.float64)
        ankle = np.array([side * hip_x, 0.07 * s, 0.0], dtype=np.float64)
        toe = np.array([side * hip_x, 0.02 * s, 0.16 * s], dtype=np.float64)

        parts.append(_limb_box(hip, ankle, 0.12 * s, 0.12 * s))
        _add_box((0.12 * s, 0.07 * s, 0.21 * s), (side * hip_x, 0.035 * s, 0.07 * s))

        landmarks[f"hip_{suffix}"] = (float(hip[0]), float(hip[1]), float(hip[2]))
        landmarks[f"knee_{suffix}"] = (float(knee[0]), float(knee[1]), float(knee[2]))
        landmarks[f"ankle_{suffix}"] = (float(ankle[0]), float(ankle[1]), float(ankle[2]))
        landmarks[f"toe_{suffix}"] = (float(toe[0]), float(toe[1]), float(toe[2]))

        if spec.has_armor:
            pauldron_pos = sh + ua_dir * (0.16 * arm_len) + np.array([0.0, 0.06 * s, 0.0])
            _add_box((0.12 * s, 0.07 * s, 0.12 * s), tuple(float(v) for v in pauldron_pos))

    if spec.has_armor:
        _add_box((torso_w * 1.06, 0.12 * s, 0.20 * s), (0.0, pelvis_y + 0.02 * s, 0.0))

    if spec.has_accessory:
        _add_box((0.08 * s, 0.14 * s, 0.10 * s), (hip_x + 0.09 * s, pelvis_y - 0.02 * s, 0.02 * s))

    combined = cast(trimesh.Trimesh, trimesh.util.concatenate(parts))
    glb_bytes = combined.export(file_type="glb")
    if not isinstance(glb_bytes, bytes):
        raise TypeError("Expected binary GLB output from trimesh.")
    return glb_bytes, landmarks


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate_character_files(
    glb_path: Path,
    landmarks_path: Path,
    *,
    character_id: str,
) -> dict[str, Any]:
    glb_bytes = glb_path.read_bytes()
    mesh = parse_mesh_bytes(glb_bytes, source_format=SupportedFormat.GLB)
    landmarks = json.loads(landmarks_path.read_text(encoding="utf-8"))

    rig = fit_template_joints_from_landmarks(
        landmarks,
        vertices=mesh.vertices,
        template="H-Core",
        enforce_symmetry=True,
        input_sha256=mesh.meta.sha256,
    )
    raw_weights = compute_classical_skin_weights(mesh.vertices, mesh.faces, rig, max_influences=4)
    weights = raw_weights.prepare_export_weights(max_influences=4, prune_threshold=0.01)

    val_rep = validate_rig(
        rig,
        skin_weights=weights,
        vertices=mesh.vertices,
        faces=mesh.faces,
        export_mode=True,
    )
    deform_rep = run_deformation_suite(
        mesh.vertices,
        mesh.faces,
        rig,
        weights,
        poses=DEFORMATION_POSES_16,
        thresholds=DeformationThresholds(),
    )

    engine_reports: dict[str, Any] = {}
    for target_naming, engine in (("rigify", "blender"), ("unity", "unity"), ("unreal", "unreal")):
        exported = export_skinned_glb(
            mesh.vertices,
            mesh.faces,
            rig,
            weights,
            target_naming=target_naming,  # type: ignore[arg-type]
        )
        eng_rep = verify_glb_engine_import(
            exported,
            rig,
            weights,
            engine=engine,  # type: ignore[arg-type]
        )
        engine_reports[engine] = eng_rep.to_dict()

    engines_ok = all(bool(rep["passed"]) for rep in engine_reports.values())
    max_stretch = max(float(p.edge_stretch_p99) for p in deform_rep.poses)
    max_vol = max(float(p.volume_change_ratio) for p in deform_rep.poses)
    max_new_si = max(float(p.new_self_intersection_ratio) for p in deform_rep.poses)

    return {
        "character_id": character_id,
        "vertices": int(mesh.vertices.shape[0]),
        "faces": int(mesh.faces.shape[0]),
        "validators_passed": bool(val_rep.passed),
        "failed_validator_codes": val_rep.failed_codes,
        "deformation_passed": bool(deform_rep.passed),
        "failed_poses": deform_rep.failed_poses,
        "max_edge_stretch_p99": max_stretch,
        "max_volume_change_ratio": max_vol,
        "max_new_self_intersection_ratio": max_new_si,
        "engine_imports_passed": engines_ok,
        "engine_reports": engine_reports,
    }


def _summarize_character_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(results), 1)
    return {
        "total_characters": len(results),
        "validator_pass_rate": sum(1 for r in results if r["validators_passed"]) / float(n),
        "deformation_pass_rate": sum(1 for r in results if r["deformation_passed"]) / float(n),
        "engine_import_pass_rate": sum(1 for r in results if r["engine_imports_passed"]) / float(n),
        "max_edge_stretch_p99": max(float(r["max_edge_stretch_p99"]) for r in results),
        "max_volume_change_ratio": max(float(r["max_volume_change_ratio"]) for r in results),
        "max_new_self_intersection_ratio": max(
            float(r["max_new_self_intersection_ratio"]) for r in results
        ),
    }


def generate_golden_characters(output_dir: Path) -> Path:
    """Generate frozen CC0-1.0 golden characters set, manifest, checksums, and baseline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[str] = []
    sha_rows: list[str] = []
    results: list[dict[str, Any]] = []

    for spec in GOLDEN_CHARACTER_SPECS:
        glb_bytes, landmarks = _build_golden_character(spec)
        glb_name = f"{spec.character_id}.glb"
        lm_name = f"{spec.character_id}_landmarks.json"
        glb_path = output_dir / glb_name
        lm_path = output_dir / lm_name

        glb_path.write_bytes(glb_bytes)
        lm_path.write_text(json.dumps(landmarks, indent=2, sort_keys=True), encoding="utf-8")

        glb_sha = _sha256_file(glb_path)
        lm_sha = _sha256_file(lm_path)
        sha_rows.append(f"{glb_sha}  {glb_name}")
        sha_rows.append(f"{lm_sha}  {lm_name}")

        res = _evaluate_character_files(glb_path, lm_path, character_id=spec.character_id)
        results.append(res)

        manifest_rows.append(
            json.dumps(
                {
                    "character_id": spec.character_id,
                    "category": spec.category,
                    "license": "CC0-1.0",
                    "glb_file": glb_name,
                    "glb_sha256": glb_sha,
                    "landmarks_file": lm_name,
                    "landmarks_sha256": lm_sha,
                    "vertices": res["vertices"],
                    "faces": res["faces"],
                },
                sort_keys=True,
            )
        )

    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    (output_dir / "manifest.sha256").write_text("\n".join(sha_rows) + "\n", encoding="utf-8")

    baseline_payload = {
        "schema_version": "1.0.0",
        "poses_evaluated": len(DEFORMATION_POSES_16),
        "summary": _summarize_character_results(results),
        "characters": results,
    }
    (output_dir / "baseline_regression.json").write_text(
        json.dumps(baseline_payload, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def verify_golden_characters_manifest(golden_dir: Path) -> dict[str, Any]:
    """Verify every frozen golden character file matches manifest.jsonl and manifest.sha256."""
    manifest_path = golden_dir / "manifest.jsonl"
    sha_path = golden_dir / "manifest.sha256"
    lines = [
        ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    recorded_shas: dict[str, str] = {}
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            recorded_shas[parts[1]] = parts[0]

    missing_files: list[str] = []
    mismatched_hashes: list[str] = []
    non_cc0: list[str] = []

    for line in lines:
        rec = json.loads(line)
        cid = str(rec["character_id"])
        if rec.get("license") != "CC0-1.0":
            non_cc0.append(cid)
        for fname_key, sha_key in (
            ("glb_file", "glb_sha256"),
            ("landmarks_file", "landmarks_sha256"),
        ):
            fname = str(rec[fname_key])
            fpath = golden_dir / fname
            if not fpath.exists():
                missing_files.append(fname)
                continue
            actual = _sha256_file(fpath)
            if actual != rec.get(sha_key) or recorded_shas.get(fname) != actual:
                mismatched_hashes.append(fname)

    return {
        "is_valid": len(missing_files) == 0 and len(mismatched_hashes) == 0 and len(non_cc0) == 0,
        "count": len(lines),
        "missing_files": missing_files,
        "mismatched_hashes": mismatched_hashes,
        "non_cc0_items": non_cc0,
    }


def compare_golden_regression(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    metric_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Fail if any pass rate drops or deformation stress metric regresses beyond tolerance."""
    cur_s = current["summary"]
    base_s = baseline["summary"]
    regressions: list[str] = []

    for rate_key in ("validator_pass_rate", "deformation_pass_rate", "engine_import_pass_rate"):
        if float(cur_s[rate_key]) < float(base_s[rate_key]):
            regressions.append(
                f"{rate_key} dropped from {base_s[rate_key]:.4f} to {cur_s[rate_key]:.4f}"
            )

    for stress_key in (
        "max_edge_stretch_p99",
        "max_volume_change_ratio",
        "max_new_self_intersection_ratio",
    ):
        delta = float(cur_s[stress_key]) - float(base_s[stress_key])
        if delta > metric_tolerance:
            regressions.append(
                f"{stress_key} regressed by +{delta:.4f} "
                f"({base_s[stress_key]:.4f} -> {cur_s[stress_key]:.4f})"
            )

    return {"passed": len(regressions) == 0, "regressions": regressions}


def run_golden_rig_regression(golden_dir: Path) -> dict[str, Any]:
    """Run full validators + 16-pose deformation + engine import checks on golden characters."""
    integrity = verify_golden_characters_manifest(golden_dir)
    if not integrity["is_valid"]:
        raise RuntimeError(f"Golden characters manifest check failed: {integrity}")

    manifest_lines = [
        json.loads(ln)
        for ln in (golden_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    results = [
        _evaluate_character_files(
            golden_dir / rec["glb_file"],
            golden_dir / rec["landmarks_file"],
            character_id=str(rec["character_id"]),
        )
        for rec in manifest_lines
    ]
    current = {
        "summary": _summarize_character_results(results),
        "characters": results,
    }
    baseline = json.loads((golden_dir / "baseline_regression.json").read_text(encoding="utf-8"))
    cmp = compare_golden_regression(current, baseline)
    return {
        "passed": bool(cmp["passed"])
        and current["summary"]["validator_pass_rate"] == 1.0
        and current["summary"]["deformation_pass_rate"] == 1.0
        and current["summary"]["engine_import_pass_rate"] == 1.0,
        "regressions": cmp["regressions"],
        "summary": current["summary"],
        "characters": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden Characters regression suite (P3-20).")
    parser.add_argument("--golden-dir", type=Path, default=Path("tests/golden_characters"))
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.generate:
        generate_golden_characters(args.golden_dir)
    report = run_golden_rig_regression(args.golden_dir)
    print(json.dumps(report["summary"], indent=2))
    if args.check and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

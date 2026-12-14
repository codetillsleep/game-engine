"""Local RTX 3050 / CPU CLI for auto-rigging meshes with a verified registry (P3-30)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

from gpu_worker.tasks.rigging import RolloutMode, run_rigging_pipeline
from meshcore.parsers import SupportedFormat, parse_mesh_bytes
from rigcore import RetargetTarget, export_skinned_glb


def _detect_format(path: Path) -> SupportedFormat:
    suffix = path.suffix.lower().lstrip(".")
    try:
        return SupportedFormat(suffix)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported mesh format '.{suffix}' for auto-rigging. "
            "Supported: .glb, .gltf, .obj, .stl, .ply"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-rig a local 3D mesh into a skinned GLB using trained checkpoints.",
    )
    parser.add_argument("input_mesh", type=Path, help="Input mesh path (.glb/.gltf/.obj/.stl/.ply)")
    parser.add_argument("output_glb", type=Path, help="Output skinned .glb file path")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("ml/runs/real_rig_v1/registry.json"),
        help="Path to ModelRegistry registry.json",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("model", "shadow", "classical"),
        default="model",
        help="Rollout mode: 'model' (default), 'shadow', or 'classical'",
    )
    parser.add_argument(
        "--target-naming",
        type=str,
        choices=("canonical", "unity", "rigify", "mixamo", "unreal"),
        default="canonical",
        help="Target skeleton bone naming convention",
    )
    parser.add_argument("--source-units", type=str, default="meters")
    parser.add_argument("--source-up", type=str, default="+Y")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    fmt = _detect_format(args.input_mesh)
    raw = args.input_mesh.read_bytes()
    mesh = parse_mesh_bytes(
        raw,
        source_format=fmt,
        source_units=args.source_units,
        source_up=args.source_up,
    )

    mode = cast(RolloutMode, args.mode)
    outcome = run_rigging_pipeline(
        mesh,
        template="H-Core",
        rollout_mode=mode,
        registry_path=args.registry if mode != "classical" else None,
        device=args.device,
    )

    glb_bytes = export_skinned_glb(
        mesh.vertices,
        mesh.faces,
        outcome.served.rig,
        outcome.served.weights,
        vertex_normals=mesh.vertex_normals,
        target_naming=cast(RetargetTarget, args.target_naming),
    )
    args.output_glb.parent.mkdir(parents=True, exist_ok=True)
    args.output_glb.write_bytes(glb_bytes)

    summary = {
        "output_path": str(args.output_glb),
        "vertices": int(mesh.vertices.shape[0]),
        "faces": int(mesh.faces.shape[0]),
        "served_path": outcome.served_path,
        "model_version": outcome.served.model_version,
        "validation_passed": outcome.served.validation.passed,
        "failed_codes": outcome.served.validation.failed_codes,
        "classical_deform_err": outcome.classical.mean_deform_error,
        "model_deform_err": outcome.model.mean_deform_error if outcome.model else None,
        "fallback_triggered": (
            bool(outcome.comparison.fallback_triggered) if outcome.comparison else False
        ),
        "fallback_reason": outcome.comparison.fallback_reason if outcome.comparison else None,
        "latency_ms": outcome.served.latency_ms,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

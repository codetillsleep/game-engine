"""GPL-isolated headless Blender rigging & FBX export tasks (P3-04, P3-06)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from opentelemetry import trace

from blender_worker.celery_app import celery_app
from blender_worker.observability import extract_trace_context

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts" / "v1"
_HEAT_SCRIPT = _SCRIPTS_DIR / "heat_diffusion_skin.py"
_FBX_SCRIPT = _SCRIPTS_DIR / "export_rig_fbx.py"


class BlenderRigError(RuntimeError):
    """Raised when headless Blender heat-skinning or FBX export fails."""


def compute_blender_heat_weights(
    input_glb: Path,
    rig_json: Path,
    output_weights_npz: Path,
    *,
    blender_bin: str | None = None,
    timeout_seconds: int = 180,
) -> Path:
    """Invoke pinned headless Blender in factory startup to solve bone heat weights."""
    resolved_bin = blender_bin or os.getenv("BLENDER_BIN", "/opt/blender/blender")
    cmd = [
        resolved_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(_HEAT_SCRIPT),
        "--",
        str(input_glb),
        str(rig_json),
        str(output_weights_npz),
    ]
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise BlenderRigError(
            f"Blender heat-diffusion skinning timed out after {timeout_seconds}s."
        ) from exc
    except OSError as exc:
        raise BlenderRigError(f"Failed to invoke Blender binary: {exc}") from exc

    if proc.returncode != 0 or not output_weights_npz.exists():
        raise BlenderRigError(
            f"Blender heat-diffusion skinning failed (exit={proc.returncode}): "
            f"{proc.stderr.strip()}"
        )
    return output_weights_npz


def export_skinned_glb_to_fbx(
    input_skinned_glb: Path,
    output_fbx: Path,
    *,
    engine_preset: str = "default",
    blender_bin: str | None = None,
    timeout_seconds: int = 120,
) -> Path:
    """Invoke pinned headless Blender to convert a skinned GLB into binary FBX."""
    if engine_preset not in ("default", "unity", "unreal"):
        raise ValueError(f"Unsupported FBX engine preset '{engine_preset}'.")
    resolved_bin = blender_bin or os.getenv("BLENDER_BIN", "/opt/blender/blender")
    cmd = [
        resolved_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(_FBX_SCRIPT),
        "--",
        str(input_skinned_glb),
        str(output_fbx),
        engine_preset,
    ]
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise BlenderRigError(
            f"Blender FBX rig export timed out after {timeout_seconds}s."
        ) from exc
    except OSError as exc:
        raise BlenderRigError(f"Failed to invoke Blender binary: {exc}") from exc

    if proc.returncode != 0 or not output_fbx.exists():
        raise BlenderRigError(
            f"Blender FBX rig export failed (exit={proc.returncode}): {proc.stderr.strip()}"
        )
    return output_fbx


@celery_app.task(name="blender_worker.tasks.compute_heat_weights", bind=True)
def compute_heat_weights(
    self: Any,
    *,
    input_glb_path: str,
    rig_json_path: str,
    output_weights_path: str,
) -> dict[str, str]:
    """Celery task solving Blender heat-diffusion skin weights into weights.npz."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("blender_worker.compute_heat_weights", context=ctx):
        out = compute_blender_heat_weights(
            Path(input_glb_path), Path(rig_json_path), Path(output_weights_path)
        )
        return {"weights_npz": str(out)}


@celery_app.task(name="blender_worker.tasks.export_rig_fbx", bind=True)
def export_rig_fbx(
    self: Any,
    *,
    input_skinned_glb_path: str,
    output_fbx_path: str,
    engine_preset: str = "default",
) -> dict[str, str]:
    """Celery task exporting a skinned GLB to engine-ready FBX via Blender."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("blender_worker.export_rig_fbx", context=ctx):
        out = export_skinned_glb_to_fbx(
            Path(input_skinned_glb_path),
            Path(output_fbx_path),
            engine_preset=engine_preset,
        )
        return {"output_fbx": str(out)}

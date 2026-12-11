"""GPL-isolated FBX -> GLB conversion task invoking pinned headless Blender LTS (P1-14)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from opentelemetry import trace

from blender_worker.celery_app import celery_app
from blender_worker.observability import extract_trace_context

_SCRIPT_PATH = Path(__file__).resolve().parents[3] / "scripts" / "v1" / "fbx_to_glb.py"


class BlenderConversionError(RuntimeError):
    """Raised when headless Blender fails to convert an FBX asset."""


def convert_fbx_file_to_glb(
    input_fbx: Path,
    output_glb: Path,
    *,
    blender_bin: str | None = None,
    timeout_seconds: int = 120,
) -> Path:
    """Run pinned headless Blender in a clean factory-startup subprocess to export GLB."""
    resolved_bin = blender_bin or os.getenv("BLENDER_BIN", "/opt/blender/blender")
    cmd = [
        resolved_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(_SCRIPT_PATH),
        "--",
        str(input_fbx),
        str(output_glb),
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
        raise BlenderConversionError(
            f"Blender FBX conversion timed out after {timeout_seconds}s."
        ) from exc
    except OSError as exc:
        raise BlenderConversionError(f"Failed to invoke Blender binary: {exc}") from exc

    if proc.returncode != 0 or not output_glb.exists():
        raise BlenderConversionError(
            f"Blender FBX conversion failed (exit={proc.returncode}): {proc.stderr.strip()}"
        )
    return output_glb


@celery_app.task(name="blender_worker.tasks.convert_fbx_to_glb", bind=True)
def convert_fbx_to_glb(
    self: Any,
    *,
    input_path: str,
    output_path: str,
) -> dict[str, str]:
    """Celery task wrapping headless Blender FBX -> GLB conversion."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("blender_worker.convert_fbx_to_glb", context=ctx):
        out = convert_fbx_file_to_glb(Path(input_path), Path(output_path))
        return {"output_glb": str(out)}

"""Architectural boundary tests enforced by AI_3D_PLATFORM.prd Sections 2 and 4."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _iter_python_files(directories: list[Path]) -> list[Path]:
    files: list[Path] = []
    for directory in directories:
        if directory.exists():
            files.extend(sorted(directory.rglob("*.py")))
    return files


def _imported_top_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_ml_never_imported_by_apps_or_workers() -> None:
    """PRD Section 4: /ml is NEVER imported by /apps/* or /workers/*."""
    targets = _iter_python_files([REPO_ROOT / "apps", REPO_ROOT / "workers"])
    violations: list[str] = []
    for path in targets:
        if "ml" in _imported_top_modules(path):
            violations.append(str(path.relative_to(REPO_ROOT)))
    assert not violations, f"Forbidden import of 'ml' found in: {violations}"


def test_blender_gpl_isolation() -> None:
    """PRD Section 4: bpy and blender_worker must not be imported outside /workers/blender."""
    targets = _iter_python_files(
        [
            REPO_ROOT / "apps",
            REPO_ROOT / "packages",
            REPO_ROOT / "workers" / "cpu",
            REPO_ROOT / "workers" / "gpu",
        ]
    )
    violations: list[str] = []
    for path in targets:
        imported = _imported_top_modules(path)
        if imported & {"bpy", "blender_worker"}:
            violations.append(str(path.relative_to(REPO_ROOT)))
    assert not violations, f"Forbidden GPL/Blender import found in: {violations}"


def test_celery_workers_use_json_only_serialization() -> None:
    """PRD Section 2: Never use untrusted pickle (Celery serializers must be JSON only)."""
    worker_configs = [
        REPO_ROOT / "workers" / "cpu" / "src" / "cpu_worker" / "celery_app.py",
        REPO_ROOT / "workers" / "gpu" / "src" / "gpu_worker" / "celery_app.py",
        REPO_ROOT / "workers" / "blender" / "src" / "blender_worker" / "celery_app.py",
    ]
    for config_path in worker_configs:
        text = config_path.read_text(encoding="utf-8")
        assert 'task_serializer="json"' in text, f"Missing JSON task_serializer in {config_path}"
        assert 'result_serializer="json"' in text, (
            f"Missing JSON result_serializer in {config_path}"
        )
        assert 'accept_content=["json"]' in text, f"Missing JSON accept_content in {config_path}"
        assert "pickle" not in text.lower(), f"Forbidden pickle reference in {config_path}"

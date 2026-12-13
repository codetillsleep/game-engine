"""Tests for GPL-isolated Blender heat-diffusion skinning and FBX rig export (P3-04, P3-06)."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from blender_worker.tasks.rig_skin import (
    BlenderRigError,
    compute_blender_heat_weights,
    export_skinned_glb_to_fbx,
    verify_blender_rig_import,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "v1"
_HEAT_SCRIPT = _SCRIPTS_DIR / "heat_diffusion_skin.py"
_FBX_SCRIPT = _SCRIPTS_DIR / "export_rig_fbx.py"
_VERIFY_SCRIPT = _SCRIPTS_DIR / "verify_rig_import.py"
_RIGCORE_SRC = Path(__file__).resolve().parents[3] / "packages" / "rigcore" / "src"


def test_blender_rig_scripts_are_valid_python_and_use_bpy() -> None:
    for script_path, expected_tokens in (
        (_HEAT_SCRIPT, ("ARMATURE_AUTO", "np.savez_compressed")),
        (_FBX_SCRIPT, ("export_scene.fbx", "import_scene.gltf")),
        (_VERIFY_SCRIPT, ("matrix_local", "determinant")),
    ):
        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(script_path))
        imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        assert "bpy" in imports
        for token in expected_tokens:
            assert token in source


def test_rigcore_never_imports_bpy_preserving_gpl_boundary() -> None:
    for py_file in _RIGCORE_SRC.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("bpy"), f"GPL import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("bpy"), f"GPL import in {py_file}"


def test_compute_blender_heat_weights_invokes_headless_blender(tmp_path: Path) -> None:
    in_glb = tmp_path / "mesh.glb"
    rig_json = tmp_path / "rig.json"
    out_npz = tmp_path / "out" / "weights.npz"
    in_glb.write_bytes(b"glTF")
    rig_json.write_text('{"bones": []}', encoding="utf-8")

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "/opt/blender/blender"
        assert "--background" in cmd
        assert "--factory-startup" in cmd
        assert str(in_glb) in cmd
        assert str(rig_json) in cmd
        assert str(out_npz) in cmd
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        out_npz.write_bytes(b"NPZ")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with patch("blender_worker.tasks.rig_skin.subprocess.run", side_effect=_fake_run):
        res = compute_blender_heat_weights(
            in_glb, rig_json, out_npz, blender_bin="/opt/blender/blender"
        )
    assert res == out_npz
    assert out_npz.exists()


def test_export_skinned_glb_to_fbx_and_error_handling(tmp_path: Path) -> None:
    in_glb = tmp_path / "rigged.glb"
    out_fbx = tmp_path / "out" / "rigged_unity.fbx"
    in_glb.write_bytes(b"glTF")

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "unity" in cmd
        out_fbx.parent.mkdir(parents=True, exist_ok=True)
        out_fbx.write_bytes(b"Kaydara FBX Binary  \x00")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with patch("blender_worker.tasks.rig_skin.subprocess.run", side_effect=_fake_run):
        res = export_skinned_glb_to_fbx(
            in_glb, out_fbx, engine_preset="unity", blender_bin="/opt/blender/blender"
        )
    assert res == out_fbx

    with pytest.raises(ValueError, match="Unsupported FBX engine preset"):
        export_skinned_glb_to_fbx(in_glb, out_fbx, engine_preset="godot")

    err_proc = subprocess.CompletedProcess(["blender"], 1, stdout="", stderr="heat failed")
    with (
        patch("blender_worker.tasks.rig_skin.subprocess.run", return_value=err_proc),
        pytest.raises(BlenderRigError, match="heat failed"),
    ):
        compute_blender_heat_weights(in_glb, tmp_path / "rig.json", tmp_path / "fail.npz")


def test_verify_blender_rig_import_invokes_headless_script(tmp_path: Path) -> None:
    in_glb = tmp_path / "rigged.glb"
    report_json = tmp_path / "import_report.json"
    in_glb.write_bytes(b"glTF")

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "verify_rig_import.py" in " ".join(cmd)
        report_json.write_text(
            '{"passed": true, "bone_count": 24, "flipped_bones": []}',
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with patch("blender_worker.tasks.rig_skin.subprocess.run", side_effect=_fake_run):
        rep = verify_blender_rig_import(in_glb, report_json, blender_bin="/opt/blender/blender")
    assert rep["passed"] is True
    assert rep["bone_count"] == 24
    assert rep["flipped_bones"] == []

"""Tests for GPL-isolated headless Blender FBX -> GLB conversion (P1-14)."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from blender_worker.tasks.fbx_convert import BlenderConversionError, convert_fbx_file_to_glb

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "v1" / "fbx_to_glb.py"


def test_blender_fbx_script_is_valid_python_and_uses_bpy() -> None:
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SCRIPT_PATH))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "bpy" in imports
    assert "export_scene.gltf" in source
    assert "import_scene.fbx" in source


def test_convert_fbx_file_to_glb_invokes_pinned_blender_subprocess(tmp_path: Path) -> None:
    in_fbx = tmp_path / "character.fbx"
    in_fbx.write_bytes(b"Kaydara FBX Binary  \x00")
    out_glb = tmp_path / "out" / "character.glb"

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "/opt/blender/blender"
        assert "--background" in cmd
        assert "--factory-startup" in cmd
        assert str(in_fbx) in cmd
        assert str(out_glb) in cmd
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        out_glb.write_bytes(b"glTF\x02\x00\x00\x00")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with patch("blender_worker.tasks.fbx_convert.subprocess.run", side_effect=_fake_run):
        res = convert_fbx_file_to_glb(in_fbx, out_glb, blender_bin="/opt/blender/blender")

    assert res == out_glb
    assert out_glb.exists()


def test_convert_fbx_raises_on_nonzero_exit(tmp_path: Path) -> None:
    in_fbx = tmp_path / "bad.fbx"
    in_fbx.write_bytes(b"bad")
    out_glb = tmp_path / "bad.glb"

    with (
        patch(
            "blender_worker.tasks.fbx_convert.subprocess.run",
            return_value=subprocess.CompletedProcess(["blender"], 1, stdout="", stderr="boom"),
        ),
        pytest.raises(BlenderConversionError, match="boom"),
    ):
        convert_fbx_file_to_glb(in_fbx, out_glb, blender_bin="/opt/blender/blender")

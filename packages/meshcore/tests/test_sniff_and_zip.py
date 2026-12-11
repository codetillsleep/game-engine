"""Tests for P1-09 (magic-byte detection) and P1-10 (safe ZIP bundle validation)."""

from __future__ import annotations

import io
import json
import struct
import zipfile

import pytest

from meshcore.parsers.sniff import SupportedFormat, detect_format_from_bytes, verify_declared_format
from meshcore.parsers.zip_bundle import ZipValidationError, validate_zip_bundle


def _make_valid_glb() -> bytes:
    json_bytes = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    pad = (-len(json_bytes)) % 4
    json_bytes += b" " * pad
    total_len = 12 + 8 + len(json_bytes)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    return header + chunk_hdr + json_bytes


def _make_valid_binary_stl() -> bytes:
    header = b"solid spoofed binary header".ljust(80, b"\x00")
    tri_count = struct.pack("<I", 1)
    tri_record = b"\x00" * 50
    return header + tri_count + tri_record


def _make_zip(entries: list[tuple[str, bytes, int | None]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content, ext_attr in entries:
            info = zipfile.ZipInfo(name)
            if ext_attr is not None:
                info.external_attr = ext_attr
            zf.writestr(info, content)
    return buf.getvalue()


def test_detects_all_six_formats_and_zip_by_content() -> None:
    samples: dict[SupportedFormat, bytes] = {
        SupportedFormat.GLB: _make_valid_glb(),
        SupportedFormat.GLTF: json.dumps({"asset": {"version": "2.0"}, "scenes": []}).encode(),
        SupportedFormat.OBJ: b"# cube\nv 0.0 0.0 0.0\nv 1.0 0.0 0.0\nf 1 2 1\n",
        SupportedFormat.FBX: b"Kaydara FBX Binary  \x00\x1a\x00\xe8\x1c\x00\x00",
        SupportedFormat.PLY: b"ply\nformat ascii 1.0\nelement vertex 1\nend_header\n0 0 0\n",
        SupportedFormat.STL: _make_valid_binary_stl(),
        SupportedFormat.ZIP: _make_zip([("model.obj", b"v 0 0 0\n", None)]),
    }
    for fmt, payload in samples.items():
        matched, res = verify_declared_format(payload, fmt)
        assert matched is True, f"Failed on {fmt}: {res}"


def test_rejects_extension_spoofing_and_html_masquerading_as_obj() -> None:
    html_bytes = b"<html><body><script>alert(1)</script>v 0 0 0</body></html>"
    assert verify_declared_format(html_bytes, SupportedFormat.OBJ)[0] is False

    obj_bytes = b"v 0 0 0\nv 1 0 0\n"
    assert verify_declared_format(obj_bytes, SupportedFormat.GLB)[0] is False

    assert detect_format_from_bytes(b"\x7fELF\x02\x01\x01\x00").detected_format is None


def test_zip_bundle_validates_gltf_and_obj_bundles() -> None:
    gltf_zip = _make_zip(
        [
            ("scene.gltf", json.dumps({"asset": {"version": "2.0"}}).encode(), None),
            ("scene.bin", b"\x00" * 64, None),
        ]
    )
    summary = validate_zip_bundle(gltf_zip)
    assert summary.primary_format == SupportedFormat.GLTF
    assert summary.primary_entry == "scene.gltf"

    obj_zip = _make_zip(
        [
            ("character.obj", b"mtllib mat.mtl\nv 0 0 0\n", None),
            ("mat.mtl", b"newmtl skin\nKd 0.8 0.6 0.5\n", None),
        ]
    )
    obj_summary = validate_zip_bundle(obj_zip)
    assert obj_summary.primary_format == SupportedFormat.OBJ


@pytest.mark.parametrize(
    "bad_path",
    [
        "../escape.obj",
        "subdir/../../escape.obj",
        "/etc/passwd.obj",
        "C:\\Windows\\evil.obj",
        "sub\\..\\..\\evil.obj",
    ],
)
def test_zip_blocks_path_traversal(bad_path: str) -> None:
    data = _make_zip([(bad_path, b"v 0 0 0\n", None)])
    with pytest.raises(ZipValidationError) as exc_info:
        validate_zip_bundle(data)
    assert exc_info.value.code == "ZIP_PATH_TRAVERSAL"


def test_zip_blocks_symlinks_entry_limit_size_limit_and_spoofed_model() -> None:
    symlink_zip = _make_zip([("link.obj", b"/etc/passwd", 0o120777 << 16)])
    with pytest.raises(ZipValidationError) as exc_symlink:
        validate_zip_bundle(symlink_zip)
    assert exc_symlink.value.code == "ZIP_SYMLINK_FORBIDDEN"

    many_entries = [(f"file_{i}.txt", b"x", None) for i in range(501)]
    with pytest.raises(ZipValidationError) as exc_many:
        validate_zip_bundle(_make_zip(many_entries))
    assert exc_many.value.code == "ZIP_TOO_MANY_ENTRIES"

    bomb_zip = _make_zip([("big.obj", b"v 0 0 0\n" + b" " * 4096, None)])
    with pytest.raises(ZipValidationError) as exc_big:
        validate_zip_bundle(bomb_zip, max_uncompressed_bytes=1024)
    assert exc_big.value.code == "ZIP_TOO_LARGE"

    spoofed_zip = _make_zip([("fake.glb", b"not actually a glb", None)])
    with pytest.raises(ZipValidationError) as exc_spoof:
        validate_zip_bundle(spoofed_zip)
    assert exc_spoof.value.code == "ZIP_FORMAT_MISMATCH"

"""Magic-byte and structural 3D format detection (never trust file extensions)."""

from __future__ import annotations

import io
import json
import re
import struct
import zipfile
from dataclasses import dataclass
from enum import StrEnum

_OBJ_VERTEX_RE = re.compile(
    r"(?m)^\s*v\s+[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    r"\s+[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    r"\s+[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    r"(?:\s+[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?){0,4}\s*$"
)
_GLB_JSON_CHUNK_TYPE = 0x4E4F534A
_FBX_BINARY_MAGIC = b"Kaydara FBX Binary  \x00"


class SupportedFormat(StrEnum):
    """Allowlisted upload formats for Phase 1."""

    GLB = "glb"
    GLTF = "gltf"
    OBJ = "obj"
    FBX = "fbx"
    PLY = "ply"
    STL = "stl"
    ZIP = "zip"


@dataclass(frozen=True)
class SniffResult:
    """Result of inspecting raw file bytes."""

    detected_format: SupportedFormat | None
    detail: str


def _sniff_glb(data: bytes) -> SniffResult:
    if len(data) < 20:
        return SniffResult(None, "GLB header truncated")
    magic, version, total_len = struct.unpack("<III", data[:12])
    if magic != 0x46546C67 or version != 2 or total_len < 20 or total_len > len(data):
        return SniffResult(None, "Invalid GLB v2 header")
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    if chunk_type != _GLB_JSON_CHUNK_TYPE or 20 + chunk_len > len(data):
        return SniffResult(None, "Missing or truncated GLB JSON chunk")
    try:
        doc = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return SniffResult(None, "Invalid JSON in GLB header chunk")
    if not isinstance(doc, dict) or not isinstance(doc.get("asset"), dict):
        return SniffResult(None, "GLB JSON missing asset object")
    return SniffResult(SupportedFormat.GLB, "Valid glTF 2.0 binary container")


def _sniff_ply(data: bytes) -> SniffResult:
    end_idx = data.find(b"end_header", 0, 65536)
    if end_idx == -1:
        return SniffResult(None, "PLY header missing end_header")
    header_bytes = data[: end_idx + len(b"end_header")]
    try:
        header_text = header_bytes.decode("ascii", errors="strict")
    except UnicodeDecodeError:
        return SniffResult(None, "PLY header is not valid ASCII")
    lines = [line.strip() for line in header_text.splitlines()]
    if not lines or lines[0] != "ply":
        return SniffResult(None, "Missing ply magic header")
    has_format = any(
        line.startswith(("format ascii", "format binary_little_endian", "format binary_big_endian"))
        for line in lines[:20]
    )
    has_end_header = "end_header" in lines
    if not (has_format and has_end_header):
        return SniffResult(None, "PLY header missing format or end_header")
    return SniffResult(SupportedFormat.PLY, "Valid PLY header")


def _is_binary_stl(data: bytes) -> bool:
    if len(data) < 84:
        return False
    tri_count = struct.unpack("<I", data[80:84])[0]
    return bool(tri_count > 0 and len(data) == 84 + 50 * tri_count)


def detect_format_from_bytes(data: bytes) -> SniffResult:
    """Detect 3D asset or ZIP container format strictly from magic bytes and structure."""
    if not data:
        return SniffResult(None, "Empty payload")

    if data[:4] == b"glTF":
        return _sniff_glb(data)

    if data[:4] in {b"PK\x03\x04", b"PK\x05\x06"} and zipfile.is_zipfile(io.BytesIO(data)):
        return SniffResult(SupportedFormat.ZIP, "Valid ZIP archive")

    if data.startswith(_FBX_BINARY_MAGIC) and len(data) >= 27:
        return SniffResult(SupportedFormat.FBX, "Valid Kaydara binary FBX")

    if data.startswith((b"ply\n", b"ply\r\n")):
        return _sniff_ply(data)

    if _is_binary_stl(data):
        return SniffResult(SupportedFormat.STL, "Valid binary STL")

    if b"\x00" in data[:8192]:
        return SniffResult(None, "Unrecognized binary format")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return SniffResult(None, "Unrecognized non-UTF-8 payload")

    stripped = text.lstrip()
    head = stripped[:2048]
    if "; FBX" in head or "FBXHeaderExtension:" in head:
        return SniffResult(SupportedFormat.FBX, "Valid ASCII FBX")

    lowered = stripped.lower()
    if (
        lowered.startswith("solid")
        and "facet normal" in lowered
        and "vertex" in lowered
        and "endsolid" in lowered
    ):
        return SniffResult(SupportedFormat.STL, "Valid ASCII STL")

    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
        except json.JSONDecodeError:
            doc = None
        if isinstance(doc, dict):
            asset = doc.get("asset")
            if isinstance(asset, dict) and isinstance(asset.get("version"), str):
                return SniffResult(SupportedFormat.GLTF, "Valid glTF JSON")

    if not head.lower().startswith(("<html", "<!doctype", "<?xml")) and _OBJ_VERTEX_RE.search(text):
        return SniffResult(SupportedFormat.OBJ, "Valid Wavefront OBJ")

    return SniffResult(None, "Content does not match any supported 3D format")


def verify_declared_format(
    data: bytes,
    declared_format: SupportedFormat,
) -> tuple[bool, SniffResult]:
    """Check whether detected magic-byte/structural format matches declared_format."""
    result = detect_format_from_bytes(data)
    return result.detected_format == declared_format, result

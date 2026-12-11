"""Conformance corpus verification tests (P1-18 and Phase 1 Done-When)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from cpu_worker.security.clamav import ScanResult
from cpu_worker.tasks.ingest import run_ingest_checks
from meshcore.canonical import source_bbox
from meshcore.parsers import (
    MeshParseError,
    SupportedFormat,
    detect_format_from_bytes,
    parse_mesh_bytes,
)
from meshcore.serializers import export_preview_glb, render_thumbnail_webp

CORPUS_ROOT = Path(__file__).resolve().parent / "conformance_corpus"


class _CorpusEicarScanner:
    def scan_bytes(self, data: bytes) -> ScanResult:
        if b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE" in data:
            return ScanResult(
                clean=False,
                signature="Eicar-Test-Signature",
                raw_response="stream: Eicar-Test-Signature FOUND",
            )
        return ScanResult(clean=True, signature=None, raw_response="stream: OK")


def test_conformance_corpus_has_at_least_20_valid_files_per_format() -> None:
    for fmt in ("glb", "gltf", "obj", "fbx", "ply", "stl"):
        files = list((CORPUS_ROOT / "valid" / fmt).glob(f"*.{fmt}"))
        assert len(files) >= 20, f"Expected >= 20 valid {fmt} files, found {len(files)}"


def test_valid_corpus_parse_rate_and_canonical_bbox_roundtrip() -> None:
    parsed_ok = 0
    total = 0

    for fmt_name in ("glb", "gltf", "obj", "ply", "stl"):
        fmt = SupportedFormat(fmt_name)
        for path in sorted((CORPUS_ROOT / "valid" / fmt_name).glob(f"*.{fmt_name}")):
            total += 1
            data = path.read_bytes()
            mesh = parse_mesh_bytes(data, source_format=fmt)
            parsed_ok += 1

            # Check canonical bbox round-trip error <= 1e-5 relative
            src_min, src_max = source_bbox(mesh)
            canon_min = mesh.vertices.min(axis=0).astype(np.float64)
            canon_max = mesh.vertices.max(axis=0).astype(np.float64)
            if fmt != SupportedFormat.STL:
                diag = max(float(np.linalg.norm(canon_max - canon_min)), 1e-6)
                rel_err = float(
                    max(
                        np.max(np.abs(src_min - canon_min)),
                        np.max(np.abs(src_max - canon_max)),
                    )
                    / diag
                )
                assert rel_err <= 1e-5, f"{path.name} round-trip error {rel_err} > 1e-5"

            if path.name.endswith("_00." + fmt_name):
                preview = export_preview_glb(mesh)
                assert preview[:4] == b"glTF"
                thumb = render_thumbnail_webp(mesh, size=512)
                with Image.open(io.BytesIO(thumb)) as im:
                    assert im.format == "WEBP"
                    assert im.size == (512, 512)

    assert total >= 100
    assert (parsed_ok / total) >= 0.98

    # All 20 FBX files pass magic-byte detection and enforce GPL Blender isolation
    fbx_files = sorted((CORPUS_ROOT / "valid" / "fbx").glob("*.fbx"))
    assert len(fbx_files) >= 20
    for fbx_path in fbx_files:
        fbx_bytes = fbx_path.read_bytes()
        assert detect_format_from_bytes(fbx_bytes).detected_format == SupportedFormat.FBX
        try:
            parse_mesh_bytes(fbx_bytes, source_format=SupportedFormat.FBX)
        except MeshParseError as exc:
            assert exc.code == "FBX_REQUIRES_BLENDER"
        else:
            raise AssertionError("FBX must require isolated Blender worker")


def test_malformed_corpus_fails_cleanly_without_uncaught_exceptions() -> None:
    malformed_files = sorted((CORPUS_ROOT / "malformed").iterdir())
    assert len(malformed_files) >= 5
    for path in malformed_files:
        ext = path.suffix.lstrip(".").lower()
        fmt = SupportedFormat(ext)
        try:
            parse_mesh_bytes(path.read_bytes(), source_format=fmt)
        except MeshParseError:
            pass
        else:
            raise AssertionError(f"Malformed fixture {path.name} unexpectedly parsed cleanly")


def test_hostile_corpus_100_percent_contained() -> None:
    hostile_files = sorted((CORPUS_ROOT / "hostile").iterdir())
    assert len(hostile_files) >= 5
    scanner = _CorpusEicarScanner()
    cases: list[tuple[str, bytes, str]] = [
        (path.name, path.read_bytes(), path.suffix.lstrip(".").lower()) for path in hostile_files
    ]
    eicar_payload = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    cases.append(("eicar.glb", eicar_payload, "glb"))

    for name, payload, ext in cases:
        res = run_ingest_checks(
            data=payload,
            declared_format=ext,
            storage_key=f"org/proj/asset/v1/{name}",
            quarantine_key=f"quarantine/{name}",
            scanner=scanner,
            move_to_quarantine=lambda _s, _d: None,
        )
        assert res.status in {"quarantined", "rejected"}, (
            f"Hostile fixture {name} was not contained (status={res.status})"
        )

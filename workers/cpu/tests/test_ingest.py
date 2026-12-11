"""Tests for ClamAV TCP INSTREAM scanning (EICAR quarantine) and CPU ingest checks."""

from __future__ import annotations

import io
import json
import socketserver
import struct
import threading
import zipfile
from collections.abc import Iterator

import pytest

from cpu_worker.security.clamav import ClamAVTCPClient
from cpu_worker.tasks.ingest import run_ingest_checks

EICAR_BYTES = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"


class _MockClamdHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        command = self._read_until_null()
        if command != b"zINSTREAM":
            self.request.sendall(b"UNKNOWN COMMAND\0")
            return
        payload = bytearray()
        while True:
            length_bytes = self._read_exact(4)
            if len(length_bytes) < 4:
                break
            chunk_len = struct.unpack("!I", length_bytes)[0]
            if chunk_len == 0:
                break
            payload.extend(self._read_exact(chunk_len))
        if b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE" in payload:
            self.request.sendall(b"stream: Eicar-Test-Signature FOUND\0")
        else:
            self.request.sendall(b"stream: OK\0")

    def _read_until_null(self) -> bytes:
        buf = bytearray()
        while True:
            ch = self.request.recv(1)
            if not ch or ch == b"\0":
                break
            buf.extend(ch)
        return bytes(buf)

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.request.recv(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)


@pytest.fixture()
def mock_clamd_port() -> Iterator[int]:
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockClamdHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()


def _make_glb() -> bytes:
    json_bytes = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    total_len = 12 + 8 + len(json_bytes)
    return (
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
    )


def test_eicar_test_file_quarantined_before_parsing(mock_clamd_port: int) -> None:
    moved: list[tuple[str, str]] = []
    scanner = ClamAVTCPClient(host="127.0.0.1", port=mock_clamd_port, timeout_seconds=5.0)
    src_key = "org/proj/asset/v1/original.glb"
    quarantine_key = "quarantine/org/proj/asset/v1/original.glb"

    result = run_ingest_checks(
        data=EICAR_BYTES,
        declared_format="glb",
        storage_key=src_key,
        quarantine_key=quarantine_key,
        scanner=scanner,
        move_to_quarantine=lambda s, d: moved.append((s, d)),
    )

    assert result.status == "quarantined"
    assert result.scan_status == "infected"
    assert result.scan_signature == "Eicar-Test-Signature"
    assert result.error_code == "MALWARE_DETECTED"
    assert result.storage_key == quarantine_key
    assert moved == [(src_key, quarantine_key)]


def test_clamav_unreachable_fails_closed() -> None:
    scanner = ClamAVTCPClient(host="127.0.0.1", port=1, timeout_seconds=0.5)
    result = run_ingest_checks(
        data=_make_glb(),
        declared_format="glb",
        storage_key="a/b/c/v1/original.glb",
        quarantine_key="quarantine/a/b/c/v1/original.glb",
        scanner=scanner,
        move_to_quarantine=lambda _s, _d: None,
    )
    assert result.status == "failed"
    assert result.scan_status == "error"
    assert result.error_code == "SCAN_FAILED"


def test_clean_glb_and_obj_zip_succeed_and_mismatches_reject(mock_clamd_port: int) -> None:
    scanner = ClamAVTCPClient(host="127.0.0.1", port=mock_clamd_port, timeout_seconds=5.0)

    ok_glb = run_ingest_checks(
        data=_make_glb(),
        declared_format="glb",
        storage_key="a/b/c/v1/original.glb",
        quarantine_key="q/a",
        scanner=scanner,
        move_to_quarantine=lambda _s, _d: None,
    )
    assert ok_glb.status == "ready"
    assert ok_glb.scan_status == "clean"
    assert ok_glb.detected_format == "glb"
    assert ok_glb.sha256 is not None and len(ok_glb.sha256) == 64

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hero.obj", b"v 0 0 0\nv 1 0 0\n")
        zf.writestr("hero.mtl", b"newmtl skin\n")
    ok_zip = run_ingest_checks(
        data=buf.getvalue(),
        declared_format="zip",
        storage_key="a/b/c/v2/original.zip",
        quarantine_key="q/b",
        scanner=scanner,
        move_to_quarantine=lambda _s, _d: None,
    )
    assert ok_zip.status == "ready"
    assert ok_zip.detected_format == "obj"

    mismatch = run_ingest_checks(
        data=b"v 0 0 0\n",
        declared_format="glb",
        storage_key="a/b/c/v3/original.glb",
        quarantine_key="q/c",
        scanner=scanner,
        move_to_quarantine=lambda _s, _d: None,
    )
    assert mismatch.status == "rejected"
    assert mismatch.error_code == "FORMAT_MISMATCH"

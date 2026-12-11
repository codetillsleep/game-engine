"""ClamAV (clamd) TCP INSTREAM scanner client (P1-11)."""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from typing import Protocol

_CHUNK_SIZE = 65536


class ClamAVError(RuntimeError):
    """Raised when ClamAV cannot complete a scan safely."""


@dataclass(frozen=True)
class ScanResult:
    """Outcome of a ClamAV malware scan."""

    clean: bool
    signature: str | None
    raw_response: str


class ClamAVScanner(Protocol):
    """Scanner protocol for ClamAV integration."""

    def scan_bytes(self, data: bytes) -> ScanResult:
        """Scan an in-memory payload for malware."""


class ClamAVTCPClient:
    """TCP client implementing clamd's zINSTREAM protocol."""

    def __init__(self, *, host: str, port: int = 3310, timeout_seconds: float = 30.0) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout_seconds

    def scan_bytes(self, data: bytes) -> ScanResult:
        """Stream bytes to clamd and return a fail-closed ScanResult."""
        try:
            with socket.create_connection((self._host, self._port), timeout=self._timeout) as sock:
                sock.settimeout(self._timeout)
                sock.sendall(b"zINSTREAM\0")
                view = memoryview(data)
                for offset in range(0, len(view), _CHUNK_SIZE):
                    chunk = view[offset : offset + _CHUNK_SIZE]
                    sock.sendall(struct.pack("!I", len(chunk)))
                    sock.sendall(chunk)
                sock.sendall(b"\x00\x00\x00\x00")

                chunks: list[bytes] = []
                while True:
                    buf = sock.recv(4096)
                    if not buf:
                        break
                    chunks.append(buf)
                    if b"\0" in buf:
                        break
        except OSError as exc:
            raise ClamAVError(f"ClamAV connection failed: {exc}") from exc

        raw = b"".join(chunks).split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()
        if raw == "stream: OK":
            return ScanResult(clean=True, signature=None, raw_response=raw)
        if raw.startswith("stream:") and raw.endswith("FOUND"):
            sig = raw[len("stream:") : -len("FOUND")].strip()
            return ScanResult(clean=False, signature=sig or "UNKNOWN", raw_response=raw)
        raise ClamAVError(f"Unexpected ClamAV response: {raw!r}")

"""Safe ZIP bundle validation for GLTF+bin and OBJ+MTL uploads (P1-10)."""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from dataclasses import dataclass

from meshcore.parsers.sniff import SupportedFormat, verify_declared_format

MAX_ZIP_ENTRIES = 500
MAX_ZIP_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
_CHUNK_SIZE = 65536
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SYMLINK_MODE = 0o120000
_MODEL_EXT_MAP: dict[str, SupportedFormat] = {
    ".gltf": SupportedFormat.GLTF,
    ".glb": SupportedFormat.GLB,
    ".obj": SupportedFormat.OBJ,
    ".fbx": SupportedFormat.FBX,
    ".ply": SupportedFormat.PLY,
    ".stl": SupportedFormat.STL,
}


class ZipValidationError(ValueError):
    """Structured error raised when a ZIP bundle violates safety or format rules."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ZipBundleSummary:
    """Validated summary of a ZIP upload bundle."""

    entry_count: int
    total_uncompressed_bytes: int
    primary_entry: str
    primary_format: SupportedFormat
    entries: list[str]


def _validate_entry_path(raw_name: str) -> str:
    if raw_name.startswith(("/", "\\")) or _DRIVE_PREFIX_RE.match(raw_name):
        raise ZipValidationError(
            "ZIP_PATH_TRAVERSAL",
            f"Absolute path not allowed in ZIP: {raw_name}",
        )
    parts = re.split(r"[\\/]+", raw_name)
    if any(part == ".." for part in parts):
        raise ZipValidationError(
            "ZIP_PATH_TRAVERSAL",
            f"Path traversal segment '..' not allowed in ZIP: {raw_name}",
        )
    normalized = posixpath.normpath("/".join(part for part in parts if part and part != "."))
    if normalized.startswith(".."):
        raise ZipValidationError(
            "ZIP_PATH_TRAVERSAL",
            f"Unsafe normalized path in ZIP: {raw_name}",
        )
    return normalized


def validate_zip_bundle(
    data: bytes,
    *,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> ZipBundleSummary:
    """Validate a ZIP bundle against traversal, symlinks, zip bombs, and format spoofing."""
    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise ZipValidationError("ZIP_INVALID", "File is not a valid ZIP archive.")

    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise ZipValidationError(
                    "ZIP_TOO_MANY_ENTRIES",
                    f"ZIP archive has {len(infos)} entries (max {max_entries}).",
                )

            declared_total = 0
            actual_total = 0
            safe_entries: list[str] = []
            primary_candidate: tuple[str, SupportedFormat, bytes] | None = None

            for info in infos:
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == _SYMLINK_MODE:
                    raise ZipValidationError(
                        "ZIP_SYMLINK_FORBIDDEN",
                        f"Symlink entry forbidden in ZIP: {info.filename}",
                    )

                normalized = _validate_entry_path(info.filename)
                if info.is_dir():
                    continue

                declared_total += info.file_size
                if declared_total > max_uncompressed_bytes:
                    raise ZipValidationError(
                        "ZIP_TOO_LARGE",
                        "ZIP uncompressed size exceeds allowed limit.",
                    )

                ext = posixpath.splitext(normalized)[1].lower()
                expected_fmt = _MODEL_EXT_MAP.get(ext)
                collect_bytes = expected_fmt is not None and primary_candidate is None
                buf = bytearray()

                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        actual_total += len(chunk)
                        if actual_total > max_uncompressed_bytes:
                            raise ZipValidationError(
                                "ZIP_TOO_LARGE",
                                "ZIP decompressed stream exceeds allowed limit.",
                            )
                        if collect_bytes:
                            buf.extend(chunk)

                safe_entries.append(normalized)
                if expected_fmt is not None and primary_candidate is None:
                    primary_candidate = (normalized, expected_fmt, bytes(buf))

            if primary_candidate is None:
                raise ZipValidationError(
                    "ZIP_NO_MODEL_FOUND",
                    "ZIP bundle does not contain a supported 3D model file.",
                )

            primary_name, primary_fmt, primary_bytes = primary_candidate
            matched, result = verify_declared_format(primary_bytes, primary_fmt)
            if not matched:
                raise ZipValidationError(
                    "ZIP_FORMAT_MISMATCH",
                    f"Primary model '{primary_name}' failed {primary_fmt.value} check: "
                    f"{result.detail}",
                )

            return ZipBundleSummary(
                entry_count=len(infos),
                total_uncompressed_bytes=actual_total,
                primary_entry=primary_name,
                primary_format=primary_fmt,
                entries=safe_entries,
            )
    except zipfile.BadZipFile as exc:
        raise ZipValidationError("ZIP_INVALID", "Corrupted ZIP archive.") from exc

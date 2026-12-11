"""3D format parsers, magic-byte sniffing, and safe ZIP bundle checks."""

from meshcore.parsers.mesh_parser import MeshParseError, parse_mesh_bytes
from meshcore.parsers.sniff import SupportedFormat, detect_format_from_bytes, verify_declared_format
from meshcore.parsers.zip_bundle import ZipBundleSummary, ZipValidationError, validate_zip_bundle

__all__ = [
    "MeshParseError",
    "SupportedFormat",
    "ZipBundleSummary",
    "ZipValidationError",
    "detect_format_from_bytes",
    "parse_mesh_bytes",
    "validate_zip_bundle",
    "verify_declared_format",
]

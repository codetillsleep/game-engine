"""Asset ingestion: ClamAV scan first, then ZIP/magic-byte verification (P1-09 to P1-11)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import boto3
from opentelemetry import trace

from cpu_worker.celery_app import celery_app
from cpu_worker.observability import extract_trace_context
from cpu_worker.security.clamav import ClamAVError, ClamAVScanner, ClamAVTCPClient
from meshcore.parsers.sniff import SupportedFormat, verify_declared_format
from meshcore.parsers.zip_bundle import ZipValidationError, validate_zip_bundle


@dataclass(frozen=True)
class IngestResult:
    """Outcome of running malware scan + container/format validation on an upload."""

    status: str
    scan_status: str
    scan_signature: str | None
    detected_format: str | None
    sha256: str | None
    error_code: str | None
    error_message: str | None
    storage_key: str


def run_ingest_checks(
    *,
    data: bytes,
    declared_format: str,
    storage_key: str,
    quarantine_key: str,
    scanner: ClamAVScanner,
    move_to_quarantine: Callable[[str, str], None],
) -> IngestResult:
    """Run ClamAV scan BEFORE any unzipping/parsing, then validate ZIP & magic bytes."""
    try:
        scan = scanner.scan_bytes(data)
    except ClamAVError as exc:
        return IngestResult(
            status="failed",
            scan_status="error",
            scan_signature=None,
            detected_format=None,
            sha256=None,
            error_code="SCAN_FAILED",
            error_message=str(exc),
            storage_key=storage_key,
        )

    if not scan.clean:
        move_to_quarantine(storage_key, quarantine_key)
        return IngestResult(
            status="quarantined",
            scan_status="infected",
            scan_signature=scan.signature,
            detected_format=None,
            sha256=None,
            error_code="MALWARE_DETECTED",
            error_message=f"Malware signature detected: {scan.signature}",
            storage_key=quarantine_key,
        )

    normalized_declared = declared_format.strip().lower()
    if normalized_declared not in {fmt.value for fmt in SupportedFormat}:
        return IngestResult(
            status="rejected",
            scan_status="clean",
            scan_signature=None,
            detected_format=None,
            sha256=None,
            error_code="UNSUPPORTED_FORMAT",
            error_message=f"Unsupported declared format: {declared_format}",
            storage_key=storage_key,
        )
    declared_enum = SupportedFormat(normalized_declared)

    is_zip_bytes = data[:4] in {b"PK\x03\x04", b"PK\x05\x06"}
    if declared_enum == SupportedFormat.ZIP or is_zip_bytes:
        if declared_enum != SupportedFormat.ZIP:
            return IngestResult(
                status="rejected",
                scan_status="clean",
                scan_signature=None,
                detected_format="zip",
                sha256=None,
                error_code="FORMAT_MISMATCH",
                error_message=f"File is a ZIP archive, not {declared_enum.value}.",
                storage_key=storage_key,
            )
        try:
            summary = validate_zip_bundle(data)
        except ZipValidationError as exc:
            return IngestResult(
                status="rejected",
                scan_status="clean",
                scan_signature=None,
                detected_format="zip",
                sha256=None,
                error_code=exc.code,
                error_message=str(exc),
                storage_key=storage_key,
            )
        detected_format = summary.primary_format.value
    else:
        matched, sniff = verify_declared_format(data, declared_enum)
        if not matched:
            return IngestResult(
                status="rejected",
                scan_status="clean",
                scan_signature=None,
                detected_format=sniff.detected_format.value if sniff.detected_format else None,
                sha256=None,
                error_code="FORMAT_MISMATCH",
                error_message=(
                    f"Declared format '{declared_enum.value}' does not match payload "
                    f"({sniff.detail})."
                ),
                storage_key=storage_key,
            )
        detected_format = declared_enum.value

    digest = hashlib.sha256(data).hexdigest()
    return IngestResult(
        status="ready",
        scan_status="clean",
        scan_signature=None,
        detected_format=detected_format,
        sha256=digest,
        error_code=None,
        error_message=None,
        storage_key=storage_key,
    )


@celery_app.task(name="cpu_worker.tasks.ingest_uploaded_asset", bind=True)
def ingest_uploaded_asset(
    self: Any,
    *,
    asset_id: str,
    version_id: str,
    storage_key: str,
    quarantine_key: str,
    declared_format: str,
) -> dict[str, Any]:
    """Celery task: fetch object bytes from S3/MinIO, scan with ClamAV, and validate format."""
    headers = getattr(self.request, "headers", None) or {}
    ctx = extract_trace_context(headers)
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("cpu_worker.ingest_uploaded_asset", context=ctx):
        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://minio:9000"),
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin_change_me"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )
        bucket = os.getenv("S3_BUCKET", "ai3d-assets")
        obj = s3.get_object(Bucket=bucket, Key=storage_key)
        data = obj["Body"].read()

        def _move_to_quarantine(src: str, dst: str) -> None:
            s3.copy_object(Bucket=bucket, CopySource={"Bucket": bucket, "Key": src}, Key=dst)
            s3.delete_object(Bucket=bucket, Key=src)

        scanner = ClamAVTCPClient(
            host=os.getenv("CLAMAV_HOST", "clamav"),
            port=int(os.getenv("CLAMAV_PORT", "3310")),
        )
        result = run_ingest_checks(
            data=data,
            declared_format=declared_format,
            storage_key=storage_key,
            quarantine_key=quarantine_key,
            scanner=scanner,
            move_to_quarantine=_move_to_quarantine,
        )
        return {
            "asset_id": asset_id,
            "version_id": version_id,
            "status": result.status,
            "scan_status": result.scan_status,
            "scan_signature": result.scan_signature,
            "detected_format": result.detected_format,
            "sha256": result.sha256,
            "error_code": result.error_code,
            "error_message": result.error_message,
            "storage_key": result.storage_key,
        }

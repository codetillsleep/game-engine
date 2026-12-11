"""S3-compatible presigned multipart upload and signed download storage client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from fastapi import Depends

from api.config import Settings, get_settings


def build_original_key(
    *,
    org_id: str,
    project_id: str,
    asset_id: str,
    version_number: int,
    ext: str,
) -> str:
    """Build Section 5.7 storage key: {org}/{project}/{asset}/{version}/original.<ext>."""
    return f"{org_id}/{project_id}/{asset_id}/v{version_number}/original.{ext}"


def build_quarantine_key(storage_key: str) -> str:
    """Return quarantine storage key prefix for infected uploads."""
    return f"quarantine/{storage_key}"


@dataclass(frozen=True)
class UploadedPart:
    """Multipart part metadata already present in object storage."""

    part_number: int
    etag: str
    size: int


@dataclass(frozen=True)
class CompletedPart:
    """Completed multipart part sent by client to finalize upload."""

    part_number: int
    etag: str


class StorageClient(Protocol):
    """Object storage protocol supporting direct presigned multipart uploads."""

    def create_multipart_upload(self, *, key: str, content_type: str) -> str:
        """Initiate a multipart upload and return its upload_id."""

    def presign_upload_part(
        self,
        *,
        key: str,
        upload_id: str,
        part_number: int,
        expires_in: int,
    ) -> str:
        """Return a presigned PUT URL for a specific part number."""

    def list_uploaded_parts(self, *, key: str, upload_id: str) -> list[UploadedPart]:
        """List already-uploaded parts for resumable multipart uploads."""

    def complete_multipart_upload(
        self,
        *,
        key: str,
        upload_id: str,
        parts: list[CompletedPart],
    ) -> None:
        """Assemble uploaded parts into the final object."""

    def presign_download(
        self,
        *,
        key: str,
        expires_in: int,
        filename: str,
    ) -> str:
        """Return a short-lived signed GET URL (<= 15 min)."""


class S3StorageClient:
    """Boto3 S3 / MinIO implementation of StorageClient."""

    def __init__(self, settings: Settings) -> None:
        self._bucket = settings.s3_bucket
        boto_cfg = BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"})
        self._internal = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
            config=boto_cfg,
        )
        self._public = boto3.client(
            "s3",
            endpoint_url=settings.s3_public_endpoint_url,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            region_name=settings.s3_region,
            config=boto_cfg,
        )

    def create_multipart_upload(self, *, key: str, content_type: str) -> str:
        resp = self._internal.create_multipart_upload(
            Bucket=self._bucket,
            Key=key,
            ContentType=content_type,
        )
        return str(resp["UploadId"])

    def presign_upload_part(
        self,
        *,
        key: str,
        upload_id: str,
        part_number: int,
        expires_in: int,
    ) -> str:
        return str(
            self._public.generate_presigned_url(
                ClientMethod="upload_part",
                Params={
                    "Bucket": self._bucket,
                    "Key": key,
                    "UploadId": upload_id,
                    "PartNumber": part_number,
                },
                ExpiresIn=expires_in,
            )
        )

    def list_uploaded_parts(self, *, key: str, upload_id: str) -> list[UploadedPart]:
        parts: list[UploadedPart] = []
        marker: int | None = None
        while True:
            kwargs: dict[str, Any] = {
                "Bucket": self._bucket,
                "Key": key,
                "UploadId": upload_id,
            }
            if marker is not None:
                kwargs["PartNumberMarker"] = marker
            resp = self._internal.list_parts(**kwargs)
            for part in resp.get("Parts", []):
                parts.append(
                    UploadedPart(
                        part_number=int(part["PartNumber"]),
                        etag=str(part["ETag"]).strip('"'),
                        size=int(part["Size"]),
                    )
                )
            if not resp.get("IsTruncated"):
                break
            marker = int(resp["NextPartNumberMarker"])
        return parts

    def complete_multipart_upload(
        self,
        *,
        key: str,
        upload_id: str,
        parts: list[CompletedPart],
    ) -> None:
        ordered = sorted(parts, key=lambda p: p.part_number)
        self._internal.complete_multipart_upload(
            Bucket=self._bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={
                "Parts": [{"PartNumber": p.part_number, "ETag": p.etag} for p in ordered]
            },
        )

    def presign_download(
        self,
        *,
        key: str,
        expires_in: int,
        filename: str,
    ) -> str:
        return str(
            self._public.generate_presigned_url(
                ClientMethod="get_object",
                Params={
                    "Bucket": self._bucket,
                    "Key": key,
                    "ResponseContentDisposition": f'attachment; filename="{filename}"',
                },
                ExpiresIn=expires_in,
            )
        )


def get_storage_client(settings: Settings = Depends(get_settings)) -> StorageClient:
    """FastAPI dependency returning the configured StorageClient."""
    return S3StorageClient(settings)

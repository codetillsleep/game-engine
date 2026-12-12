"""Org-scoped AssetAnalysis SQLAlchemy 2.0 model cached by input hash + pipeline version."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from api.db import Base, new_id, utcnow
from meshcore.analysis import AnalysisReport


class AssetAnalysis(Base):
    """Persisted versioned AnalysisReport cached by (org_id, asset_version_id, hash, pipeline)."""

    __tablename__ = "asset_analyses"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "asset_version_id",
            "input_sha256",
            "pipeline_version",
            name="uq_asset_analysis_cache",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("assets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    asset_version_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("asset_versions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    input_sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    pipeline_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    report_json: Mapped[str] = mapped_column(Text, nullable=False)
    compute_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )


def upsert_asset_analysis(
    db: Session,
    *,
    org_id: str,
    asset_id: str,
    asset_version_id: str,
    storage_key: str,
    report: AnalysisReport,
) -> AssetAnalysis:
    """Insert or update an org-scoped AssetAnalysis row idempotently."""
    existing = db.scalar(
        select(AssetAnalysis).where(
            AssetAnalysis.org_id == org_id,
            AssetAnalysis.asset_version_id == asset_version_id,
            AssetAnalysis.input_sha256 == report.input_sha256,
            AssetAnalysis.pipeline_version == report.pipeline_version,
        )
    )
    now = utcnow()
    serialized = report.to_json()
    if existing is not None:
        existing.schema_version = report.schema_version
        existing.storage_key = storage_key
        existing.report_json = serialized
        existing.compute_time_ms = report.compute_time_ms
        existing.updated_at = now
        db.commit()
        db.refresh(existing)
        return existing

    row = AssetAnalysis(
        id=new_id(),
        org_id=org_id,
        asset_id=asset_id,
        asset_version_id=asset_version_id,
        input_sha256=report.input_sha256,
        pipeline_version=report.pipeline_version,
        schema_version=report.schema_version,
        storage_key=storage_key,
        report_json=serialized,
        compute_time_ms=report.compute_time_ms,
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row

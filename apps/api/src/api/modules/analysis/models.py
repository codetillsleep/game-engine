"""Org-scoped AssetAnalysis SQLAlchemy 2.0 model cached by input hash + pipeline version."""

from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    select,
)
from sqlalchemy.orm import Mapped, Session, mapped_column

from api.db import Base, new_id, utcnow
from meshcore.analysis import AnalysisReport
from meshcore.intelligence import INTELLIGENCE_SCHEMA_VERSION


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


class AssetClassification(Base):
    """Org-scoped ML classification + OOD prediction + user override (P2-16, P2-19)."""

    __tablename__ = "asset_classifications"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "asset_version_id",
            name="uq_asset_classification_version",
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
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False)
    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    is_ood: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ood_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    user_override_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_user_override: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    override_by_user_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    override_note: Mapped[str | None] = mapped_column(String(512), nullable=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=INTELLIGENCE_SCHEMA_VERSION,
    )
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


class AssetLandmarks(Base):
    """Org-scoped canonical humanoid landmarks + pose/orientation prediction (P2-17, P2-18)."""

    __tablename__ = "asset_landmarks"
    __table_args__ = (
        UniqueConstraint(
            "org_id",
            "asset_version_id",
            name="uq_asset_landmarks_version",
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
    landmarks_json: Mapped[str] = mapped_column(Text, nullable=False)
    pose: Mapped[str] = mapped_column(String(32), nullable=False)
    pose_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    up_axis: Mapped[str] = mapped_column(String(8), nullable=False)
    up_axis_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    facing: Mapped[str] = mapped_column(String(8), nullable=False)
    facing_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=INTELLIGENCE_SCHEMA_VERSION,
    )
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


def upsert_asset_classification(
    db: Session,
    *,
    org_id: str,
    asset_id: str,
    asset_version_id: str,
    predicted_class: str,
    probabilities: dict[str, float],
    confidence: float,
    temperature: float,
    is_ood: bool,
    ood: dict[str, object],
    model_name: str,
    model_version: str,
    input_sha256: str,
) -> AssetClassification:
    """Insert or update an org-scoped predicted classification while preserving overrides."""
    existing = db.scalar(
        select(AssetClassification).where(
            AssetClassification.org_id == org_id,
            AssetClassification.asset_version_id == asset_version_id,
        )
    )
    now = utcnow()
    if existing is not None:
        existing.predicted_class = predicted_class
        existing.probabilities_json = json.dumps(probabilities, sort_keys=True)
        existing.confidence = float(confidence)
        existing.temperature = float(temperature)
        existing.is_ood = bool(is_ood)
        existing.ood_json = json.dumps(ood, sort_keys=True)
        existing.model_name = model_name
        existing.model_version = model_version
        existing.input_sha256 = input_sha256
        existing.updated_at = now
        db.commit()
        db.refresh(existing)
        return existing

    row = AssetClassification(
        id=new_id(),
        org_id=org_id,
        asset_id=asset_id,
        asset_version_id=asset_version_id,
        predicted_class=predicted_class,
        probabilities_json=json.dumps(probabilities, sort_keys=True),
        confidence=float(confidence),
        temperature=float(temperature),
        is_ood=bool(is_ood),
        ood_json=json.dumps(ood, sort_keys=True),
        model_name=model_name,
        model_version=model_version,
        input_sha256=input_sha256,
        schema_version=INTELLIGENCE_SCHEMA_VERSION,
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def upsert_asset_landmarks(
    db: Session,
    *,
    org_id: str,
    asset_id: str,
    asset_version_id: str,
    landmarks: list[dict[str, object]],
    pose: str,
    pose_confidence: float,
    up_axis: str,
    up_axis_confidence: float,
    facing: str,
    facing_confidence: float,
    model_name: str,
    model_version: str,
    input_sha256: str,
) -> AssetLandmarks:
    """Insert or update org-scoped landmark and orientation predictions."""
    existing = db.scalar(
        select(AssetLandmarks).where(
            AssetLandmarks.org_id == org_id,
            AssetLandmarks.asset_version_id == asset_version_id,
        )
    )
    now = utcnow()
    if existing is not None:
        existing.landmarks_json = json.dumps(landmarks)
        existing.pose = pose
        existing.pose_confidence = float(pose_confidence)
        existing.up_axis = up_axis
        existing.up_axis_confidence = float(up_axis_confidence)
        existing.facing = facing
        existing.facing_confidence = float(facing_confidence)
        existing.model_name = model_name
        existing.model_version = model_version
        existing.input_sha256 = input_sha256
        existing.updated_at = now
        db.commit()
        db.refresh(existing)
        return existing

    row = AssetLandmarks(
        id=new_id(),
        org_id=org_id,
        asset_id=asset_id,
        asset_version_id=asset_version_id,
        landmarks_json=json.dumps(landmarks),
        pose=pose,
        pose_confidence=float(pose_confidence),
        up_axis=up_axis,
        up_axis_confidence=float(up_axis_confidence),
        facing=facing,
        facing_confidence=float(facing_confidence),
        model_name=model_name,
        model_version=model_version,
        input_sha256=input_sha256,
        schema_version=INTELLIGENCE_SCHEMA_VERSION,
        created_at=now,
        updated_at=now,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row

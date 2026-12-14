"""Org-scoped Rig, RigVersion, ShadowRun, RolloutConfig, Consent, and QA Queue models (M8)."""

from __future__ import annotations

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
)
from sqlalchemy.orm import Mapped, mapped_column

from api.db import Base, new_id, utcnow


class RigRecord(Base):
    """Org-scoped primary auto-rig record linked to an Asset + AssetVersion."""

    __tablename__ = "rigs"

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
    template: Mapped[str] = mapped_column(String(32), default="H-Core", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    active_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    active_version_number: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    served_path: Mapped[str] = mapped_column(String(32), default="classical", nullable=False)
    rollout_mode: Mapped[str] = mapped_column(String(32), default="shadow", nullable=False)
    eligibility_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    validation_passed: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    validation_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    deformation_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    export_refs_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_by: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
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


class RigVersionRecord(Base):
    """Immutable snapshot of a rig version for deterministic diff and byte-identical revert."""

    __tablename__ = "rig_versions"
    __table_args__ = (
        UniqueConstraint("rig_id", "version_number", name="uq_rig_versions_rig_number"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    rig_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("rigs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    canonical_rig_json: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="auto_rig", nullable=False)
    note: Mapped[str] = mapped_column(String(256), default="", nullable=False)
    reverted_from_version_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_by: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        nullable=False,
    )


class RigShadowRun(Base):
    """Side-by-side shadow comparison record (classical vs learned model) (P3-27)."""

    __tablename__ = "rig_shadow_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    rig_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("rigs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    asset_version_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("asset_versions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    served_path: Mapped[str] = mapped_column(String(32), nullable=False)
    classical_validator_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    model_validator_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    classical_deform_error: Mapped[float] = mapped_column(Float, nullable=False)
    model_deform_error: Mapped[float] = mapped_column(Float, nullable=False)
    joint_cd_j2j: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    classical_latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    model_latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), default="none", nullable=False)
    fallback_triggered: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    fallback_reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    comparison_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        index=True,
        nullable=False,
    )


class RigRolloutConfig(Base):
    """Global platform rollout config allowing instant rollback <= 15 min (P3-27)."""

    __tablename__ = "rig_rollout_configs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default="global")
    mode: Mapped[str] = mapped_column(String(32), default="shadow", nullable=False)
    active_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rollback_reason: Mapped[str | None] = mapped_column(String(512), nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String(36), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )


class UserConsent(Base):
    """Explicit opt-in consent ledger per org + user + scope (PRD Section 0 & P3-29)."""

    __tablename__ = "consents"
    __table_args__ = (
        UniqueConstraint("org_id", "user_id", "scope", name="uq_consents_org_user_scope"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(String(64), nullable=False)
    granted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    policy_version: Mapped[str] = mapped_column(String(32), default="2026-12-v1", nullable=False)
    granted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        nullable=False,
    )


class RigCorrectionQueueItem(Base):
    """Opt-in user rig edit captured into the curated QA queue ONLY when consent is active."""

    __tablename__ = "rig_correction_queue"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    rig_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("rigs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    from_version_id: Mapped[str] = mapped_column(String(36), nullable=False)
    to_version_id: Mapped[str] = mapped_column(String(36), nullable=False)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    consent_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("consents.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    diff_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending_qa", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        index=True,
        nullable=False,
    )

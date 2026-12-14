"""Phase 3 M8 rigs, versions, shadow runs, rollout config, consents, and QA queue."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0006_rigs_and_consents"
down_revision = "0005_asset_intelligence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "rigs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("asset_id", sa.String(length=36), nullable=False),
        sa.Column("asset_version_id", sa.String(length=36), nullable=False),
        sa.Column("template", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("active_version_id", sa.String(length=36), nullable=True),
        sa.Column("active_version_number", sa.Integer(), nullable=False),
        sa.Column("served_path", sa.String(length=32), nullable=False),
        sa.Column("rollout_mode", sa.String(length=32), nullable=False),
        sa.Column("eligibility_json", sa.Text(), nullable=False),
        sa.Column("validation_passed", sa.Boolean(), nullable=False),
        sa.Column("validation_json", sa.Text(), nullable=False),
        sa.Column("deformation_json", sa.Text(), nullable=False),
        sa.Column("export_refs_json", sa.Text(), nullable=False),
        sa.Column("created_by", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["asset_version_id"], ["asset_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rigs_org_id", "rigs", ["org_id"], unique=False)
    op.create_index("ix_rigs_asset_id", "rigs", ["asset_id"], unique=False)
    op.create_index("ix_rigs_asset_version_id", "rigs", ["asset_version_id"], unique=False)

    op.create_table(
        "rig_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("rig_id", sa.String(length=36), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("canonical_rig_json", sa.Text(), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("note", sa.String(length=256), nullable=False),
        sa.Column("reverted_from_version_id", sa.String(length=36), nullable=True),
        sa.Column("created_by", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["rig_id"], ["rigs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("rig_id", "version_number", name="uq_rig_versions_rig_number"),
    )
    op.create_index("ix_rig_versions_org_id", "rig_versions", ["org_id"], unique=False)
    op.create_index("ix_rig_versions_rig_id", "rig_versions", ["rig_id"], unique=False)

    op.create_table(
        "rig_shadow_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("rig_id", sa.String(length=36), nullable=False),
        sa.Column("asset_version_id", sa.String(length=36), nullable=False),
        sa.Column("served_path", sa.String(length=32), nullable=False),
        sa.Column("classical_validator_passed", sa.Boolean(), nullable=False),
        sa.Column("model_validator_passed", sa.Boolean(), nullable=False),
        sa.Column("classical_deform_error", sa.Float(), nullable=False),
        sa.Column("model_deform_error", sa.Float(), nullable=False),
        sa.Column("joint_cd_j2j", sa.Float(), nullable=False),
        sa.Column("classical_latency_ms", sa.Integer(), nullable=False),
        sa.Column("model_latency_ms", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("fallback_triggered", sa.Boolean(), nullable=False),
        sa.Column("fallback_reason", sa.String(length=256), nullable=True),
        sa.Column("comparison_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["asset_version_id"], ["asset_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["rig_id"], ["rigs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rig_shadow_runs_org_id", "rig_shadow_runs", ["org_id"], unique=False)
    op.create_index("ix_rig_shadow_runs_rig_id", "rig_shadow_runs", ["rig_id"], unique=False)
    op.create_index(
        "ix_rig_shadow_runs_asset_version_id",
        "rig_shadow_runs",
        ["asset_version_id"],
        unique=False,
    )
    op.create_index(
        "ix_rig_shadow_runs_created_at", "rig_shadow_runs", ["created_at"], unique=False
    )

    op.create_table(
        "rig_rollout_configs",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("active_model_version", sa.String(length=64), nullable=True),
        sa.Column("rollback_reason", sa.String(length=512), nullable=True),
        sa.Column("updated_by", sa.String(length=36), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "consents",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("scope", sa.String(length=64), nullable=False),
        sa.Column("granted", sa.Boolean(), nullable=False),
        sa.Column("policy_version", sa.String(length=32), nullable=False),
        sa.Column("granted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("org_id", "user_id", "scope", name="uq_consents_org_user_scope"),
    )
    op.create_index("ix_consents_org_id", "consents", ["org_id"], unique=False)
    op.create_index("ix_consents_user_id", "consents", ["user_id"], unique=False)

    op.create_table(
        "rig_correction_queue",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("rig_id", sa.String(length=36), nullable=False),
        sa.Column("from_version_id", sa.String(length=36), nullable=False),
        sa.Column("to_version_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("consent_id", sa.String(length=36), nullable=False),
        sa.Column("diff_json", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["consent_id"], ["consents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["rig_id"], ["rigs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_rig_correction_queue_org_id", "rig_correction_queue", ["org_id"], unique=False
    )
    op.create_index(
        "ix_rig_correction_queue_rig_id", "rig_correction_queue", ["rig_id"], unique=False
    )
    op.create_index(
        "ix_rig_correction_queue_user_id", "rig_correction_queue", ["user_id"], unique=False
    )
    op.create_index(
        "ix_rig_correction_queue_consent_id",
        "rig_correction_queue",
        ["consent_id"],
        unique=False,
    )
    op.create_index(
        "ix_rig_correction_queue_created_at",
        "rig_correction_queue",
        ["created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_rig_correction_queue_created_at", table_name="rig_correction_queue")
    op.drop_index("ix_rig_correction_queue_consent_id", table_name="rig_correction_queue")
    op.drop_index("ix_rig_correction_queue_user_id", table_name="rig_correction_queue")
    op.drop_index("ix_rig_correction_queue_rig_id", table_name="rig_correction_queue")
    op.drop_index("ix_rig_correction_queue_org_id", table_name="rig_correction_queue")
    op.drop_table("rig_correction_queue")

    op.drop_index("ix_consents_user_id", table_name="consents")
    op.drop_index("ix_consents_org_id", table_name="consents")
    op.drop_table("consents")

    op.drop_table("rig_rollout_configs")

    op.drop_index("ix_rig_shadow_runs_created_at", table_name="rig_shadow_runs")
    op.drop_index("ix_rig_shadow_runs_asset_version_id", table_name="rig_shadow_runs")
    op.drop_index("ix_rig_shadow_runs_rig_id", table_name="rig_shadow_runs")
    op.drop_index("ix_rig_shadow_runs_org_id", table_name="rig_shadow_runs")
    op.drop_table("rig_shadow_runs")

    op.drop_index("ix_rig_versions_rig_id", table_name="rig_versions")
    op.drop_index("ix_rig_versions_org_id", table_name="rig_versions")
    op.drop_table("rig_versions")

    op.drop_index("ix_rigs_asset_version_id", table_name="rigs")
    op.drop_index("ix_rigs_asset_id", table_name="rigs")
    op.drop_index("ix_rigs_org_id", table_name="rigs")
    op.drop_table("rigs")

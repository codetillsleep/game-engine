"""Asset analysis persistence migration (P2-05)."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_asset_analyses"
down_revision = "0003_jobs_audit_metering"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "asset_analyses",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("asset_id", sa.String(length=36), nullable=False),
        sa.Column("asset_version_id", sa.String(length=36), nullable=False),
        sa.Column("input_sha256", sa.String(length=64), nullable=False),
        sa.Column("pipeline_version", sa.String(length=32), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column("report_json", sa.Text(), nullable=False),
        sa.Column("compute_time_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["asset_version_id"], ["asset_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "org_id",
            "asset_version_id",
            "input_sha256",
            "pipeline_version",
            name="uq_asset_analysis_cache",
        ),
    )
    op.create_index("ix_asset_analyses_org_id", "asset_analyses", ["org_id"], unique=False)
    op.create_index("ix_asset_analyses_asset_id", "asset_analyses", ["asset_id"], unique=False)
    op.create_index(
        "ix_asset_analyses_asset_version_id",
        "asset_analyses",
        ["asset_version_id"],
        unique=False,
    )
    op.create_index(
        "ix_asset_analyses_input_sha256",
        "asset_analyses",
        ["input_sha256"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_asset_analyses_input_sha256", table_name="asset_analyses")
    op.drop_index("ix_asset_analyses_asset_version_id", table_name="asset_analyses")
    op.drop_index("ix_asset_analyses_asset_id", table_name="asset_analyses")
    op.drop_index("ix_asset_analyses_org_id", table_name="asset_analyses")
    op.drop_table("asset_analyses")

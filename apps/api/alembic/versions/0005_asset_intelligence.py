"""Asset classification and humanoid landmarks persistence migration (P2-16..P2-19)."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0005_asset_intelligence"
down_revision = "0004_asset_analyses"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "asset_classifications",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("asset_id", sa.String(length=36), nullable=False),
        sa.Column("asset_version_id", sa.String(length=36), nullable=False),
        sa.Column("predicted_class", sa.String(length=64), nullable=False),
        sa.Column("probabilities_json", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("temperature", sa.Float(), nullable=False),
        sa.Column("is_ood", sa.Boolean(), nullable=False),
        sa.Column("ood_json", sa.Text(), nullable=False),
        sa.Column("user_override_class", sa.String(length=64), nullable=True),
        sa.Column("is_user_override", sa.Boolean(), nullable=False),
        sa.Column("override_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("override_note", sa.String(length=512), nullable=True),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("input_sha256", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["asset_version_id"], ["asset_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "org_id",
            "asset_version_id",
            name="uq_asset_classification_version",
        ),
    )
    op.create_index(
        "ix_asset_classifications_org_id", "asset_classifications", ["org_id"], unique=False
    )
    op.create_index(
        "ix_asset_classifications_asset_id", "asset_classifications", ["asset_id"], unique=False
    )
    op.create_index(
        "ix_asset_classifications_asset_version_id",
        "asset_classifications",
        ["asset_version_id"],
        unique=False,
    )

    op.create_table(
        "asset_landmarks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=False),
        sa.Column("asset_id", sa.String(length=36), nullable=False),
        sa.Column("asset_version_id", sa.String(length=36), nullable=False),
        sa.Column("landmarks_json", sa.Text(), nullable=False),
        sa.Column("pose", sa.String(length=32), nullable=False),
        sa.Column("pose_confidence", sa.Float(), nullable=False),
        sa.Column("up_axis", sa.String(length=8), nullable=False),
        sa.Column("up_axis_confidence", sa.Float(), nullable=False),
        sa.Column("facing", sa.String(length=8), nullable=False),
        sa.Column("facing_confidence", sa.Float(), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("input_sha256", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["asset_id"], ["assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["asset_version_id"], ["asset_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["org_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "org_id",
            "asset_version_id",
            name="uq_asset_landmarks_version",
        ),
    )
    op.create_index("ix_asset_landmarks_org_id", "asset_landmarks", ["org_id"], unique=False)
    op.create_index("ix_asset_landmarks_asset_id", "asset_landmarks", ["asset_id"], unique=False)
    op.create_index(
        "ix_asset_landmarks_asset_version_id",
        "asset_landmarks",
        ["asset_version_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_asset_landmarks_asset_version_id", table_name="asset_landmarks")
    op.drop_index("ix_asset_landmarks_asset_id", table_name="asset_landmarks")
    op.drop_index("ix_asset_landmarks_org_id", table_name="asset_landmarks")
    op.drop_table("asset_landmarks")

    op.drop_index(
        "ix_asset_classifications_asset_version_id",
        table_name="asset_classifications",
    )
    op.drop_index("ix_asset_classifications_asset_id", table_name="asset_classifications")
    op.drop_index("ix_asset_classifications_org_id", table_name="asset_classifications")
    op.drop_table("asset_classifications")

"""drop dead gig footprint from feed ml feature store

Removes all gig-related tables, columns, and indexes after the gig marketplace
was retired. No gig events/content/RPCs arrive any more, so this data is dead.
Dev data is disposable; this migration is destructive (no data preservation).

Revision ID: 20260624_0003
Revises: 20260525_0002
Create Date: 2026-06-24 00:00:00.000000

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "20260624_0003"
down_revision: Union[str, Sequence[str], None] = "20260525_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Drop all gig tables, columns, and indexes."""

    # Standalone gig tables.
    op.execute("DROP INDEX IF EXISTS idx_ml_gig_content_map_content")
    op.execute("DROP TABLE IF EXISTS ml_gig_content_map")

    op.execute("DROP INDEX IF EXISTS idx_ml_user_gig_type_affinity_lookup")
    op.execute("DROP TABLE IF EXISTS ml_user_gig_type_affinity_index")

    # ml_user_item_events gig column + its index (partitioned table: dropping the
    # column on the parent cascades to all partitions).
    op.execute("DROP INDEX IF EXISTS idx_ml_user_item_events_gig_occurred")
    op.execute("ALTER TABLE ml_user_item_events DROP COLUMN IF EXISTS gig_id")

    # ml_item_features gig columns.
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_id")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_title")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_type")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_status")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_currency")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_estimated_price")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_accepted_price")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_quote_count")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS gig_urgency")
    op.execute("ALTER TABLE ml_item_features DROP COLUMN IF EXISTS total_gig_completion_count")

    # ml_user_profiles gig columns.
    op.execute("ALTER TABLE ml_user_profiles DROP COLUMN IF EXISTS gig_type_affinities")
    op.execute("ALTER TABLE ml_user_profiles DROP COLUMN IF EXISTS total_gig_completions")


def downgrade() -> None:
    """Recreate the gig tables, columns, and indexes (best-effort)."""

    # ml_user_profiles gig columns.
    op.execute(
        "ALTER TABLE ml_user_profiles ADD COLUMN IF NOT EXISTS total_gig_completions INTEGER NOT NULL DEFAULT 0"
    )
    op.execute(
        "ALTER TABLE ml_user_profiles ADD COLUMN IF NOT EXISTS gig_type_affinities JSONB NOT NULL DEFAULT '{}'::jsonb"
    )

    # ml_item_features gig columns.
    op.execute(
        "ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS total_gig_completion_count INTEGER NOT NULL DEFAULT 0"
    )
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_urgency VARCHAR(32)")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_quote_count INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_accepted_price NUMERIC(18, 2)")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_estimated_price NUMERIC(18, 2)")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_currency VARCHAR(16)")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_status VARCHAR(32)")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_type VARCHAR(32)")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_title TEXT")
    op.execute("ALTER TABLE ml_item_features ADD COLUMN IF NOT EXISTS gig_id VARCHAR(64) UNIQUE")

    # ml_user_item_events gig column + index.
    op.execute("ALTER TABLE ml_user_item_events ADD COLUMN IF NOT EXISTS gig_id VARCHAR(64)")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_item_events_gig_occurred
            ON ml_user_item_events(gig_id, occurred_at DESC)
        """
    )

    # Standalone gig tables.
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_user_gig_type_affinity_index (
            user_id VARCHAR(64) NOT NULL,
            gig_type VARCHAR(64) NOT NULL,
            affinity_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            last_active_at TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (user_id, gig_type)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_gig_type_affinity_lookup
            ON ml_user_gig_type_affinity_index (gig_type, affinity_score DESC, last_active_at DESC)
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_gig_content_map (
            gig_id VARCHAR(64) PRIMARY KEY,
            content_id VARCHAR(64),
            creator_id VARCHAR(64),
            client_id VARCHAR(64),
            hired_user_id VARCHAR(64),
            latest_status VARCHAR(32),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_gig_content_map_content
            ON ml_gig_content_map(content_id)
        """
    )

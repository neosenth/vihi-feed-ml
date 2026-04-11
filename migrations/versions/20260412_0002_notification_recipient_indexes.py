"""notification recipient indexes

Revision ID: 20260412_0002
Revises: 20260408_0001
Create Date: 2026-04-12 18:10:00.000000

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "20260412_0002"
down_revision: Union[str, Sequence[str], None] = "20260408_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_user_creator_affinity_index (
            user_id VARCHAR(64) NOT NULL,
            creator_id VARCHAR(64) NOT NULL,
            affinity_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            last_active_at TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (user_id, creator_id)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_creator_affinity_lookup
            ON ml_user_creator_affinity_index (creator_id, affinity_score DESC, last_active_at DESC)
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_user_hashtag_affinity_index (
            user_id VARCHAR(64) NOT NULL,
            hashtag VARCHAR(255) NOT NULL,
            affinity_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            last_active_at TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (user_id, hashtag)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_hashtag_affinity_lookup
            ON ml_user_hashtag_affinity_index (hashtag, affinity_score DESC, last_active_at DESC)
        """
    )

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
        CREATE INDEX IF NOT EXISTS idx_ml_follow_edges_following_active
            ON ml_follow_edges (following_id, is_active, updated_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_follow_edges_follower_active
            ON ml_follow_edges (follower_id, is_active, updated_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_profiles_embedding_hnsw
            ON ml_user_profiles USING hnsw (embedding vector_cosine_ops)
            WHERE embedding IS NOT NULL
        """
    )


def downgrade() -> None:
    """Downgrade schema."""

    op.execute("DROP INDEX IF EXISTS idx_ml_user_profiles_embedding_hnsw")
    op.execute("DROP INDEX IF EXISTS idx_ml_follow_edges_follower_active")
    op.execute("DROP INDEX IF EXISTS idx_ml_follow_edges_following_active")
    op.execute("DROP INDEX IF EXISTS idx_ml_user_gig_type_affinity_lookup")
    op.execute("DROP TABLE IF EXISTS ml_user_gig_type_affinity_index")
    op.execute("DROP INDEX IF EXISTS idx_ml_user_hashtag_affinity_lookup")
    op.execute("DROP TABLE IF EXISTS ml_user_hashtag_affinity_index")
    op.execute("DROP INDEX IF EXISTS idx_ml_user_creator_affinity_lookup")
    op.execute("DROP TABLE IF EXISTS ml_user_creator_affinity_index")

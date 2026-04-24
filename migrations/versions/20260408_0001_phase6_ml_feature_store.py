"""phase6 ml feature store

Revision ID: 20260408_0001
Revises:
Create Date: 2026-04-08 22:45:00.000000

"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "20260408_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _month_floor(value: datetime) -> datetime:
    return value.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _add_months(value: datetime, months: int) -> datetime:
    total_months = (value.year * 12 + (value.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    return value.replace(year=year, month=month)


def upgrade() -> None:
    """Upgrade schema."""

    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_user WHERE usename = current_user AND usesuper = true) THEN
                CREATE EXTENSION IF NOT EXISTS vector;
            ELSE
                IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
                    RAISE EXCEPTION 'Extension "vector" is required before running feed-ml init schema as user %.', current_user;
                END IF;
            END IF;
        END $$;
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_ingested_events (
            source_subject VARCHAR(255) NOT NULL,
            source_event_id VARCHAR(255) NOT NULL,
            source_event_type VARCHAR(255) NOT NULL,
            occurred_at TIMESTAMPTZ NOT NULL,
            received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            payload_hash VARCHAR(128) NOT NULL,
            PRIMARY KEY (source_subject, source_event_id)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_user_item_events (
            event_row_id UUID NOT NULL,
            occurred_at TIMESTAMPTZ NOT NULL,
            received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            source_subject VARCHAR(255) NOT NULL,
            source_event_id VARCHAR(255) NOT NULL,
            source_event_type VARCHAR(255) NOT NULL,
            user_id VARCHAR(64),
            actor_id VARCHAR(64),
            creator_id VARCHAR(64),
            content_id VARCHAR(64),
            gig_id VARCHAR(64),
            session_id VARCHAR(128),
            view_id VARCHAR(64),
            action_label VARCHAR(128) NOT NULL,
            action_value DOUBLE PRECISION,
            unresolved_reason VARCHAR(128),
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            PRIMARY KEY (event_row_id, occurred_at)
        ) PARTITION BY RANGE (occurred_at)
        """
    )

    current_month = _month_floor(datetime.now(tz=UTC))
    for month_offset in range(-3, 2):
        start = _add_months(current_month, month_offset)
        end = _add_months(start, 1)
        partition_name = f"ml_user_item_events_{start:%Y_%m}"
        op.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {partition_name}
            PARTITION OF ml_user_item_events
            FOR VALUES FROM ('{start.isoformat()}') TO ('{end.isoformat()}')
            """
        )

    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_item_events_user_occurred
            ON ml_user_item_events(user_id, occurred_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_item_events_content_occurred
            ON ml_user_item_events(content_id, occurred_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_item_events_gig_occurred
            ON ml_user_item_events(gig_id, occurred_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_item_events_action_occurred
            ON ml_user_item_events(action_label, occurred_at DESC)
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_item_features (
            content_id VARCHAR(64) PRIMARY KEY,
            creator_id VARCHAR(64),
            content_type VARCHAR(32),
            state VARCHAR(32),
            visibility VARCHAR(32),
            caption TEXT NOT NULL DEFAULT '',
            hashtags TEXT[] NOT NULL DEFAULT '{}'::TEXT[],
            mentions TEXT[] NOT NULL DEFAULT '{}'::TEXT[],
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION,
            place_name TEXT,
            place_id TEXT,
            location_name TEXT,
            gig_id VARCHAR(64) UNIQUE,
            gig_title TEXT,
            gig_type VARCHAR(32),
            gig_status VARCHAR(32),
            gig_currency VARCHAR(16),
            gig_estimated_price NUMERIC(18, 2),
            gig_accepted_price NUMERIC(18, 2),
            gig_quote_count INTEGER NOT NULL DEFAULT 0,
            gig_urgency VARCHAR(32),
            hero_media_asset_id VARCHAR(64),
            hls_url TEXT,
            thumbnail_url TEXT,
            is_rankable BOOLEAN NOT NULL DEFAULT FALSE,
            published_at TIMESTAMPTZ,
            archived_at TIMESTAMPTZ,
            tombstoned_at TIMESTAMPTZ,
            embedding vector(384),
            total_view_count INTEGER NOT NULL DEFAULT 0,
            total_like_count INTEGER NOT NULL DEFAULT 0,
            total_comment_count INTEGER NOT NULL DEFAULT 0,
            total_share_count INTEGER NOT NULL DEFAULT 0,
            total_bookmark_count INTEGER NOT NULL DEFAULT 0,
            total_quote_count INTEGER NOT NULL DEFAULT 0,
            total_hire_count INTEGER NOT NULL DEFAULT 0,
            total_view_completion_count INTEGER NOT NULL DEFAULT 0,
            total_gig_completion_count INTEGER NOT NULL DEFAULT 0,
            total_skip_count INTEGER NOT NULL DEFAULT 0,
            total_replay_count INTEGER NOT NULL DEFAULT 0,
            total_loop_count INTEGER NOT NULL DEFAULT 0,
            quality_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            conversion_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_item_features_rankable_updated
            ON ml_item_features(is_rankable, updated_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_item_features_creator
            ON ml_item_features(creator_id, updated_at DESC)
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_item_features_hashtags
            ON ml_item_features USING GIN (hashtags)
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_user_profiles (
            user_id VARCHAR(64) PRIMARY KEY,
            creator_affinities JSONB NOT NULL DEFAULT '{}'::jsonb,
            hashtag_affinities JSONB NOT NULL DEFAULT '{}'::jsonb,
            gig_type_affinities JSONB NOT NULL DEFAULT '{}'::jsonb,
            local_preference_hints JSONB NOT NULL DEFAULT '{}'::jsonb,
            total_views INTEGER NOT NULL DEFAULT 0,
            total_completions INTEGER NOT NULL DEFAULT 0,
            total_likes INTEGER NOT NULL DEFAULT 0,
            total_comments INTEGER NOT NULL DEFAULT 0,
            total_shares INTEGER NOT NULL DEFAULT 0,
            total_bookmarks INTEGER NOT NULL DEFAULT 0,
            total_skips INTEGER NOT NULL DEFAULT 0,
            total_quotes INTEGER NOT NULL DEFAULT 0,
            total_hires INTEGER NOT NULL DEFAULT 0,
            total_gig_completions INTEGER NOT NULL DEFAULT 0,
            avg_watch_time_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            completion_tendency DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            share_tendency DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            bookmark_tendency DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            conversion_tendency DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            embedding vector(384),
            last_active_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_profiles_last_active
            ON ml_user_profiles(last_active_at DESC);
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_user_profiles_embedding_hnsw
            ON ml_user_profiles USING hnsw (embedding vector_cosine_ops)
            WHERE embedding IS NOT NULL
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_candidate_stats (
            content_id VARCHAR(64) NOT NULL,
            stats_window VARCHAR(8) NOT NULL,
            view_count INTEGER NOT NULL DEFAULT 0,
            completion_count INTEGER NOT NULL DEFAULT 0,
            skip_count INTEGER NOT NULL DEFAULT 0,
            replay_count INTEGER NOT NULL DEFAULT 0,
            share_count INTEGER NOT NULL DEFAULT 0,
            bookmark_count INTEGER NOT NULL DEFAULT 0,
            like_count INTEGER NOT NULL DEFAULT 0,
            comment_count INTEGER NOT NULL DEFAULT 0,
            quote_count INTEGER NOT NULL DEFAULT 0,
            hire_count INTEGER NOT NULL DEFAULT 0,
            completion_conversion_count INTEGER NOT NULL DEFAULT 0,
            engagement_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            quality_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            conversion_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            window_start TIMESTAMPTZ,
            window_end TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (content_id, stats_window)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_follow_edges (
            follower_id VARCHAR(64) NOT NULL,
            following_id VARCHAR(64) NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            deleted_at TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (follower_id, following_id)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_follow_edges_active
            ON ml_follow_edges(follower_id, is_active, following_id);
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
            ON ml_gig_content_map(content_id);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_embedding_jobs (
            id UUID PRIMARY KEY,
            job_type VARCHAR(16) NOT NULL,
            content_id VARCHAR(64),
            user_id VARCHAR(64),
            status VARCHAR(16) NOT NULL DEFAULT 'pending',
            payload JSONB NOT NULL DEFAULT '{}'::jsonb,
            available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            leased_at TIMESTAMPTZ,
            lease_owner VARCHAR(128),
            attempt_count INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_ml_embedding_jobs_status_available
            ON ml_embedding_jobs(status, available_at ASC, created_at ASC);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_reconcile_state (
            job_name VARCHAR(128) PRIMARY KEY,
            watermark JSONB NOT NULL DEFAULT '{}'::jsonb,
            last_started_at TIMESTAMPTZ,
            last_success_at TIMESTAMPTZ,
            last_error TEXT,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )


def downgrade() -> None:
    """Downgrade schema."""

    op.execute("DROP TABLE IF EXISTS ml_reconcile_state")
    op.execute("DROP TABLE IF EXISTS ml_embedding_jobs")
    op.execute("DROP TABLE IF EXISTS ml_gig_content_map")
    op.execute("DROP TABLE IF EXISTS ml_user_gig_type_affinity_index")
    op.execute("DROP TABLE IF EXISTS ml_user_hashtag_affinity_index")
    op.execute("DROP TABLE IF EXISTS ml_user_creator_affinity_index")
    op.execute("DROP TABLE IF EXISTS ml_follow_edges")
    op.execute("DROP TABLE IF EXISTS ml_candidate_stats")
    op.execute("DROP TABLE IF EXISTS ml_user_profiles")
    op.execute("DROP TABLE IF EXISTS ml_item_features")
    op.execute("DROP TABLE IF EXISTS ml_user_item_events CASCADE")
    op.execute("DROP TABLE IF EXISTS ml_ingested_events")

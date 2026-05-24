"""Database models for the Feed ML feature store."""

from __future__ import annotations

import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    Numeric,
    PrimaryKeyConstraint,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID

from app.config import settings
from app.database import Base


WINDOW_1D = "1d"
WINDOW_7D = "7d"
WINDOW_30D = "30d"
ROLLING_WINDOWS = (WINDOW_1D, WINDOW_7D, WINDOW_30D)


class MLIngestedEvent(Base):
    """Deduplication ledger for ingested upstream events."""

    __tablename__ = "ml_ingested_events"

    source_subject = Column(String(255), primary_key=True)
    source_event_id = Column(String(255), primary_key=True)
    source_event_type = Column(String(255), nullable=False)
    occurred_at = Column(DateTime(timezone=True), nullable=False)
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    payload_hash = Column(String(128), nullable=False)


class MLUserItemEvent(Base):
    """Normalized append-only event log for ML feature updates."""

    __tablename__ = "ml_user_item_events"
    __table_args__ = (
        PrimaryKeyConstraint("event_row_id", "occurred_at", name="pk_ml_user_item_events"),
    )

    event_row_id = Column(PGUUID(as_uuid=True), nullable=False, default=uuid.uuid4)
    occurred_at = Column(DateTime(timezone=True), nullable=False)
    received_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    source_subject = Column(String(255), nullable=False)
    source_event_id = Column(String(255), nullable=False)
    source_event_type = Column(String(255), nullable=False)
    user_id = Column(String(64), nullable=True)
    actor_id = Column(String(64), nullable=True)
    creator_id = Column(String(64), nullable=True)
    content_id = Column(String(64), nullable=True)
    gig_id = Column(String(64), nullable=True)
    session_id = Column(String(128), nullable=True)
    view_id = Column(String(64), nullable=True)
    action_label = Column(String(128), nullable=False)
    action_value = Column(Float, nullable=True)
    unresolved_reason = Column(String(128), nullable=True)
    event_metadata = Column("metadata", JSONB, nullable=False, default=dict)


class MLItemFeature(Base):
    """Current feature snapshot for one content item."""

    __tablename__ = "ml_item_features"

    content_id = Column(String(64), primary_key=True)
    creator_id = Column(String(64), nullable=True)
    content_type = Column(String(32), nullable=True)
    state = Column(String(32), nullable=True)
    visibility = Column(String(32), nullable=True)
    caption = Column(Text, nullable=False, default="")
    hashtags = Column(ARRAY(Text), nullable=False, default=list)
    mentions = Column(ARRAY(Text), nullable=False, default=list)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    place_name = Column(Text, nullable=True)
    place_id = Column(Text, nullable=True)
    location_name = Column(Text, nullable=True)
    gig_id = Column(String(64), nullable=True, unique=True)
    gig_title = Column(Text, nullable=True)
    gig_type = Column(String(32), nullable=True)
    gig_status = Column(String(32), nullable=True)
    gig_currency = Column(String(16), nullable=True)
    gig_estimated_price = Column(Numeric(18, 2), nullable=True)
    gig_accepted_price = Column(Numeric(18, 2), nullable=True)
    gig_quote_count = Column(Integer, nullable=False, default=0)
    gig_urgency = Column(String(32), nullable=True)
    hero_media_asset_id = Column(String(64), nullable=True)
    hls_url = Column(Text, nullable=True)
    thumbnail_url = Column(Text, nullable=True)
    is_rankable = Column(Boolean, nullable=False, default=False)
    published_at = Column(DateTime(timezone=True), nullable=True)
    archived_at = Column(DateTime(timezone=True), nullable=True)
    tombstoned_at = Column(DateTime(timezone=True), nullable=True)
    embedding = Column(Vector(settings.embedding_dimensions), nullable=True)
    total_view_count = Column(Integer, nullable=False, default=0)
    total_like_count = Column(Integer, nullable=False, default=0)
    total_comment_count = Column(Integer, nullable=False, default=0)
    total_share_count = Column(Integer, nullable=False, default=0)
    total_bookmark_count = Column(Integer, nullable=False, default=0)
    total_quote_count = Column(Integer, nullable=False, default=0)
    total_hire_count = Column(Integer, nullable=False, default=0)
    total_view_completion_count = Column(Integer, nullable=False, default=0)
    total_gig_completion_count = Column(Integer, nullable=False, default=0)
    total_skip_count = Column(Integer, nullable=False, default=0)
    total_replay_count = Column(Integer, nullable=False, default=0)
    total_loop_count = Column(Integer, nullable=False, default=0)
    quality_score = Column(Float, nullable=False, default=0.0)
    conversion_score = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLUserProfile(Base):
    """Current per-user ML profile."""

    __tablename__ = "ml_user_profiles"

    user_id = Column(String(64), primary_key=True)
    creator_affinities = Column(JSONB, nullable=False, default=dict)
    hashtag_affinities = Column(JSONB, nullable=False, default=dict)
    gig_type_affinities = Column(JSONB, nullable=False, default=dict)
    local_preference_hints = Column(JSONB, nullable=False, default=dict)
    total_views = Column(Integer, nullable=False, default=0)
    total_completions = Column(Integer, nullable=False, default=0)
    total_likes = Column(Integer, nullable=False, default=0)
    total_comments = Column(Integer, nullable=False, default=0)
    total_shares = Column(Integer, nullable=False, default=0)
    total_bookmarks = Column(Integer, nullable=False, default=0)
    total_skips = Column(Integer, nullable=False, default=0)
    total_quotes = Column(Integer, nullable=False, default=0)
    total_hires = Column(Integer, nullable=False, default=0)
    total_gig_completions = Column(Integer, nullable=False, default=0)
    avg_watch_time_seconds = Column(Float, nullable=False, default=0.0)
    completion_tendency = Column(Float, nullable=False, default=0.0)
    share_tendency = Column(Float, nullable=False, default=0.0)
    bookmark_tendency = Column(Float, nullable=False, default=0.0)
    conversion_tendency = Column(Float, nullable=False, default=0.0)
    embedding = Column(Vector(settings.embedding_dimensions), nullable=True)
    last_active_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLUserCreatorAffinityIndex(Base):
    """Reverse index from creator affinity to interested users."""

    __tablename__ = "ml_user_creator_affinity_index"

    user_id = Column(String(64), primary_key=True)
    creator_id = Column(String(64), primary_key=True)
    affinity_score = Column(Float, nullable=False, default=0.0)
    last_active_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLUserHashtagAffinityIndex(Base):
    """Reverse index from hashtag affinity to interested users."""

    __tablename__ = "ml_user_hashtag_affinity_index"

    user_id = Column(String(64), primary_key=True)
    hashtag = Column(String(255), primary_key=True)
    affinity_score = Column(Float, nullable=False, default=0.0)
    last_active_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLUserGigTypeAffinityIndex(Base):
    """Reverse index from gig-type affinity to interested users."""

    __tablename__ = "ml_user_gig_type_affinity_index"

    user_id = Column(String(64), primary_key=True)
    gig_type = Column(String(64), primary_key=True)
    affinity_score = Column(Float, nullable=False, default=0.0)
    last_active_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLCandidateStat(Base):
    """Rolling stats for ranking candidate quality and conversion."""

    __tablename__ = "ml_candidate_stats"

    content_id = Column(String(64), primary_key=True)
    stats_window = Column(String(8), primary_key=True)
    view_count = Column(Integer, nullable=False, default=0)
    completion_count = Column(Integer, nullable=False, default=0)
    skip_count = Column(Integer, nullable=False, default=0)
    replay_count = Column(Integer, nullable=False, default=0)
    share_count = Column(Integer, nullable=False, default=0)
    bookmark_count = Column(Integer, nullable=False, default=0)
    like_count = Column(Integer, nullable=False, default=0)
    comment_count = Column(Integer, nullable=False, default=0)
    quote_count = Column(Integer, nullable=False, default=0)
    hire_count = Column(Integer, nullable=False, default=0)
    completion_conversion_count = Column(Integer, nullable=False, default=0)
    engagement_score = Column(Float, nullable=False, default=0.0)
    quality_score = Column(Float, nullable=False, default=0.0)
    conversion_score = Column(Float, nullable=False, default=0.0)
    window_start = Column(DateTime(timezone=True), nullable=True)
    window_end = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLConsumerDeadLetter(Base):
    """Consumer messages that exhausted retries and need operator replay."""

    __tablename__ = "ml_consumer_dead_letters"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    subject = Column(String(255), nullable=False)
    payload_hash = Column(String(128), nullable=False)
    payload = Column(LargeBinary, nullable=False)
    error_class = Column(String(128), nullable=False)
    error_message = Column(Text, nullable=False)
    attempts = Column(Integer, nullable=False, default=0)
    status = Column(String(16), nullable=False, default="pending")
    replay_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    last_replayed_at = Column(DateTime(timezone=True), nullable=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)


class MLFollowEdge(Base):
    """Active and historical follow graph edges."""

    __tablename__ = "ml_follow_edges"

    follower_id = Column(String(64), primary_key=True)
    following_id = Column(String(64), primary_key=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    deleted_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLGigContentMap(Base):
    """Durable mapping from gig ids to content ids plus gig actors/state."""

    __tablename__ = "ml_gig_content_map"

    gig_id = Column(String(64), primary_key=True)
    content_id = Column(String(64), nullable=True)
    creator_id = Column(String(64), nullable=True)
    client_id = Column(String(64), nullable=True)
    hired_user_id = Column(String(64), nullable=True)
    latest_status = Column(String(32), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    last_seen_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class MLEmbeddingJob(Base):
    """Work queue for async embedding computation."""

    __tablename__ = "ml_embedding_jobs"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_type = Column(String(16), nullable=False)
    content_id = Column(String(64), nullable=True)
    user_id = Column(String(64), nullable=True)
    status = Column(String(16), nullable=False, default="pending")
    payload = Column(JSONB, nullable=False, default=dict)
    available_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    leased_at = Column(DateTime(timezone=True), nullable=True)
    lease_owner = Column(String(128), nullable=True)
    attempt_count = Column(Integer, nullable=False, default=0)
    last_error = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class MLReconcileState(Base):
    """Checkpoint state for background repair jobs."""

    __tablename__ = "ml_reconcile_state"

    job_name = Column(String(128), primary_key=True)
    watermark = Column(JSONB, nullable=False, default=dict)
    last_started_at = Column(DateTime(timezone=True), nullable=True)
    last_success_at = Column(DateTime(timezone=True), nullable=True)
    last_error = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

"""Configuration for the vihi-feed-ml service."""

from __future__ import annotations

from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Service
    service_name: str = "vihi-feed-ml"
    service_host: str = "0.0.0.0"
    service_port: int = 50051
    feed_ml_admin_port: int = 9090
    environment: str = "development"
    log_level: str = "INFO"
    enable_reflection: bool = True
    feed_ml_max_in_flight: int = 200
    feed_ml_dependency_check_interval_seconds: int = 10
    feed_ml_ready_stale_after_seconds: int = 45

    # Database
    db_host: str = "localhost"
    db_port: int = 5432
    db_user: str = "vihi"
    db_password: str = "vihi123"
    db_name: str = "vihi_feed_db"
    db_url_override: str = ""
    db_echo: bool = False
    db_pool_size: int = 10
    db_max_overflow: int = 20

    # Redis
    redis_mode: str = "standalone"
    redis_addr: str = "localhost:6379"
    redis_sentinel_addrs: str = ""
    redis_master_name: str = "mymaster"
    redis_password: str = ""
    redis_sentinel_password: str = ""
    redis_db: int = 1
    redis_key_prefix: str = "feed-ml-service"

    # NATS / JetStream
    nats_servers: str = "nats://localhost:4222"
    nats_auth_token: str = ""
    nats_durable_prefix: str = "feed-ml"
    nats_subject_interaction_events: str = "vihi.interaction.engagement.events.v1"
    nats_subject_content_events: str = "vihi.content.events.v1"
    nats_subject_gig_events: str = "vihi.gig.events.v1"
    nats_subject_user_events: str = "vihi.user.events.v1"
    nats_pull_wait_seconds: int = 5
    nats_ack_wait_seconds: int = 30
    nats_max_delivery_attempts: int = 5
    nats_retry_delay_seconds: int = 5
    enable_consumers: bool = True

    # Upstream internal service URLs
    content_service_url: str = "http://localhost:8080"
    gig_service_url: str = "http://localhost:8081"
    user_service_url: str = "http://localhost:8082"
    connect_timeout_ms: int = 4000

    # Recommendation settings
    candidate_pool_size: int = 500
    final_recommendations: int = 50
    model_version: str = "phase7-v1"
    notification_active_user_cutoff_days: int = 30
    notification_following_candidate_limit: int = 500
    notification_interest_candidate_limit: int = 250
    notification_gig_nearby_candidate_limit: int = 1000
    notification_following_send_threshold: float = 0.55
    notification_interest_send_threshold: float = 0.70
    # Gig-nearby is an aggressive geo lane: nearby candidates are caller-supplied
    # and already radius-filtered, so do not drop them on score.
    notification_gig_nearby_send_threshold: float = 0.0
    # Floor score for opted-in followers that have no ML profile yet (cold start),
    # so new-post notifications still reach them. The following lane bypasses the
    # send threshold entirely (followers explicitly subscribed to the creator).
    notification_following_fallback_score: float = 0.50
    reverse_affinity_index_limit: int = 128

    # Scoring weights
    location_weight: float = 0.25
    similarity_weight: float = 0.25
    collaborative_weight: float = 0.20
    engagement_weight: float = 0.15
    freshness_weight: float = 0.10
    creator_affinity_weight: float = 0.05

    # Location scoring thresholds (km)
    location_near_km: float = 50.0
    location_regional_km: float = 200.0
    location_country_km: float = 1000.0

    # Consumer batch sizes
    interaction_consumer_batch_size: int = 50
    content_consumer_batch_size: int = 20
    gig_consumer_batch_size: int = 20
    user_consumer_batch_size: int = 20
    embedding_job_batch_size: int = 32

    # Background jobs
    enable_background_jobs: bool = True
    enable_embedding_worker: bool = True
    reconcile_pending_gig_mappings_interval_seconds: int = 600
    recompute_candidate_stats_interval_seconds: int = 3600
    incremental_bootstrap_interval_seconds: int = 1800
    integrity_sweep_interval_seconds: int = 86400
    metrics_refresh_interval_seconds: int = 30

    # Bootstrap / reconcile upstream read-only URLs
    bootstrap_content_db_url: str = ""
    bootstrap_gig_db_url: str = ""
    bootstrap_user_db_url: str = ""
    bootstrap_interaction_db_url: str = ""

    # Bootstrap windows
    bootstrap_recent_interactions_days: int = 90
    recompute_candidate_stats_days: int = 30
    incremental_bootstrap_lookback_hours: int = 2

    # Embeddings
    embedding_dimensions: int = 384
    embedding_hashing_features: int = 4096
    embedding_min_batch_for_svd: int = 4

    # Affinity weights
    affinity_weight_view_completed: float = 2.0
    affinity_weight_like_added: float = 3.0
    affinity_weight_comment_created: float = 4.0
    affinity_weight_share_created: float = 5.0
    affinity_weight_bookmark_added: float = 4.0
    affinity_weight_behavior_profile_tap: float = 2.0
    affinity_weight_behavior_hashtag_tap: float = 1.0
    affinity_weight_behavior_replay: float = 3.0
    affinity_weight_behavior_loop: float = 2.0
    affinity_weight_behavior_skip: float = -4.0
    affinity_weight_gig_quote_placed: float = 8.0
    affinity_weight_gig_quote_accepted: float = 12.0
    affinity_weight_gig_hired: float = 18.0
    affinity_weight_gig_completed: float = 24.0
    affinity_decay: float = 0.995

    # Derived score caps
    max_engagement_rate: float = 0.20
    max_conversion_rate: float = 0.10
    max_similarity_score: float = 1.0

    @property
    def database_url(self) -> str:
        if self.db_url_override:
            return self.db_url_override
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def async_database_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+asyncpg://")

    @property
    def nats_server_list(self) -> List[str]:
        return [value.strip() for value in self.nats_servers.split(",") if value.strip()]

    @property
    def all_event_subjects(self) -> List[str]:
        return [
            self.nats_subject_interaction_events,
            self.nats_subject_content_events,
            self.nats_subject_gig_events,
            self.nats_subject_user_events,
        ]

    @property
    def embedding_job_key_prefix(self) -> str:
        return f"{self.redis_key_prefix}:embedding-jobs"

settings = Settings()

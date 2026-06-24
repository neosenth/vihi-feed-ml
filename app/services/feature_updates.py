"""Incremental feature updaters for the Feed ML service."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Dict, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.clients.content_client import ContentClient
from app.config import Settings
from app.domain import NormalizedEvent
from app.model_defaults import (
    coalesce_float,
    coalesce_int,
    normalize_item_feature_defaults,
    normalize_user_profile_defaults,
)
from app.models import MLItemFeature, MLUserProfile
from app.observability import record_dependency_check
from app.repositories.feature_store import FeatureStoreRepository
from app.services.embedding import EmbeddingProvider
from app.services.normalizer import NormalizedEnvelope

logger = logging.getLogger(__name__)


class FeatureUpdateService:
    """Applies normalized events to the ML feature store."""

    def __init__(
        self,
        settings: Settings,
        repository: FeatureStoreRepository,
        content_client: ContentClient,
        embedding_provider: EmbeddingProvider,
    ):
        self.settings = settings
        self.repository = repository
        self.content_client = content_client
        self.embedding_provider = embedding_provider
        self.affinity_weights = {
            "view_completed": settings.affinity_weight_view_completed,
            "like_added": settings.affinity_weight_like_added,
            "comment_created": settings.affinity_weight_comment_created,
            "share_created": settings.affinity_weight_share_created,
            "bookmark_added": settings.affinity_weight_bookmark_added,
            "behavior_profile_tap": settings.affinity_weight_behavior_profile_tap,
            "behavior_hashtag_tap": settings.affinity_weight_behavior_hashtag_tap,
            "behavior_replay": settings.affinity_weight_behavior_replay,
            "behavior_loop": settings.affinity_weight_behavior_loop,
            "behavior_skip": settings.affinity_weight_behavior_skip,
        }

    async def enrich_envelope(self, envelope: NormalizedEnvelope) -> NormalizedEnvelope:
        """Fill content snapshot gaps before applying the event."""

        event = envelope.event
        if event.content_id and envelope.content_snapshot is None:
            hydrated = await self._fetch_content_snapshots([event.content_id])
            if hydrated is not None:
                envelope.content_snapshot = hydrated.get(event.content_id)
        elif envelope.content_snapshot and event.content_id and self._content_snapshot_needs_hydration(envelope.content_snapshot):
            hydrated = await self._fetch_content_snapshots([event.content_id])
            if hydrated is not None and hydrated.get(event.content_id):
                envelope.content_snapshot = hydrated[event.content_id]

        return envelope

    async def apply_envelope(
        self,
        session: AsyncSession,
        envelope: NormalizedEnvelope,
        raw_payload_hash: str,
    ) -> bool:
        """Apply one normalized envelope transactionally."""

        event = envelope.event
        is_new = await self.repository.append_normalized_event(session, event, raw_payload_hash)
        if not is_new:
            return False

        if envelope.content_snapshot and envelope.content_snapshot.content_id:
            item = await self.repository.upsert_content_snapshot(session, envelope.content_snapshot)
            await self.repository.enqueue_embedding_job(
                session,
                job_type="item",
                content_id=item.content_id,
                payload={"reason": "content_snapshot"},
            )

        if event.action_label in {"follow_created", "follow_removed"} and event.user_id and event.creator_id:
            await self.repository.upsert_follow_edge(
                session,
                follower_id=event.user_id,
                following_id=event.creator_id,
                is_active=event.action_label == "follow_created",
                occurred_at=event.occurred_at,
            )

        item = await self._apply_item_updates(session, event)
        profile = await self._apply_profile_updates(session, event, item)
        if profile is not None:
            if self._should_refresh_reverse_affinity_indexes(event, item):
                await self.repository.sync_reverse_affinity_indexes(
                    session,
                    profile,
                    limit_per_index=self.settings.reverse_affinity_index_limit,
                )
            else:
                await self.repository.touch_reverse_affinity_activity(
                    session,
                    user_id=profile.user_id,
                    last_active_at=profile.last_active_at,
                )

        if profile and self._should_refresh_user_embedding(event.action_label):
            await self.repository.enqueue_embedding_job(
                session,
                job_type="user",
                user_id=profile.user_id,
                payload={"reason": event.action_label},
            )

        return True

    async def _fetch_content_snapshots(self, content_ids: list[str]) -> Optional[Dict[str, object]]:
        try:
            snapshots = await self.content_client.batch_get_contents_by_ids(content_ids)
            record_dependency_check("content_service", True)
            return snapshots
        except Exception as exc:
            self._log_optional_enrichment_failure("content_service", exc)
            return None

    def _content_snapshot_needs_hydration(self, snapshot) -> bool:
        return not snapshot.hashtags and not snapshot.mentions and snapshot.latitude is None

    def _log_optional_enrichment_failure(self, dependency: str, exc: BaseException) -> None:
        record_dependency_check(dependency, False)
        logger.warning(
            "Optional feed-ml enrichment failed dependency=%s error_class=%s error=%s",
            dependency,
            exc.__class__.__name__,
            exc,
        )

    async def _apply_item_updates(self, session: AsyncSession, event: NormalizedEvent) -> Optional[MLItemFeature]:
        if not event.content_id:
            return None
        row = await session.get(MLItemFeature, event.content_id)
        if row is None:
            return None
        normalize_item_feature_defaults(row)

        item_deltas = self._item_counter_deltas(event)
        for field_name, delta in item_deltas.items():
            current = getattr(row, field_name, 0) or 0
            setattr(row, field_name, max(0, current + delta))

        candidate_deltas = self._candidate_stat_deltas(event)
        if candidate_deltas:
            await self.repository.increment_candidate_stats(session, event.content_id, candidate_deltas)

        self._recompute_item_scores(row)
        return row

    async def _apply_profile_updates(
        self,
        session: AsyncSession,
        event: NormalizedEvent,
        item: Optional[MLItemFeature],
    ) -> Optional[MLUserProfile]:
        if not event.user_id:
            return None
        profile = await self.repository.get_or_create_user_profile(session, event.user_id)
        normalize_user_profile_defaults(profile)
        profile.last_active_at = event.occurred_at

        self._apply_profile_total_updates(profile, event)
        self._apply_profile_affinity_updates(profile, item, event)
        self._recompute_profile_tendencies(profile)
        return profile

    async def apply_resolved_event_context(
        self,
        session: AsyncSession,
        event: NormalizedEvent,
        *,
        skip_profile_totals: bool = True,
    ) -> None:
        """Apply item and affinity-only updates once a pending event resolves to content."""

        item = await self._apply_item_updates(session, event)
        if not event.user_id:
            return
        profile = await self.repository.get_or_create_user_profile(session, event.user_id)
        if not skip_profile_totals:
            self._apply_profile_total_updates(profile, event)
        self._apply_profile_affinity_updates(profile, item, event)
        self._recompute_profile_tendencies(profile)
        if self._should_refresh_reverse_affinity_indexes(event, item):
            await self.repository.sync_reverse_affinity_indexes(
                session,
                profile,
                limit_per_index=self.settings.reverse_affinity_index_limit,
            )
        else:
            await self.repository.touch_reverse_affinity_activity(
                session,
                user_id=profile.user_id,
                last_active_at=profile.last_active_at,
            )

    def _apply_profile_total_updates(self, profile: MLUserProfile, event: NormalizedEvent) -> None:
        normalize_user_profile_defaults(profile)
        if event.action_label == "view_counted":
            profile.total_views += 1
        elif event.action_label == "view_completed":
            profile.total_completions += 1
            watch_time_ms = float(event.metadata.get("watch_time_ms", "0") or 0)
            if watch_time_ms > 0:
                total_seconds = profile.avg_watch_time_seconds * max(profile.total_completions - 1, 0)
                profile.avg_watch_time_seconds = (total_seconds + watch_time_ms / 1000.0) / max(profile.total_completions, 1)
        elif event.action_label == "like_added":
            profile.total_likes += 1
        elif event.action_label == "comment_created":
            profile.total_comments += 1
        elif event.action_label == "share_created":
            profile.total_shares += 1
        elif event.action_label == "bookmark_added":
            profile.total_bookmarks += 1
        elif event.action_label == "behavior_skip":
            profile.total_skips += 1

    def _apply_profile_affinity_updates(
        self,
        profile: MLUserProfile,
        item: Optional[MLItemFeature],
        event: NormalizedEvent,
    ) -> None:
        normalize_user_profile_defaults(profile)
        if item is not None:
            normalize_item_feature_defaults(item)
        weight = self.affinity_weights.get(event.action_label)
        if weight is not None and item is not None:
            profile.creator_affinities = self._adjust_affinity_map(profile.creator_affinities, item.creator_id, weight)
            for tag in item.hashtags or []:
                profile.hashtag_affinities = self._adjust_affinity_map(profile.hashtag_affinities, tag, weight)
            if item.latitude is not None and item.longitude is not None:
                profile.local_preference_hints = self._adjust_affinity_map(
                    profile.local_preference_hints,
                    "local_positive_events",
                    max(weight, 0.0),
                )

    def _recompute_profile_tendencies(self, profile: MLUserProfile) -> None:
        normalize_user_profile_defaults(profile)
        total_views = max(coalesce_int(profile.total_views), 1)
        profile.completion_tendency = coalesce_int(profile.total_completions) / total_views
        profile.share_tendency = coalesce_int(profile.total_shares) / total_views
        profile.bookmark_tendency = coalesce_int(profile.total_bookmarks) / total_views
        profile.conversion_tendency = (
            coalesce_int(profile.total_quotes)
            + coalesce_int(profile.total_hires)
        ) / total_views

    def _item_counter_deltas(self, event: NormalizedEvent) -> Dict[str, int]:
        mapping = {
            "view_counted": {"total_view_count": 1},
            "view_completed": {"total_view_completion_count": 1},
            "like_added": {"total_like_count": 1},
            "like_removed": {"total_like_count": -1},
            "comment_created": {"total_comment_count": 1},
            "comment_deleted": {"total_comment_count": -1},
            "share_created": {"total_share_count": 1},
            "bookmark_added": {"total_bookmark_count": 1},
            "bookmark_removed": {"total_bookmark_count": -1},
            "behavior_skip": {"total_skip_count": 1},
            "behavior_replay": {"total_replay_count": 1},
            "behavior_loop": {"total_loop_count": 1},
        }
        return mapping.get(event.action_label, {})

    def _should_refresh_reverse_affinity_indexes(
        self,
        event: NormalizedEvent,
        item: Optional[MLItemFeature],
    ) -> bool:
        return item is not None and self.affinity_weights.get(event.action_label) is not None

    def _candidate_stat_deltas(self, event: NormalizedEvent) -> Dict[str, int]:
        mapping = {
            "view_counted": {"view_count": 1},
            "view_completed": {"completion_count": 1},
            "behavior_skip": {"skip_count": 1},
            "behavior_replay": {"replay_count": 1},
            "share_created": {"share_count": 1},
            "bookmark_added": {"bookmark_count": 1},
            "like_added": {"like_count": 1},
            "like_removed": {"like_count": -1},
            "comment_created": {"comment_count": 1},
            "comment_deleted": {"comment_count": -1},
        }
        return mapping.get(event.action_label, {})

    def _recompute_item_scores(self, item: MLItemFeature) -> None:
        normalize_item_feature_defaults(item)
        views = coalesce_int(item.total_view_count)
        view_completions = coalesce_int(item.total_view_completion_count)
        likes = coalesce_int(item.total_like_count)
        comments = coalesce_int(item.total_comment_count)
        shares = coalesce_int(item.total_share_count)
        bookmarks = coalesce_int(item.total_bookmark_count)
        quotes = coalesce_int(item.total_quote_count)
        hires = coalesce_int(item.total_hire_count)

        if views <= 0:
            item.quality_score = 0.0
            item.conversion_score = 0.0
            return

        engagement_rate = (likes + comments * 2 + shares * 3 + bookmarks * 2) / views
        completion_rate = view_completions / views
        conversion_rate = (quotes + hires * 3) / views
        normalized_engagement = min(engagement_rate / self.settings.max_engagement_rate, 1.0)
        normalized_conversion = min(conversion_rate / self.settings.max_conversion_rate, 1.0)

        item.quality_score = max(0.0, min(1.0, normalized_engagement * 0.7 + completion_rate * 0.3))
        item.conversion_score = max(0.0, min(1.0, normalized_conversion))

    def _adjust_affinity_map(self, values: Optional[Dict], key: Optional[str], delta: float) -> Dict:
        if not key:
            return dict(values or {})
        current = dict(values or {})
        existing = coalesce_float(current.get(key, 0.0))
        current[key] = round(existing * self.settings.affinity_decay + delta, 6)
        return current

    def _should_refresh_user_embedding(self, action_label: str) -> bool:
        return action_label in {
            "view_completed",
            "like_added",
            "bookmark_added",
            "share_created",
        }

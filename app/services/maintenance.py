"""Bootstrap, reconcile, and rebuild jobs for the ML feature store."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, Iterator, Mapping, Sequence

from sqlalchemy import delete, select, text

from app.clients.content_client import ContentClient
from app.config import Settings
from app.database import create_readonly_engine, session_scope
from app.domain import ContentSnapshot, NormalizedEvent
from app.models import MLCandidateStat, MLConsumerDeadLetter, MLItemFeature, MLUserItemEvent, MLUserProfile
from app.repositories.feature_store import FeatureStoreRepository, utc_now
from app.services.feature_updates import FeatureUpdateService
from app.services.normalizer import EventNormalizer, NormalizedEnvelope, payload_hash


logger = logging.getLogger(__name__)


WINDOW_DAYS = {"1d": 1, "7d": 7, "30d": 30}


class FeatureMaintenanceService:
    """Offline and periodic maintenance flows for the feature store."""

    def __init__(
        self,
        settings: Settings,
        repository: FeatureStoreRepository,
        content_client: ContentClient,
        feature_updates: FeatureUpdateService,
    ):
        self.settings = settings
        self.repository = repository
        self.content_client = content_client
        self.feature_updates = feature_updates
        self.normalizer = EventNormalizer()

    async def bootstrap_content_catalog(self) -> None:
        job_name = "bootstrap-content-catalog"
        if not self.settings.bootstrap_content_db_url:
            logger.info("%s skipped: bootstrap_content_db_url not configured", job_name)
            return
        await self.repository.save_reconcile_state(job_name, mark_started=True)
        try:
            batch: list[Mapping[str, Any]] = []
            for row in self._stream_rows(
                self.settings.bootstrap_content_db_url,
                text(
                    """
                    SELECT
                        content_id,
                        creator_id,
                        content_type,
                        state,
                        visibility,
                        caption,
                        hashtags,
                        mentions,
                        location_lat,
                        location_lng,
                        place_name,
                        place_id,
                        location_name,
                        hero_media_asset_id,
                        hls_url,
                        thumbnail_url,
                        created_at,
                        updated_at,
                        archived_at,
                        tombstoned_at
                    FROM contents
                    ORDER BY updated_at ASC
                    """
                ),
            ):
                batch.append(row)
                if len(batch) < 200:
                    continue
                await self._apply_content_batch(batch)
                batch = []
            if batch:
                await self._apply_content_batch(batch)
            await self.repository.save_reconcile_state(
                job_name,
                watermark={"completed_at": utc_now().isoformat()},
                mark_success=True,
            )
        except Exception as exc:
            logger.exception("bootstrap content catalog failed")
            await self.repository.save_reconcile_state(job_name, last_error=str(exc))
            raise

    async def _apply_content_batch(self, batch: Sequence[Mapping[str, Any]]) -> None:
        async with session_scope() as session:
            for row in batch:
                snapshot = self._content_snapshot_from_row(row)
                item = await self.repository.upsert_content_snapshot(session, snapshot)
                await self.repository.enqueue_embedding_job(
                    session,
                    job_type="item",
                    content_id=item.content_id,
                    payload={"reason": "bootstrap_content_catalog"},
                )

    async def bootstrap_follow_graph(self) -> None:
        job_name = "bootstrap-follow-graph"
        if not self.settings.bootstrap_user_db_url:
            logger.info("%s skipped: bootstrap_user_db_url not configured", job_name)
            return
        await self.repository.save_reconcile_state(job_name, mark_started=True)
        try:
            rows = self._stream_rows(
                self.settings.bootstrap_user_db_url,
                text("SELECT follower_id, following_id, created_at FROM follows ORDER BY created_at ASC"),
            )
            async with session_scope() as session:
                for row in rows:
                    await self.repository.upsert_follow_edge(
                        session,
                        follower_id=str(row["follower_id"]),
                        following_id=str(row["following_id"]),
                        is_active=True,
                        occurred_at=_ensure_datetime(row["created_at"]),
                    )
            await self.repository.save_reconcile_state(
                job_name,
                watermark={"completed_at": utc_now().isoformat()},
                mark_success=True,
            )
        except Exception as exc:
            logger.exception("bootstrap follow graph failed")
            await self.repository.save_reconcile_state(job_name, last_error=str(exc))
            raise

    async def bootstrap_recent_interactions(
        self,
        *,
        lookback_hours: int | None = None,
        lookback_days: int | None = None,
    ) -> None:
        job_name = "bootstrap-recent-interactions"
        if not self.settings.bootstrap_interaction_db_url:
            logger.info("%s skipped: bootstrap_interaction_db_url not configured", job_name)
            return

        await self.repository.save_reconcile_state(job_name, mark_started=True)
        try:
            if lookback_hours is not None:
                since = utc_now() - timedelta(hours=lookback_hours)
            else:
                since = utc_now() - timedelta(days=lookback_days or self.settings.bootstrap_recent_interactions_days)

            for event in self._iter_interaction_events(since):
                await self._apply_bootstrap_event(event)

            await self.repository.save_reconcile_state(
                job_name,
                watermark={"since": since.isoformat(), "completed_at": utc_now().isoformat()},
                mark_success=True,
            )
        except Exception as exc:
            logger.exception("bootstrap recent interactions failed")
            await self.repository.save_reconcile_state(job_name, last_error=str(exc))
            raise

    async def recompute_candidate_stats(self, *, days: int | None = None) -> None:
        job_name = "recompute-candidate-stats"
        await self.repository.save_reconcile_state(job_name, mark_started=True)
        try:
            async with session_scope() as session:
                await session.execute(delete(MLCandidateStat))
                now = utc_now()
                for window, window_days in WINDOW_DAYS.items():
                    if days is not None and window_days > days:
                        continue
                    since = now - timedelta(days=window_days)
                    result = await session.execute(
                        text(
                            """
                            SELECT
                                content_id,
                                COUNT(*) FILTER (WHERE action_label = 'view_counted') AS view_count,
                                COUNT(*) FILTER (WHERE action_label = 'view_completed') AS completion_count,
                                COUNT(*) FILTER (WHERE action_label = 'behavior_skip') AS skip_count,
                                COUNT(*) FILTER (WHERE action_label = 'behavior_replay') AS replay_count,
                                COUNT(*) FILTER (WHERE action_label = 'share_created') AS share_count,
                                COUNT(*) FILTER (WHERE action_label = 'bookmark_added') AS bookmark_count,
                                COUNT(*) FILTER (WHERE action_label = 'like_added') AS like_count,
                                COUNT(*) FILTER (WHERE action_label = 'comment_created') AS comment_count
                            FROM ml_user_item_events
                            WHERE content_id IS NOT NULL AND occurred_at >= :since
                            GROUP BY content_id
                            """
                        ),
                        {"since": since},
                    )
                    for row in result.mappings():
                        stat = await self.repository.upsert_candidate_stat(
                            session,
                            content_id=str(row["content_id"]),
                            window=window,
                            counts={
                                "view_count": int(row["view_count"] or 0),
                                "completion_count": int(row["completion_count"] or 0),
                                "skip_count": int(row["skip_count"] or 0),
                                "replay_count": int(row["replay_count"] or 0),
                                "share_count": int(row["share_count"] or 0),
                                "bookmark_count": int(row["bookmark_count"] or 0),
                                "like_count": int(row["like_count"] or 0),
                                "comment_count": int(row["comment_count"] or 0),
                            },
                            window_start=since,
                            window_end=now,
                        )
                        self._recompute_candidate_stat_scores(stat)
            await self.repository.save_reconcile_state(
                job_name,
                watermark={"days": days or self.settings.recompute_candidate_stats_days, "completed_at": utc_now().isoformat()},
                mark_success=True,
            )
        except Exception as exc:
            logger.exception("recompute candidate stats failed")
            await self.repository.save_reconcile_state(job_name, last_error=str(exc))
            raise

    async def rebuild_user_profile(self, user_id: str) -> None:
        async with session_scope() as session:
            profile = await self.repository.get_or_create_user_profile(session, user_id)
            self._reset_profile(profile)
            profile.embedding = None
            result = await session.execute(
                select(MLUserItemEvent).where(MLUserItemEvent.user_id == user_id).order_by(MLUserItemEvent.occurred_at.asc())
            )
            for row in result.scalars():
                event = _normalized_event_from_row(row)
                self.feature_updates._apply_profile_total_updates(profile, event)
                if row.content_id:
                    item = await session.get(MLItemFeature, row.content_id)
                    self.feature_updates._apply_profile_affinity_updates(profile, item, event)
                profile.last_active_at = row.occurred_at
            self.feature_updates._recompute_profile_tendencies(profile)
            await self.repository.enqueue_embedding_job(
                session,
                job_type="user",
                user_id=user_id,
                payload={"reason": "rebuild_user_profile"},
            )

    async def rebuild_item_features(self, content_id: str) -> None:
        snapshots = await self.content_client.batch_get_contents_by_ids([content_id])
        snapshot = snapshots.get(content_id)
        async with session_scope() as session:
            if snapshot:
                item = await self.repository.upsert_content_snapshot(session, snapshot)
            else:
                item = await session.get(MLItemFeature, content_id)
                if item is None:
                    return
            self._reset_item_counters(item)
            item.embedding = None
            result = await session.execute(
                select(MLUserItemEvent).where(MLUserItemEvent.content_id == content_id).order_by(MLUserItemEvent.occurred_at.asc())
            )
            for row in result.scalars():
                event = _normalized_event_from_row(row)
                await self.feature_updates._apply_item_updates(session, event)
            await self._rebuild_candidate_stats_for_content(session, content_id)
            await self.repository.enqueue_embedding_job(
                session,
                job_type="item",
                content_id=content_id,
                payload={"reason": "rebuild_item_features"},
            )

    async def ensure_item_ingested(self, content_id: str, creator_id: str = "") -> tuple[bool, bool]:
        """Ensure a content item exists as a rankable feature row before ranking.

        Returns (ingested_now, is_rankable). Self-hydrates from content-service on
        demand to remove the publish->ingest race for brand-new content (the
        notification consumer and feed-ml consume content.published independently,
        with no ordering guarantee).
        """
        content_id = (content_id or "").strip()
        if not content_id:
            return (False, False)
        existing = await self.repository.get_item_feature(content_id)
        if existing is not None and existing.is_rankable:
            return (False, True)
        snapshots = await self.content_client.batch_get_contents_by_ids([content_id])
        snapshot = snapshots.get(content_id)
        if not snapshot:
            return (False, bool(existing is not None and existing.is_rankable))
        async with session_scope() as session:
            item = await self.repository.upsert_content_snapshot(session, snapshot)
            is_rankable = bool(item.is_rankable)
        return (True, is_rankable)

    async def nightly_integrity_sweep(self) -> None:
        await self.bootstrap_recent_interactions(lookback_hours=self.settings.incremental_bootstrap_lookback_hours)
        await self.recompute_candidate_stats(days=7)

    async def replay_dead_letters(self, *, limit: int = 100, subject: str | None = None) -> dict[str, int]:
        """Replay pending consumer dead letters after a code or data fix."""

        async with session_scope() as session:
            rows = await self.repository.list_dead_letters(
                session,
                status="pending",
                limit=limit,
                subject=subject,
            )
            dead_letter_ids = [row.id for row in rows]

        resolved = 0
        failed = 0
        malformed = 0
        for dead_letter_id in dead_letter_ids:
            async with session_scope() as session:
                row = await session.get(MLConsumerDeadLetter, dead_letter_id, with_for_update=True)
                if row is None or row.status != "pending":
                    continue
                self.repository.mark_dead_letter_replaying(row)
                try:
                    envelope = self.normalizer.normalize(
                        subject=row.subject,
                        payload=row.payload,
                        published_at=None,
                    )
                    if envelope is None:
                        self.repository.mark_dead_letter_resolved(row)
                        malformed += 1
                        continue
                    enriched = await self.feature_updates.enrich_envelope(envelope)
                    await self.feature_updates.apply_envelope(
                        session,
                        enriched,
                        row.payload_hash,
                    )
                    self.repository.mark_dead_letter_resolved(row)
                    resolved += 1
                except (ValueError, UnicodeDecodeError) as exc:
                    logger.warning("Dropping malformed dead letter id=%s error=%s", row.id, exc)
                    self.repository.mark_dead_letter_resolved(row)
                    malformed += 1
                except Exception as exc:
                    logger.exception("Dead-letter replay failed id=%s", row.id)
                    self.repository.mark_dead_letter_failed(row, exc)
                    failed += 1
        return {"resolved": resolved, "failed": failed, "malformed": malformed}

    async def _apply_bootstrap_event(self, event: NormalizedEvent) -> None:
        async with session_scope() as session:
            envelope = await self.feature_updates.enrich_envelope(NormalizedEnvelope(event=event))
            await self.feature_updates.apply_envelope(
                session,
                envelope,
                payload_hash(str((event.source_subject, event.source_event_id)).encode("utf-8")),
            )

    def _iter_interaction_events(self, since: datetime) -> Iterator[NormalizedEvent]:
        query_params = {"since": since}

        for row in self._stream_rows(
            self.settings.bootstrap_interaction_db_url,
            text(
                """
                SELECT id, content_id, user_id, session_id, watch_time_ms, watch_percentage, replay_count, loop_count, exit_reason, started_at, completed_at
                FROM content_views
                WHERE started_at >= :since
                ORDER BY started_at ASC
                """
            ),
            query_params,
        ):
            base_id = str(row["id"])
            user_id = str(row["user_id"]) if row["user_id"] else None
            content_id = str(row["content_id"])
            session_id = str(row["session_id"])
            started_at = _ensure_datetime(row["started_at"])
            yield NormalizedEvent(
                source_subject="bootstrap.interaction.content_views",
                source_event_id=f"{base_id}:view_counted",
                source_event_type="bootstrap.view.counted",
                occurred_at=started_at,
                user_id=user_id,
                actor_id=user_id,
                creator_id=None,
                content_id=content_id,
                session_id=session_id,
                view_id=base_id,
                action_label="view_counted",
                action_value=1.0,
                metadata={},
            )
            if row["completed_at"]:
                completed_at = _ensure_datetime(row["completed_at"])
                yield NormalizedEvent(
                    source_subject="bootstrap.interaction.content_views",
                    source_event_id=f"{base_id}:view_completed",
                    source_event_type="bootstrap.view.completed",
                    occurred_at=completed_at,
                    user_id=user_id,
                    actor_id=user_id,
                    creator_id=None,
                    content_id=content_id,
                    session_id=session_id,
                    view_id=base_id,
                    action_label="view_completed",
                    action_value=float(row["watch_percentage"] or 0.0),
                    metadata={
                        "watch_time_ms": str(row["watch_time_ms"] or 0),
                        "watch_percentage": str(row["watch_percentage"] or 0.0),
                        "replay_count": str(row["replay_count"] or 0),
                        "loop_count": str(row["loop_count"] or 0),
                        "exit_reason": str(row["exit_reason"] or ""),
                    },
                )

        table_specs = [
            ("content_likes", "created_at", "like_added"),
            ("bookmarks", "created_at", "bookmark_added"),
            ("content_shares", "created_at", "share_created"),
        ]
        for table_name, timestamp_column, action_label in table_specs:
            for row in self._stream_rows(
                self.settings.bootstrap_interaction_db_url,
                text(
                    f"""
                    SELECT id, content_id, user_id, {timestamp_column} AS occurred_at
                    FROM {table_name}
                    WHERE {timestamp_column} >= :since
                    ORDER BY {timestamp_column} ASC
                    """
                ),
                query_params,
            ):
                user_id = str(row["user_id"]) if row["user_id"] else None
                yield NormalizedEvent(
                    source_subject=f"bootstrap.interaction.{table_name}",
                    source_event_id=str(row["id"]),
                    source_event_type=f"bootstrap.{table_name}",
                    occurred_at=_ensure_datetime(row["occurred_at"]),
                    user_id=user_id,
                    actor_id=user_id,
                    creator_id=None,
                    content_id=str(row["content_id"]),
                    session_id=None,
                    view_id=None,
                    action_label=action_label,
                    action_value=1.0,
                    metadata={},
                )

        for row in self._stream_rows(
            self.settings.bootstrap_interaction_db_url,
            text(
                """
                SELECT id, content_id, user_id, created_at, updated_at, is_deleted
                FROM comments
                WHERE created_at >= :since OR (is_deleted = TRUE AND updated_at >= :since)
                ORDER BY created_at ASC
                """
            ),
            query_params,
        ):
            user_id = str(row["user_id"]) if row["user_id"] else None
            yield NormalizedEvent(
                source_subject="bootstrap.interaction.comments",
                source_event_id=f"{row['id']}:created",
                source_event_type="bootstrap.comment.created",
                occurred_at=_ensure_datetime(row["created_at"]),
                user_id=user_id,
                actor_id=user_id,
                creator_id=None,
                content_id=str(row["content_id"]),
                session_id=None,
                view_id=None,
                action_label="comment_created",
                action_value=1.0,
                metadata={},
            )
            if row["is_deleted"]:
                yield NormalizedEvent(
                    source_subject="bootstrap.interaction.comments",
                    source_event_id=f"{row['id']}:deleted",
                    source_event_type="bootstrap.comment.deleted",
                    occurred_at=_ensure_datetime(row["updated_at"]),
                    user_id=user_id,
                    actor_id=user_id,
                    creator_id=None,
                    content_id=str(row["content_id"]),
                    session_id=None,
                    view_id=None,
                    action_label="comment_deleted",
                    action_value=1.0,
                    metadata={},
                )

        for row in self._stream_rows(
            self.settings.bootstrap_interaction_db_url,
            text(
                """
                SELECT id, content_id, user_id, session_id, view_id, event_type, playback_position_ms, server_timestamp, metadata
                FROM content_events
                WHERE server_timestamp >= :since
                ORDER BY server_timestamp ASC
                """
            ),
            query_params,
        ):
            user_id = str(row["user_id"]) if row["user_id"] else None
            metadata = dict(row["metadata"] or {})
            if row["playback_position_ms"] is not None:
                metadata["playback_position_ms"] = int(row["playback_position_ms"])
            yield NormalizedEvent(
                source_subject="bootstrap.interaction.content_events",
                source_event_id=str(row["id"]),
                source_event_type="bootstrap.behavioral",
                occurred_at=_ensure_datetime(row["server_timestamp"]),
                user_id=user_id,
                actor_id=user_id,
                creator_id=None,
                content_id=str(row["content_id"]),
                session_id=str(row["session_id"]) if row["session_id"] else None,
                view_id=str(row["view_id"]) if row["view_id"] else None,
                action_label=f"behavior_{row['event_type']}",
                action_value=1.0,
                metadata={key: str(value) for key, value in metadata.items() if value is not None},
            )

    def _stream_rows(self, db_url: str, query, params: Mapping[str, object] | None = None) -> Iterator[Mapping[str, Any]]:
        engine = create_readonly_engine(db_url)
        try:
            with engine.connect() as connection:
                result = connection.execution_options(stream_results=True).execute(query, params or {})
                while True:
                    rows = result.mappings().fetchmany(500)
                    if not rows:
                        break
                    for row in rows:
                        yield row
        finally:
            engine.dispose()

    def _content_snapshot_from_row(self, row: Mapping[str, Any]) -> ContentSnapshot:
        return ContentSnapshot(
            content_id=str(row["content_id"]),
            creator_id=str(row["creator_id"]),
            content_type=str(row["content_type"]),
            state=str(row["state"]),
            visibility=str(row["visibility"]),
            caption=str(row["caption"] or ""),
            hashtags=list(row["hashtags"] or []),
            mentions=list(row["mentions"] or []),
            latitude=float(row["location_lat"]) if row["location_lat"] is not None else None,
            longitude=float(row["location_lng"]) if row["location_lng"] is not None else None,
            place_name=str(row["place_name"]) if row["place_name"] else None,
            place_id=str(row["place_id"]) if row["place_id"] else None,
            location_name=str(row["location_name"]) if row["location_name"] else None,
            hero_media_asset_id=str(row["hero_media_asset_id"]) if row["hero_media_asset_id"] else None,
            hls_url=str(row["hls_url"]) if row["hls_url"] else None,
            thumbnail_url=str(row["thumbnail_url"]) if row["thumbnail_url"] else None,
            created_at=_ensure_datetime(row["created_at"]) if row["created_at"] else None,
            updated_at=_ensure_datetime(row["updated_at"]) if row["updated_at"] else None,
            archived_at=_ensure_datetime(row["archived_at"]) if row["archived_at"] else None,
            tombstoned_at=_ensure_datetime(row["tombstoned_at"]) if row["tombstoned_at"] else None,
        )

    def _recompute_candidate_stat_scores(self, stat: MLCandidateStat) -> None:
        views = max(stat.view_count or 0, 1)
        engagement_rate = (
            (stat.like_count or 0)
            + (stat.comment_count or 0) * 2
            + (stat.share_count or 0) * 3
            + (stat.bookmark_count or 0) * 2
        ) / views
        quality = max(0.0, min(1.0, (engagement_rate / self.settings.max_engagement_rate) * 0.7 + ((stat.completion_count or 0) / views) * 0.3))
        conversion = max(
            0.0,
            min(
                1.0,
                (
                    (stat.quote_count or 0)
                    + (stat.hire_count or 0) * 3
                    + (stat.completion_conversion_count or 0) * 5
                )
                / views
                / self.settings.max_conversion_rate,
            ),
        )
        stat.engagement_score = max(0.0, min(1.0, engagement_rate / self.settings.max_engagement_rate))
        stat.quality_score = quality
        stat.conversion_score = conversion

    async def _rebuild_candidate_stats_for_content(self, session, content_id: str) -> None:
        await session.execute(
            delete(MLCandidateStat).where(MLCandidateStat.content_id == content_id)
        )
        now = utc_now()
        for window, window_days in WINDOW_DAYS.items():
            since = now - timedelta(days=window_days)
            result = await session.execute(
                text(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE action_label = 'view_counted') AS view_count,
                        COUNT(*) FILTER (WHERE action_label = 'view_completed') AS completion_count,
                        COUNT(*) FILTER (WHERE action_label = 'behavior_skip') AS skip_count,
                        COUNT(*) FILTER (WHERE action_label = 'behavior_replay') AS replay_count,
                        COUNT(*) FILTER (WHERE action_label = 'share_created') AS share_count,
                        COUNT(*) FILTER (WHERE action_label = 'bookmark_added') AS bookmark_count,
                        COUNT(*) FILTER (WHERE action_label = 'like_added') AS like_count,
                        COUNT(*) FILTER (WHERE action_label = 'comment_created') AS comment_count
                    FROM ml_user_item_events
                    WHERE content_id = :content_id AND occurred_at >= :since
                    """
                ),
                {"content_id": content_id, "since": since},
            )
            row = result.mappings().one()
            stat = await self.repository.upsert_candidate_stat(
                session,
                content_id=content_id,
                window=window,
                counts={key: int(row[key] or 0) for key in row.keys()},
                window_start=since,
                window_end=now,
            )
            self._recompute_candidate_stat_scores(stat)

    def _reset_profile(self, profile: MLUserProfile) -> None:
        profile.creator_affinities = {}
        profile.hashtag_affinities = {}
        profile.local_preference_hints = {}
        profile.total_views = 0
        profile.total_completions = 0
        profile.total_likes = 0
        profile.total_comments = 0
        profile.total_shares = 0
        profile.total_bookmarks = 0
        profile.total_skips = 0
        profile.total_quotes = 0
        profile.total_hires = 0
        profile.avg_watch_time_seconds = 0.0
        profile.completion_tendency = 0.0
        profile.share_tendency = 0.0
        profile.bookmark_tendency = 0.0
        profile.conversion_tendency = 0.0
        profile.last_active_at = None

    def _reset_item_counters(self, item: MLItemFeature) -> None:
        item.total_view_count = 0
        item.total_like_count = 0
        item.total_comment_count = 0
        item.total_share_count = 0
        item.total_bookmark_count = 0
        item.total_quote_count = 0
        item.total_hire_count = 0
        item.total_view_completion_count = 0
        item.total_skip_count = 0
        item.total_replay_count = 0
        item.total_loop_count = 0
        item.quality_score = 0.0
        item.conversion_score = 0.0


def _normalized_event_from_row(row: MLUserItemEvent, *, override_content_id: str | None = None) -> NormalizedEvent:
    return NormalizedEvent(
        source_subject=row.source_subject,
        source_event_id=row.source_event_id,
        source_event_type=row.source_event_type,
        occurred_at=row.occurred_at,
        user_id=row.user_id,
        actor_id=row.actor_id,
        creator_id=row.creator_id,
        content_id=override_content_id or row.content_id,
        session_id=row.session_id,
        view_id=row.view_id,
        action_label=row.action_label,
        action_value=row.action_value,
        metadata={str(key): str(value) for key, value in (row.event_metadata or {}).items() if value is not None},
        unresolved_reason=row.unresolved_reason,
    )


def _ensure_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    raise TypeError(f"expected datetime, got {type(value)!r}")

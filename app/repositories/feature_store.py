"""Feature store repository for ML-owned tables."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Dict, List, Optional, Sequence

from sqlalchemy import and_, case, delete, desc, func, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.database import AsyncSessionLocal, session_scope
from app.domain import ContentSnapshot, GigMappingSnapshot, NormalizedEvent
from app.model_defaults import (
    normalize_candidate_stat_defaults,
    normalize_item_feature_defaults,
    normalize_user_profile_defaults,
)
from app.models import (
    ROLLING_WINDOWS,
    MLCandidateStat,
    MLConsumerDeadLetter,
    MLEmbeddingJob,
    MLFollowEdge,
    MLGigContentMap,
    MLIngestedEvent,
    MLItemFeature,
    MLReconcileState,
    MLUserCreatorAffinityIndex,
    MLUserGigTypeAffinityIndex,
    MLUserHashtagAffinityIndex,
    MLUserItemEvent,
    MLUserProfile,
)


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


class FeatureStoreRepository:
    """Async repository for feature store mutations and reads."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._ensured_partitions: set[str] = set()

    async def ping(self) -> None:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))

    async def save_consumer_dead_letter(
        self,
        session: AsyncSession,
        *,
        subject: str,
        payload: bytes,
        payload_hash_value: str,
        error: BaseException,
        attempts: int,
    ) -> MLConsumerDeadLetter:
        row = await session.scalar(
            select(MLConsumerDeadLetter).where(MLConsumerDeadLetter.payload_hash == payload_hash_value)
        )
        now = utc_now()
        if row is None:
            row = MLConsumerDeadLetter(
                subject=subject,
                payload_hash=payload_hash_value,
                payload=payload,
            )
            session.add(row)
        row.subject = subject
        row.error_class = error.__class__.__name__
        row.error_message = str(error)[:4000] or row.error_class
        row.attempts = max(int(attempts or 0), row.attempts or 0)
        row.status = "pending"
        row.updated_at = now
        return row

    async def list_dead_letters(
        self,
        session: AsyncSession,
        *,
        status: str = "pending",
        limit: int = 100,
        subject: str | None = None,
    ) -> list[MLConsumerDeadLetter]:
        filters = [MLConsumerDeadLetter.status == status]
        if subject:
            filters.append(MLConsumerDeadLetter.subject == subject)
        result = await session.execute(
            select(MLConsumerDeadLetter)
            .where(and_(*filters))
            .order_by(MLConsumerDeadLetter.created_at.asc())
            .limit(max(limit, 0))
            .with_for_update(skip_locked=True)
        )
        return list(result.scalars())

    def mark_dead_letter_replaying(self, row: MLConsumerDeadLetter) -> None:
        row.status = "replaying"
        row.replay_count = (row.replay_count or 0) + 1
        row.last_replayed_at = utc_now()

    def mark_dead_letter_resolved(self, row: MLConsumerDeadLetter) -> None:
        now = utc_now()
        row.status = "resolved"
        row.resolved_at = now
        row.updated_at = now

    def mark_dead_letter_failed(self, row: MLConsumerDeadLetter, error: BaseException) -> None:
        now = utc_now()
        row.status = "pending"
        row.error_class = error.__class__.__name__
        row.error_message = str(error)[:4000] or row.error_class
        row.updated_at = now

    async def ensure_event_partition(self, session: AsyncSession, occurred_at: datetime) -> None:
        month_start = occurred_at.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        next_month = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1)
        partition_name = f"ml_user_item_events_{month_start:%Y_%m}"
        if partition_name in self._ensured_partitions:
            return
        start_ts = month_start.isoformat()
        end_ts = next_month.isoformat()
        await session.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {partition_name}
                PARTITION OF ml_user_item_events
                FOR VALUES FROM ('{start_ts}') TO ('{end_ts}')
                """
            )
        )
        self._ensured_partitions.add(partition_name)

    async def append_normalized_event(
        self,
        session: AsyncSession,
        event: NormalizedEvent,
        payload_hash: str,
    ) -> bool:
        await self.ensure_event_partition(session, event.occurred_at)
        try:
            async with session.begin_nested():
                session.add(
                    MLIngestedEvent(
                        source_subject=event.source_subject,
                        source_event_id=event.source_event_id,
                        source_event_type=event.source_event_type,
                        occurred_at=event.occurred_at,
                        payload_hash=payload_hash,
                    )
                )
                await session.flush()
        except IntegrityError:
            return False

        session.add(
            MLUserItemEvent(
                occurred_at=event.occurred_at,
                source_subject=event.source_subject,
                source_event_id=event.source_event_id,
                source_event_type=event.source_event_type,
                user_id=event.user_id,
                actor_id=event.actor_id,
                creator_id=event.creator_id,
                content_id=event.content_id,
                gig_id=event.gig_id,
                session_id=event.session_id,
                view_id=event.view_id,
                action_label=event.action_label,
                action_value=event.action_value,
                event_metadata=event.metadata,
                unresolved_reason=event.unresolved_reason,
            )
        )
        return True

    async def upsert_content_snapshot(
        self,
        session: AsyncSession,
        snapshot: ContentSnapshot,
    ) -> MLItemFeature:
        row = await session.get(MLItemFeature, snapshot.content_id)
        if row is None:
            row = MLItemFeature(content_id=snapshot.content_id)
            session.add(row)
        normalize_item_feature_defaults(row)

        row.creator_id = snapshot.creator_id
        row.content_type = snapshot.content_type
        row.state = snapshot.state
        row.visibility = snapshot.visibility
        row.caption = snapshot.caption or ""
        row.hashtags = list(snapshot.hashtags or [])
        row.mentions = list(snapshot.mentions or [])
        row.latitude = snapshot.latitude
        row.longitude = snapshot.longitude
        row.place_name = snapshot.place_name
        row.place_id = snapshot.place_id
        row.location_name = snapshot.location_name
        row.hero_media_asset_id = snapshot.hero_media_asset_id
        row.hls_url = snapshot.hls_url
        row.thumbnail_url = snapshot.thumbnail_url
        row.gig_id = snapshot.gig_id
        row.gig_title = snapshot.gig_title
        row.gig_type = snapshot.gig_type
        row.gig_status = snapshot.gig_status
        row.gig_currency = snapshot.gig_currency
        row.gig_estimated_price = snapshot.gig_estimated_price
        row.gig_accepted_price = snapshot.gig_accepted_price
        row.gig_quote_count = snapshot.gig_quote_count
        row.gig_urgency = snapshot.gig_urgency
        if snapshot.state == "live":
            row.published_at = snapshot.created_at or snapshot.updated_at or row.published_at
        row.archived_at = snapshot.archived_at
        row.tombstoned_at = snapshot.tombstoned_at
        row.is_rankable = snapshot.state == "live" and snapshot.visibility == "public"
        return row

    async def update_gig_mapping(self, session: AsyncSession, mapping: GigMappingSnapshot) -> MLGigContentMap:
        row = await session.get(MLGigContentMap, mapping.gig_id)
        if row is None:
            row = MLGigContentMap(gig_id=mapping.gig_id)
            session.add(row)
        row.content_id = mapping.content_id
        row.creator_id = mapping.creator_id
        row.client_id = mapping.client_id
        row.hired_user_id = mapping.hired_user_id
        row.latest_status = mapping.latest_status
        row.last_seen_at = utc_now()
        return row

    async def get_gig_mapping(self, gig_id: str) -> Optional[MLGigContentMap]:
        async with AsyncSessionLocal() as session:
            return await session.get(MLGigContentMap, gig_id)

    async def upsert_follow_edge(
        self,
        session: AsyncSession,
        follower_id: str,
        following_id: str,
        is_active: bool,
        occurred_at: datetime,
    ) -> MLFollowEdge:
        row = await session.get(
            MLFollowEdge,
            {"follower_id": follower_id, "following_id": following_id},
        )
        if row is None:
            row = MLFollowEdge(follower_id=follower_id, following_id=following_id)
            session.add(row)
        row.is_active = is_active
        if is_active:
            row.deleted_at = None
        else:
            row.deleted_at = occurred_at
        return row

    async def get_or_create_user_profile(self, session: AsyncSession, user_id: str) -> MLUserProfile:
        row = await session.get(MLUserProfile, user_id)
        if row is None:
            row = MLUserProfile(user_id=user_id)
            session.add(row)
        normalize_user_profile_defaults(row)
        return row

    async def bump_item_counters(self, session: AsyncSession, content_id: str, deltas: Dict[str, int]) -> Optional[MLItemFeature]:
        row = await session.get(MLItemFeature, content_id)
        if row is None:
            return None
        normalize_item_feature_defaults(row)
        for field_name, delta in deltas.items():
            current = getattr(row, field_name, 0) or 0
            setattr(row, field_name, max(0, current + delta))
        return row

    async def get_user_profile(self, user_id: str) -> Optional[MLUserProfile]:
        async with AsyncSessionLocal() as session:
            row = await session.get(MLUserProfile, user_id)
            return normalize_user_profile_defaults(row) if row is not None else None

    async def get_user_profiles(self, user_ids: Sequence[str]) -> Dict[str, MLUserProfile]:
        if not user_ids:
            return {}
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MLUserProfile).where(MLUserProfile.user_id.in_(list(user_ids)))
            )
            rows = [normalize_user_profile_defaults(row) for row in result.scalars()]
            return {row.user_id: row for row in rows}

    async def get_item_features(self, content_ids: Sequence[str]) -> Dict[str, MLItemFeature]:
        if not content_ids:
            return {}
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MLItemFeature).where(MLItemFeature.content_id.in_(list(content_ids)))
            )
            rows = [normalize_item_feature_defaults(row) for row in result.scalars()]
            return {row.content_id: row for row in rows}

    async def get_item_feature(self, content_id: str) -> Optional[MLItemFeature]:
        if not content_id:
            return None
        async with AsyncSessionLocal() as session:
            row = await session.get(MLItemFeature, content_id)
            return normalize_item_feature_defaults(row) if row is not None else None

    async def get_candidate_stats(self, content_ids: Sequence[str], window: str = "7d") -> Dict[str, MLCandidateStat]:
        if not content_ids:
            return {}
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MLCandidateStat).where(
                    and_(
                        MLCandidateStat.content_id.in_(list(content_ids)),
                        MLCandidateStat.stats_window == window,
                    )
                )
            )
            rows = [normalize_candidate_stat_defaults(row) for row in result.scalars()]
            return {row.content_id: row for row in rows}

    async def sync_reverse_affinity_indexes(
        self,
        session: AsyncSession,
        profile: MLUserProfile,
        *,
        limit_per_index: int = 128,
    ) -> None:
        user_id = profile.user_id
        await session.execute(
            delete(MLUserCreatorAffinityIndex).where(MLUserCreatorAffinityIndex.user_id == user_id)
        )
        await session.execute(
            delete(MLUserHashtagAffinityIndex).where(MLUserHashtagAffinityIndex.user_id == user_id)
        )
        await session.execute(
            delete(MLUserGigTypeAffinityIndex).where(MLUserGigTypeAffinityIndex.user_id == user_id)
        )

        last_active_at = profile.last_active_at
        for key, score in self._top_affinities(profile.creator_affinities, limit_per_index):
            session.add(
                MLUserCreatorAffinityIndex(
                    user_id=user_id,
                    creator_id=key,
                    affinity_score=score,
                    last_active_at=last_active_at,
                )
            )
        for key, score in self._top_affinities(profile.hashtag_affinities, limit_per_index):
            session.add(
                MLUserHashtagAffinityIndex(
                    user_id=user_id,
                    hashtag=key,
                    affinity_score=score,
                    last_active_at=last_active_at,
                )
            )
        for key, score in self._top_affinities(profile.gig_type_affinities, limit_per_index):
            session.add(
                MLUserGigTypeAffinityIndex(
                    user_id=user_id,
                    gig_type=key,
                    affinity_score=score,
                    last_active_at=last_active_at,
                )
            )

    async def touch_reverse_affinity_activity(
        self,
        session: AsyncSession,
        *,
        user_id: str,
        last_active_at: Optional[datetime],
    ) -> None:
        if not user_id:
            return
        await session.execute(
            text(
                """
                UPDATE ml_user_creator_affinity_index
                SET last_active_at = :last_active_at, updated_at = NOW()
                WHERE user_id = :user_id
                """
            ),
            {"user_id": user_id, "last_active_at": last_active_at},
        )
        await session.execute(
            text(
                """
                UPDATE ml_user_hashtag_affinity_index
                SET last_active_at = :last_active_at, updated_at = NOW()
                WHERE user_id = :user_id
                """
            ),
            {"user_id": user_id, "last_active_at": last_active_at},
        )
        await session.execute(
            text(
                """
                UPDATE ml_user_gig_type_affinity_index
                SET last_active_at = :last_active_at, updated_at = NOW()
                WHERE user_id = :user_id
                """
            ),
            {"user_id": user_id, "last_active_at": last_active_at},
        )

    def _top_affinities(
        self,
        raw: Dict[str, float] | None,
        limit: int,
    ) -> List[tuple[str, float]]:
        if not raw:
            return []
        pairs: List[tuple[str, float]] = []
        for key, value in raw.items():
            name = str(key).strip()
            if not name:
                continue
            score = float(value or 0.0)
            if score <= 0:
                continue
            pairs.append((name, score))
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs[:limit]

    async def upsert_candidate_stat(
        self,
        session: AsyncSession,
        content_id: str,
        window: str,
        counts: Dict[str, int],
        window_start: datetime,
        window_end: datetime,
    ) -> MLCandidateStat:
        row = await session.get(MLCandidateStat, {"content_id": content_id, "stats_window": window})
        if row is None:
            row = MLCandidateStat(content_id=content_id, stats_window=window)
            session.add(row)
        normalize_candidate_stat_defaults(row)
        for field_name, value in counts.items():
            setattr(row, field_name, max(0, value))
        row.window_start = window_start
        row.window_end = window_end
        return row

    async def increment_candidate_stats(self, session: AsyncSession, content_id: str, deltas: Dict[str, int]) -> None:
        if not content_id:
            return
        now = utc_now()
        for window in ROLLING_WINDOWS:
            row = await session.get(MLCandidateStat, {"content_id": content_id, "stats_window": window})
            if row is None:
                row = MLCandidateStat(content_id=content_id, stats_window=window)
                session.add(row)
            normalize_candidate_stat_defaults(row)
            for field_name, delta in deltas.items():
                current = getattr(row, field_name, 0) or 0
                setattr(row, field_name, max(0, current + delta))
            row.window_end = now
            if row.window_start is None:
                span = {"1d": 1, "7d": 7, "30d": 30}[window]
                row.window_start = now - timedelta(days=span)

    async def enqueue_embedding_job(
        self,
        session: AsyncSession,
        *,
        job_type: str,
        content_id: Optional[str] = None,
        user_id: Optional[str] = None,
        payload: Optional[Dict] = None,
    ) -> MLEmbeddingJob:
        job = MLEmbeddingJob(
            job_type=job_type,
            content_id=content_id,
            user_id=user_id,
            payload=payload or {},
            status="pending",
        )
        session.add(job)
        return job

    async def claim_embedding_jobs(self, limit: int, lease_owner: str) -> List[MLEmbeddingJob]:
        async with session_scope() as session:
            result = await session.execute(
                select(MLEmbeddingJob)
                .where(
                    and_(
                        MLEmbeddingJob.status.in_(["pending", "failed"]),
                        MLEmbeddingJob.available_at <= utc_now(),
                    )
                )
                .order_by(MLEmbeddingJob.created_at.asc())
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
            rows = list(result.scalars())
            for row in rows:
                row.status = "processing"
                row.lease_owner = lease_owner
                row.leased_at = utc_now()
                row.attempt_count = (row.attempt_count or 0) + 1
            return rows

    async def count_pending_embedding_jobs(self) -> int:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(func.count()).select_from(MLEmbeddingJob).where(
                    MLEmbeddingJob.status.in_(["pending", "failed", "processing"])
                )
            )
            return int(result.scalar_one() or 0)

    async def mark_embedding_job_completed(self, job_id: str) -> None:
        async with session_scope() as session:
            row = await session.get(MLEmbeddingJob, job_id)
            if row is None:
                return
            row.status = "completed"
            row.lease_owner = None
            row.last_error = None

    async def mark_embedding_job_failed(self, job_id: str, error: str, retry_delay_seconds: int = 60) -> None:
        async with session_scope() as session:
            row = await session.get(MLEmbeddingJob, job_id)
            if row is None:
                return
            row.status = "failed"
            row.last_error = error[:2000]
            row.available_at = utc_now() + timedelta(seconds=retry_delay_seconds)
            row.lease_owner = None

    async def update_item_embedding(self, content_id: str, embedding: List[float]) -> None:
        async with session_scope() as session:
            row = await session.get(MLItemFeature, content_id)
            if row is not None:
                row.embedding = embedding

    async def update_user_embedding(self, user_id: str, embedding: List[float]) -> None:
        async with session_scope() as session:
            profile = await self.get_or_create_user_profile(session, user_id)
            profile.embedding = embedding

    async def get_high_signal_item_embeddings(self, user_id: str, limit: int = 100) -> List[List[float]]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MLItemFeature.embedding)
                .join(MLUserItemEvent, MLUserItemEvent.content_id == MLItemFeature.content_id)
                .where(
                    and_(
                        MLUserItemEvent.user_id == user_id,
                        MLItemFeature.embedding.is_not(None),
                        MLUserItemEvent.action_label.in_(
                            [
                                "view_completed",
                                "like_added",
                                "bookmark_added",
                                "share_created",
                                "gig_quote_placed",
                                "gig_quote_accepted",
                                "gig_hired",
                                "gig_completed",
                            ]
                        ),
                    )
                )
                .order_by(MLUserItemEvent.occurred_at.desc())
                .limit(limit)
            )
            return [list(row[0]) for row in result.all() if row[0] is not None]

    async def get_recent_candidate_ids(
        self,
        *,
        limit: int,
        exclude_content_ids: Sequence[str],
        candidate_content_ids: Sequence[str],
        user_id: Optional[str] = None,
        viewer_lat: Optional[float] = None,
        viewer_lng: Optional[float] = None,
    ) -> List[str]:
        exclude = list(exclude_content_ids)
        pinned_candidates = list(candidate_content_ids)
        async with AsyncSessionLocal() as session:
            seen: list[str] = []

            if pinned_candidates:
                result = await session.execute(
                    select(MLItemFeature.content_id)
                    .where(
                        and_(
                            MLItemFeature.is_rankable.is_(True),
                            MLItemFeature.content_id.in_(pinned_candidates),
                        )
                    )
                    .limit(limit)
                )
                seen.extend([row[0] for row in result.all()])

            if user_id:
                filters = [
                    MLFollowEdge.follower_id == user_id,
                    MLFollowEdge.is_active.is_(True),
                    MLItemFeature.is_rankable.is_(True),
                ]
                if exclude or seen:
                    filters.append(~MLItemFeature.content_id.in_(exclude + seen))
                result = await session.execute(
                    select(MLItemFeature.content_id)
                    .join(MLFollowEdge, MLFollowEdge.following_id == MLItemFeature.creator_id)
                    .where(and_(*filters))
                    .order_by(desc(MLItemFeature.updated_at))
                    .limit(limit)
                )
                seen.extend([row[0] for row in result.all() if row[0] not in seen])

            if viewer_lat is not None and viewer_lng is not None and len(seen) < limit:
                limit_remaining = limit - len(seen)
                distance_expr = (
                    6371
                    * func.acos(
                        func.least(
                            1.0,
                            func.greatest(
                                -1.0,
                                func.cos(func.radians(viewer_lat))
                                * func.cos(func.radians(MLItemFeature.latitude))
                                * func.cos(func.radians(MLItemFeature.longitude) - func.radians(viewer_lng))
                                + func.sin(func.radians(viewer_lat))
                                * func.sin(func.radians(MLItemFeature.latitude)),
                            ),
                        )
                    )
                )
                filters = [MLItemFeature.is_rankable.is_(True), MLItemFeature.latitude.is_not(None), MLItemFeature.longitude.is_not(None)]
                if exclude or seen:
                    filters.append(~MLItemFeature.content_id.in_(exclude + seen))
                result = await session.execute(
                    select(MLItemFeature.content_id)
                    .where(and_(*filters))
                    .order_by(distance_expr.asc(), desc(MLItemFeature.quality_score))
                    .limit(limit_remaining)
                )
                seen.extend([row[0] for row in result.all() if row[0] not in seen])

            if len(seen) < limit:
                filters = [MLItemFeature.is_rankable.is_(True)]
                if exclude or seen:
                    filters.append(~MLItemFeature.content_id.in_(exclude + seen))
                result = await session.execute(
                    select(MLItemFeature.content_id)
                    .where(and_(*filters))
                    .order_by(desc(MLItemFeature.quality_score), desc(MLItemFeature.updated_at))
                    .limit(limit - len(seen))
                )
                seen.extend([row[0] for row in result.all() if row[0] not in seen])

            return seen[:limit]

    async def get_similar_candidate_ids(
        self,
        embedding: Sequence[float],
        *,
        limit: int,
        exclude_content_ids: Sequence[str],
    ) -> List[str]:
        if not embedding:
            return []
        async with AsyncSessionLocal() as session:
            distance = MLItemFeature.embedding.cosine_distance(list(embedding))
            filters = [MLItemFeature.is_rankable.is_(True), MLItemFeature.embedding.is_not(None)]
            if exclude_content_ids:
                filters.append(~MLItemFeature.content_id.in_(list(exclude_content_ids)))
            result = await session.execute(
                select(MLItemFeature.content_id)
                .where(and_(*filters))
                .order_by(distance.asc())
                .limit(limit)
            )
            return [row[0] for row in result.all()]

    async def get_active_follower_recipient_ids(
        self,
        *,
        creator_id: str,
        limit: int,
        exclude_user_ids: Sequence[str] = (),
        inactive_since: Optional[datetime] = None,
    ) -> List[str]:
        if not creator_id or limit <= 0:
            return []
        async with AsyncSessionLocal() as session:
            filters = [
                MLFollowEdge.following_id == creator_id,
                MLFollowEdge.is_active.is_(True),
            ]
            if exclude_user_ids:
                filters.append(~MLFollowEdge.follower_id.in_(list(exclude_user_ids)))
            stmt = (
                select(MLFollowEdge.follower_id)
                .join(MLUserProfile, MLUserProfile.user_id == MLFollowEdge.follower_id)
                .where(and_(*filters))
                .order_by(desc(MLUserProfile.last_active_at), desc(MLFollowEdge.updated_at))
                .limit(limit)
            )
            if inactive_since is not None:
                stmt = stmt.where(
                    or_(
                        MLUserProfile.last_active_at.is_(None),
                        MLUserProfile.last_active_at >= inactive_since,
                    )
                )
            result = await session.execute(stmt)
            return [row[0] for row in result.all()]

    async def get_interest_recipient_seed_scores(
        self,
        *,
        item: MLItemFeature,
        creator_id: str,
        limit: int,
        exclude_user_ids: Sequence[str] = (),
        inactive_since: Optional[datetime] = None,
    ) -> Dict[str, float]:
        if limit <= 0:
            return {}
        async with AsyncSessionLocal() as session:
            scores: Dict[str, float] = {}
            active_followers = (
                select(MLFollowEdge.follower_id)
                .where(
                    and_(
                        MLFollowEdge.following_id == creator_id,
                        MLFollowEdge.is_active.is_(True),
                    )
                )
            )
            excluded = list(exclude_user_ids)

            async def accumulate(query, weight: float) -> None:
                result = await session.execute(query)
                for user_id, raw_score in result.all():
                    if not user_id:
                        continue
                    scores[user_id] = scores.get(user_id, 0.0) + max(float(raw_score or 0.0), 0.0) * weight

            creator_filters = [
                MLUserCreatorAffinityIndex.creator_id == creator_id,
                ~MLUserCreatorAffinityIndex.user_id.in_(active_followers),
            ]
            if excluded:
                creator_filters.append(~MLUserCreatorAffinityIndex.user_id.in_(excluded))
            creator_query = (
                select(MLUserCreatorAffinityIndex.user_id, MLUserCreatorAffinityIndex.affinity_score)
                .join(MLUserProfile, MLUserProfile.user_id == MLUserCreatorAffinityIndex.user_id)
                .where(and_(*creator_filters))
                .order_by(desc(MLUserCreatorAffinityIndex.affinity_score), desc(MLUserProfile.last_active_at))
                .limit(limit)
            )
            if inactive_since is not None:
                creator_query = creator_query.where(
                    MLUserProfile.last_active_at >= inactive_since
                )
            await accumulate(creator_query, 0.45)

            hashtags = [tag for tag in item.hashtags or [] if str(tag).strip()]
            for hashtag in hashtags[:8]:
                hashtag_filters = [
                    MLUserHashtagAffinityIndex.hashtag == hashtag,
                    ~MLUserHashtagAffinityIndex.user_id.in_(active_followers),
                ]
                if excluded:
                    hashtag_filters.append(~MLUserHashtagAffinityIndex.user_id.in_(excluded))
                hashtag_query = (
                    select(MLUserHashtagAffinityIndex.user_id, MLUserHashtagAffinityIndex.affinity_score)
                    .join(MLUserProfile, MLUserProfile.user_id == MLUserHashtagAffinityIndex.user_id)
                    .where(and_(*hashtag_filters))
                    .order_by(desc(MLUserHashtagAffinityIndex.affinity_score), desc(MLUserProfile.last_active_at))
                    .limit(max(25, limit // max(len(hashtags), 1)))
                )
                if inactive_since is not None:
                    hashtag_query = hashtag_query.where(
                        MLUserProfile.last_active_at >= inactive_since
                    )
                await accumulate(hashtag_query, 0.25 / max(len(hashtags), 1))

            if item.gig_type:
                gig_type_filters = [
                    MLUserGigTypeAffinityIndex.gig_type == item.gig_type,
                    ~MLUserGigTypeAffinityIndex.user_id.in_(active_followers),
                ]
                if excluded:
                    gig_type_filters.append(~MLUserGigTypeAffinityIndex.user_id.in_(excluded))
                gig_type_query = (
                    select(MLUserGigTypeAffinityIndex.user_id, MLUserGigTypeAffinityIndex.affinity_score)
                    .join(MLUserProfile, MLUserProfile.user_id == MLUserGigTypeAffinityIndex.user_id)
                    .where(and_(*gig_type_filters))
                    .order_by(desc(MLUserGigTypeAffinityIndex.affinity_score), desc(MLUserProfile.last_active_at))
                    .limit(limit // 2)
                )
                if inactive_since is not None:
                    gig_type_query = gig_type_query.where(
                        MLUserProfile.last_active_at >= inactive_since
                    )
                await accumulate(gig_type_query, 0.20)

            if item.embedding:
                distance = MLUserProfile.embedding.cosine_distance(list(item.embedding))
                similarity_filters = [
                    MLUserProfile.embedding.is_not(None),
                    ~MLUserProfile.user_id.in_(active_followers),
                ]
                if excluded:
                    similarity_filters.append(~MLUserProfile.user_id.in_(excluded))
                similarity_query = (
                    select(MLUserProfile.user_id, (1 - distance).label("score"))
                    .where(and_(*similarity_filters))
                    .order_by(distance.asc())
                    .limit(limit)
                )
                if inactive_since is not None:
                    similarity_query = similarity_query.where(
                        MLUserProfile.last_active_at >= inactive_since
                    )
                await accumulate(similarity_query, 0.35)

            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            return {user_id: score for user_id, score in ranked[:limit]}

    async def list_pending_gig_events(self, limit: int = 200) -> List[MLUserItemEvent]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MLUserItemEvent)
                .where(
                    and_(
                        MLUserItemEvent.gig_id.is_not(None),
                        MLUserItemEvent.content_id.is_(None),
                    )
                )
                .order_by(MLUserItemEvent.occurred_at.asc())
                .limit(limit)
            )
            return list(result.scalars())

    async def count_pending_gig_events(self) -> int:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(func.count()).select_from(MLUserItemEvent).where(
                    and_(
                        MLUserItemEvent.gig_id.is_not(None),
                        MLUserItemEvent.content_id.is_(None),
                    )
                )
            )
            return int(result.scalar_one() or 0)

    async def set_event_content_resolution(
        self,
        event_row_id: str | uuid.UUID,
        occurred_at: datetime,
        *,
        content_id: Optional[str],
        unresolved_reason: Optional[str],
    ) -> None:
        if not isinstance(event_row_id, uuid.UUID):
            event_row_id = uuid.UUID(str(event_row_id))
        async with session_scope() as session:
            row = await session.get(
                MLUserItemEvent,
                {"event_row_id": event_row_id, "occurred_at": occurred_at},
            )
            if row is None:
                return
            row.content_id = content_id
            row.unresolved_reason = unresolved_reason

    async def save_reconcile_state(
        self,
        job_name: str,
        *,
        watermark: Optional[Dict] = None,
        last_error: Optional[str] = None,
        mark_started: bool = False,
        mark_success: bool = False,
    ) -> None:
        async with session_scope() as session:
            row = await session.get(MLReconcileState, job_name)
            if row is None:
                row = MLReconcileState(job_name=job_name)
                session.add(row)
            if watermark is not None:
                row.watermark = watermark
            if mark_started:
                row.last_started_at = utc_now()
            if mark_success:
                row.last_success_at = utc_now()
                row.last_error = None
            elif last_error is not None:
                row.last_error = last_error[:4000]

    async def get_reconcile_state(self, job_name: str) -> Optional[MLReconcileState]:
        async with AsyncSessionLocal() as session:
            return await session.get(MLReconcileState, job_name)

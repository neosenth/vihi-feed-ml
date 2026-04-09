"""Feature store repository for ML-owned tables."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Dict, List, Optional, Sequence

from sqlalchemy import and_, case, desc, func, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.database import AsyncSessionLocal, session_scope
from app.domain import ContentSnapshot, GigMappingSnapshot, NormalizedEvent
from app.models import (
    ROLLING_WINDOWS,
    MLCandidateStat,
    MLEmbeddingJob,
    MLFollowEdge,
    MLGigContentMap,
    MLIngestedEvent,
    MLItemFeature,
    MLReconcileState,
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

    async def ensure_event_partition(self, session: AsyncSession, occurred_at: datetime) -> None:
        month_start = occurred_at.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        next_month = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1)
        partition_name = f"ml_user_item_events_{month_start:%Y_%m}"
        if partition_name in self._ensured_partitions:
            return
        await session.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {partition_name}
                PARTITION OF ml_user_item_events
                FOR VALUES FROM (:start_ts) TO (:end_ts)
                """
            ),
            {"start_ts": month_start, "end_ts": next_month},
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
        return row

    async def bump_item_counters(self, session: AsyncSession, content_id: str, deltas: Dict[str, int]) -> Optional[MLItemFeature]:
        row = await session.get(MLItemFeature, content_id)
        if row is None:
            return None
        for field_name, delta in deltas.items():
            current = getattr(row, field_name, 0) or 0
            setattr(row, field_name, max(0, current + delta))
        return row

    async def get_user_profile(self, user_id: str) -> Optional[MLUserProfile]:
        async with AsyncSessionLocal() as session:
            return await session.get(MLUserProfile, user_id)

    async def get_item_features(self, content_ids: Sequence[str]) -> Dict[str, MLItemFeature]:
        if not content_ids:
            return {}
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(MLItemFeature).where(MLItemFeature.content_id.in_(list(content_ids)))
            )
            return {row.content_id: row for row in result.scalars()}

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
            return {row.content_id: row for row in result.scalars()}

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
        event_row_id: str,
        occurred_at: datetime,
        *,
        content_id: Optional[str],
        unresolved_reason: Optional[str],
    ) -> None:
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

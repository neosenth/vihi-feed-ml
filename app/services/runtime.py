"""Background runtime for stream consumers and maintenance jobs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from typing import Awaitable, Callable

from nats.aio.client import Client as NATS
from nats.aio.msg import Msg
from nats.errors import TimeoutError as NATSTimeoutError

from app.config import Settings
from app.database import session_scope
from app.observability import (
    AdminState,
    record_consumer_failure,
    record_consumer_event,
    record_dependency_check,
    set_consumer_activity_age,
    set_pending_counts,
)
from app.repositories.feature_store import FeatureStoreRepository
from app.services.embedding import EmbeddingProvider
from app.services.feature_updates import FeatureUpdateService
from app.services.maintenance import FeatureMaintenanceService
from app.services.normalizer import EventNormalizer, payload_hash


logger = logging.getLogger(__name__)


# Adaptive-backoff ceilings for the loops that poll Postgres.
#
# The base intervals below are right when work is flowing and ruinous when it is
# not: on a scale-to-zero deployment the managed Postgres is billed by
# compute-time and only autosuspends after five idle minutes, so any loop that
# queries it every couple of seconds keeps it awake -- and billed -- forever,
# even with zero traffic. Each of these loops therefore doubles its delay on an
# empty pass up to the ceiling and snaps straight back to its base interval the
# moment it finds work.
#
# Backing off never drops anything. Embedding jobs are durable rows in
# ml_embedding_jobs; one enqueued during a long sleep is picked up on the next
# pass, delayed but never lost. The pending-jobs gauge is only an observability
# reading, and it can only go stale while the reading is zero.
#
# NOTE: the NATS consumer loops are deliberately untouched. They poll the
# in-container broker, which costs nothing.
EMBEDDING_WORKER_IDLE_INTERVAL_SECONDS = 2.0
# Ceilings MUST exceed the ~15-minute Cloud Run container lifetime. At 600s the
# first idle poll landed while the instance was still alive and woke Postgres on
# a container that a bot had started (measured 2026-08-07). Above the container's
# life these are only reached when real traffic keeps the instance alive.
EMBEDDING_WORKER_MAX_IDLE_INTERVAL_SECONDS = 3600.0
METRICS_REFRESH_MAX_INTERVAL_SECONDS = 3600.0


class FeedMLRuntime:
    """Owns NATS consumers, embedding workers, and scheduled jobs."""

    def __init__(
        self,
        settings: Settings,
        repository: FeatureStoreRepository,
        normalizer: EventNormalizer,
        feature_updates: FeatureUpdateService,
        maintenance: FeatureMaintenanceService,
        embedding_provider: EmbeddingProvider,
    ):
        self.settings = settings
        self.repository = repository
        self.normalizer = normalizer
        self.feature_updates = feature_updates
        self.maintenance = maintenance
        self.embedding_provider = embedding_provider

        self._nc: NATS | None = None
        self._js = None
        self._tasks: list[asyncio.Task[None]] = []
        self._stop = asyncio.Event()
        self._lease_owner = f"{settings.service_name}:{os.getpid()}"
        self._admin_state: AdminState | None = None
        self._last_db_success_at: datetime | None = None
        self._last_nats_success_at: datetime | None = None
        self._last_consumer_activity_at: datetime | None = None

    def bind_admin_state(self, state: AdminState) -> None:
        self._admin_state = state

    async def start(self) -> None:
        """Start consumers and background loops."""

        if self.settings.enable_consumers or self.settings.enable_background_jobs:
            self._nc = NATS()
            await self._nc.connect(
                servers=self.settings.nats_server_list,
                token=self.settings.nats_auth_token or None,
            )
            self._js = self._nc.jetstream()

        if self.settings.enable_consumers:
            self._tasks.extend(
                [
                    asyncio.create_task(
                        self._consumer_loop(
                            subject=self.settings.nats_subject_interaction_events,
                            durable_suffix="interaction",
                            batch_size=self.settings.interaction_consumer_batch_size,
                        )
                    ),
                    asyncio.create_task(
                        self._consumer_loop(
                            subject=self.settings.nats_subject_content_events,
                            durable_suffix="content",
                            batch_size=self.settings.content_consumer_batch_size,
                        )
                    ),
                    asyncio.create_task(
                        self._consumer_loop(
                            subject=self.settings.nats_subject_user_events,
                            durable_suffix="user",
                            batch_size=self.settings.user_consumer_batch_size,
                        )
                    ),
                ]
            )

        self._tasks.append(asyncio.create_task(self._dependency_health_loop()))

        if self.settings.enable_background_jobs:
            if self.settings.enable_embedding_worker:
                self._tasks.append(asyncio.create_task(self._embedding_worker_loop()))
            self._tasks.extend(
                [
                    asyncio.create_task(self._metrics_refresh_loop()),
                    asyncio.create_task(
                        self._periodic_loop(
                            "recompute-candidate-stats",
                            self.settings.recompute_candidate_stats_interval_seconds,
                            lambda: self.maintenance.recompute_candidate_stats(
                                days=self.settings.recompute_candidate_stats_days
                            ),
                        )
                    ),
                    asyncio.create_task(
                        self._periodic_loop(
                            "bootstrap-recent-interactions",
                            self.settings.incremental_bootstrap_interval_seconds,
                            lambda: self.maintenance.bootstrap_recent_interactions(
                                lookback_hours=self.settings.incremental_bootstrap_lookback_hours
                            ),
                        )
                    ),
                    asyncio.create_task(
                        self._periodic_loop(
                            "nightly-integrity-sweep",
                            self.settings.integrity_sweep_interval_seconds,
                            self.maintenance.nightly_integrity_sweep,
                        )
                    ),
                ]
            )

    async def stop(self) -> None:
        """Stop all background work."""

        self._stop.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._nc and self._nc.is_connected:
            await self._nc.drain()
            await self._nc.close()

    async def _consumer_loop(self, *, subject: str, durable_suffix: str, batch_size: int) -> None:
        assert self._js is not None
        durable = f"{self.settings.nats_durable_prefix}-{durable_suffix}"
        subscription = await self._js.pull_subscribe(subject, durable=durable)
        logger.info("Started consumer subject=%s durable=%s", subject, durable)
        self._touch_consumer_activity()
        while not self._stop.is_set():
            try:
                messages = await subscription.fetch(
                    batch=batch_size,
                    timeout=float(self.settings.nats_pull_wait_seconds),
                )
                self._touch_consumer_activity()
            except NATSTimeoutError:
                self._touch_consumer_activity()
                continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Consumer fetch failed for %s", subject)
                await asyncio.sleep(1)
                continue

            for message in messages:
                await self._process_message(subject, message)

    async def _process_message(self, subject: str, message: Msg) -> None:
        try:
            envelope = self.normalizer.normalize(
                subject=subject,
                payload=message.data,
                published_at=self._published_at(message),
            )
            if envelope is None:
                record_consumer_event(subject, "dropped")
                await message.ack()
                return
            async with session_scope() as session:
                enriched = await self.feature_updates.enrich_envelope(envelope)
                applied = await self.feature_updates.apply_envelope(
                    session,
                    enriched,
                    payload_hash(message.data),
                )
            self._touch_consumer_activity()
            record_consumer_event(subject, "success" if applied else "duplicate")
            await message.ack()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            logger.warning("Dropping malformed message subject=%s error=%s", subject, exc)
            record_consumer_event(subject, "malformed")
            await message.ack()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            attempts = getattr(getattr(message, "metadata", None), "num_delivered", 1)
            logger.exception("Failed to process message subject=%s attempt=%s", subject, attempts)
            record_consumer_failure(subject, exc)
            if attempts >= self.settings.nats_max_delivery_attempts:
                saved = await self._save_dead_letter(subject, message, exc, attempts)
                if not saved:
                    await message.nak(self.settings.nats_retry_delay_seconds)
                    return
                await message.ack()
            else:
                await message.nak(self.settings.nats_retry_delay_seconds)

    async def _save_dead_letter(self, subject: str, message: Msg, exc: BaseException, attempts: int) -> bool:
        try:
            async with session_scope() as session:
                await self.repository.save_consumer_dead_letter(
                    session,
                    subject=subject,
                    payload=message.data,
                    payload_hash_value=payload_hash(message.data),
                    error=exc,
                    attempts=attempts,
                )
            return True
        except Exception:
            logger.exception("Failed to persist dead-letter message subject=%s", subject)
            record_dependency_check("database", False)
            return False

    def _touch_consumer_activity(self) -> None:
        self._last_consumer_activity_at = datetime.now(tz=UTC)

    async def _embedding_worker_loop(self) -> None:
        logger.info("Started embedding worker")
        # Start at the ceiling and sleep before the first claim. Claiming at
        # startup queried Postgres on every cold start -- including boots caused
        # by bots -- and woke the database before any user had asked for
        # anything. Once real work is flowing the enqueueing writes have already
        # woken the database, so polling then costs nothing extra and the first
        # non-empty claim drops straight back to the fast interval.
        # See LAZY_DB_PLAN.md.
        delay = EMBEDDING_WORKER_MAX_IDLE_INTERVAL_SECONDS
        while not self._stop.is_set():
            await self._sleep(delay)
            if self._stop.is_set():
                return
            try:
                jobs = await self.repository.claim_embedding_jobs(
                    self.settings.embedding_job_batch_size,
                    self._lease_owner,
                )
                if not jobs:
                    delay = min(delay * 2, EMBEDDING_WORKER_MAX_IDLE_INTERVAL_SECONDS)
                    continue
                # Work found: drop straight back to the fast interval so a burst
                # of jobs drains at full speed.
                delay = EMBEDDING_WORKER_IDLE_INTERVAL_SECONDS
                for job in jobs:
                    try:
                        if job.job_type == "item" and job.content_id:
                            await self._process_item_embedding(job.content_id)
                        elif job.job_type == "user" and job.user_id:
                            await self._process_user_embedding(job.user_id)
                        await self.repository.mark_embedding_job_completed(job.id)
                    except Exception as exc:
                        logger.exception("Embedding job failed id=%s", job.id)
                        await self.repository.mark_embedding_job_failed(job.id, str(exc))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Embedding worker loop failed")
                delay = min(delay * 2, EMBEDDING_WORKER_MAX_IDLE_INTERVAL_SECONDS)

    async def _process_item_embedding(self, content_id: str) -> None:
        items = await self.repository.get_item_features([content_id])
        item = items.get(content_id)
        if item is None:
            return
        text_value = self.embedding_provider.build_item_text(item)
        embeddings = await self.embedding_provider.embed_texts([text_value])
        if embeddings:
            await self.repository.update_item_embedding(content_id, embeddings[0])

    async def _process_user_embedding(self, user_id: str) -> None:
        embeddings = await self.repository.get_high_signal_item_embeddings(user_id, limit=100)
        vector = await self.embedding_provider.blend_user_embeddings(embeddings)
        await self.repository.update_user_embedding(user_id, vector)

    async def _periodic_loop(
        self,
        job_name: str,
        interval_seconds: int,
        job: Callable[[], Awaitable[object]],
    ) -> None:
        logger.info("Started periodic job=%s interval=%ss", job_name, interval_seconds)
        while not self._stop.is_set():
            # Sleep BEFORE the first pass, never after it. Running the job here
            # on startup meant every cold start -- including the ones bots cause
            # by hitting the marketing site -- issued heavy maintenance queries
            # and woke the database before any user had asked for anything.
            # On scale-to-zero the container rarely outlives one interval, so in
            # practice these jobs now run only when real traffic keeps it alive.
            # See LAZY_DB_PLAN.md.
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=float(interval_seconds))
            except asyncio.TimeoutError:
                pass
            if self._stop.is_set():
                return
            try:
                await job()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Periodic job failed name=%s", job_name)

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake immediately on shutdown."""

        try:
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            return

    async def _metrics_refresh_loop(self) -> None:
        logger.info("Started metrics refresh loop")
        interval = float(max(self.settings.metrics_refresh_interval_seconds, 5))
        # Start at the ceiling and sleep first: this is a gauge refresh, and
        # counting at startup woke Postgres on every cold start. Nobody is
        # scraping these metrics on an idle scale-to-zero container.
        # See LAZY_DB_PLAN.md.
        delay = METRICS_REFRESH_MAX_INTERVAL_SECONDS
        while not self._stop.is_set():
            await self._sleep(delay)
            if self._stop.is_set():
                return
            try:
                pending_embedding_job_count = await self.repository.count_pending_embedding_jobs()
                set_pending_counts(
                    pending_embedding_job_count=pending_embedding_job_count,
                )
                # A queue with anything in it is worth watching closely; an
                # empty one is not worth waking Postgres for. The gauge can
                # only go stale while it reads zero, and the very next
                # non-empty pass snaps the cadence back.
                if pending_embedding_job_count > 0:
                    delay = interval
                else:
                    delay = min(delay * 2, METRICS_REFRESH_MAX_INTERVAL_SECONDS)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Metrics refresh loop failed")
                delay = min(delay * 2, METRICS_REFRESH_MAX_INTERVAL_SECONDS)

    async def _dependency_health_loop(self) -> None:
        interval = max(self.settings.feed_ml_dependency_check_interval_seconds, 5)
        stale_after = max(self.settings.feed_ml_ready_stale_after_seconds, interval)
        while not self._stop.is_set():
            # Sleep first: the DB health probe is a query, and running it at
            # startup woke Postgres on every cold start. Nothing consumes
            # feed-ml readiness (Cloud Run probes the gateway, and Caddy does
            # not route :9090), so an unknown-until-first-interval state is
            # safe. See LAZY_DB_PLAN.md.
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=float(interval))
            except asyncio.TimeoutError:
                pass
            if self._stop.is_set():
                return
            now = datetime.now(tz=UTC)
            db_healthy = await self._refresh_db_health(now, stale_after)
            nats_healthy = self._refresh_nats_health(now, stale_after)
            consumer_healthy = self._refresh_consumer_health(now, stale_after)
            if self._admin_state is not None:
                self._admin_state.set_dependency_health("database", db_healthy)
                self._admin_state.set_dependency_health("nats", nats_healthy)
                self._admin_state.set_dependency_health("consumer", consumer_healthy)

    async def _refresh_db_health(self, now: datetime, stale_after: int) -> bool:
        try:
            await self.repository.ping()
            self._last_db_success_at = now
            record_dependency_check("database", True)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Dependency check failed dependency=database")
            record_dependency_check("database", False)
        return self._is_recent(self._last_db_success_at, now, stale_after)

    def _refresh_nats_health(self, now: datetime, stale_after: int) -> bool:
        if not (self.settings.enable_consumers or self.settings.enable_background_jobs):
            return True
        healthy = bool(self._nc is not None and self._nc.is_connected)
        if healthy:
            self._last_nats_success_at = now
        record_dependency_check("nats", healthy)
        return self._is_recent(self._last_nats_success_at, now, stale_after)

    def _refresh_consumer_health(self, now: datetime, stale_after: int) -> bool:
        if not self.settings.enable_consumers:
            set_consumer_activity_age(0.0)
            return True
        if self._last_consumer_activity_at is None:
            set_consumer_activity_age(float(stale_after))
            return False
        age = (now - self._last_consumer_activity_at).total_seconds()
        set_consumer_activity_age(age)
        return age <= stale_after

    @staticmethod
    def _is_recent(timestamp: datetime | None, now: datetime, stale_after: int) -> bool:
        if timestamp is None:
            return False
        return (now - timestamp).total_seconds() <= stale_after

    def _published_at(self, message: Msg) -> datetime | None:
        metadata = getattr(message, "metadata", None)
        published_at = getattr(metadata, "timestamp", None)
        if published_at is None:
            return None
        if published_at.tzinfo is None:
            return published_at.replace(tzinfo=UTC)
        return published_at.astimezone(UTC)

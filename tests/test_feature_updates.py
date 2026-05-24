from __future__ import annotations

from datetime import UTC, datetime

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from google.protobuf.message import DecodeError

from app.config import settings
from app.domain import ContentSnapshot, NormalizedEvent
from app.models import MLItemFeature, MLUserProfile
from app.services.feature_updates import FeatureUpdateService
from app.services.normalizer import NormalizedEnvelope


class _NoopRepository:
    pass


class _FailingContentClient:
    async def batch_get_contents_by_ids(self, _content_ids):
        raise ConnectError(Code.UNAVAILABLE, "content service unavailable")


class _FailingGigClient:
    async def batch_get_gig_fields_by_content_ids(self, _content_ids):
        raise DecodeError("bad gig response")

    async def batch_get_gigs_by_gig_ids(self, _gig_ids):
        raise DecodeError("bad gig response")


class _NoopEmbeddingProvider:
    pass


def _service() -> FeatureUpdateService:
    return FeatureUpdateService(
        settings,
        _NoopRepository(),
        _FailingContentClient(),
        _FailingGigClient(),
        _NoopEmbeddingProvider(),
    )


def _event(action_label: str, *, content_id: str | None = "content-1") -> NormalizedEvent:
    return NormalizedEvent(
        source_subject="vihi.interaction.engagement.events.v1",
        source_event_id=f"event-{action_label}",
        source_event_type=f"interaction.{action_label}",
        occurred_at=datetime(2026, 5, 25, tzinfo=UTC),
        user_id="user-1",
        actor_id="user-1",
        creator_id=None,
        content_id=content_id,
        gig_id=None,
        session_id="session-1",
        view_id="view-1",
        action_label=action_label,
        action_value=1.0,
        metadata={"watch_time_ms": "5000"} if action_label == "view_completed" else {},
    )


@pytest.mark.asyncio
async def test_optional_content_enrichment_failure_is_non_fatal() -> None:
    envelope = NormalizedEnvelope(event=_event("view_counted"))

    enriched = await _service().enrich_envelope(envelope)

    assert enriched.event.content_id == "content-1"
    assert enriched.content_snapshot is None


@pytest.mark.asyncio
async def test_optional_gig_enrichment_failure_is_non_fatal() -> None:
    snapshot = ContentSnapshot(
        content_id="content-1",
        creator_id="creator-1",
        content_type="video_post",
        state="live",
        visibility="public",
    )
    envelope = NormalizedEnvelope(event=_event("view_counted"), content_snapshot=snapshot)

    enriched = await _service().enrich_envelope(envelope)

    assert enriched.content_snapshot is snapshot


def test_first_view_completed_profile_update_handles_unflushed_defaults() -> None:
    service = _service()
    profile = MLUserProfile(user_id="user-1")

    service._apply_profile_total_updates(profile, _event("view_completed"))
    service._recompute_profile_tendencies(profile)

    assert profile.total_completions == 1
    assert profile.avg_watch_time_seconds == 5.0
    assert profile.completion_tendency == 1.0


def test_first_behavior_skip_profile_update_handles_unflushed_defaults() -> None:
    service = _service()
    profile = MLUserProfile(user_id="user-1")

    service._apply_profile_total_updates(profile, _event("behavior_skip"))
    service._recompute_profile_tendencies(profile)

    assert profile.total_skips == 1
    assert profile.completion_tendency == 0.0


def test_first_view_counted_profile_update_handles_unflushed_defaults() -> None:
    service = _service()
    profile = MLUserProfile(user_id="user-1")

    service._apply_profile_total_updates(profile, _event("view_counted"))
    service._recompute_profile_tendencies(profile)

    assert profile.total_views == 1
    assert profile.completion_tendency == 0.0


def test_item_score_recompute_handles_partial_none_counters() -> None:
    service = _service()
    item = MLItemFeature(content_id="content-1")
    item.total_view_count = 10
    item.total_like_count = None
    item.total_view_completion_count = None

    service._recompute_item_scores(item)

    assert item.quality_score == 0.0
    assert item.conversion_score == 0.0

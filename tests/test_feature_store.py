from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy.dialects.postgresql import UUID as PGUUID

from app.config import settings
from app.model_defaults import (
    normalize_candidate_stat_defaults,
    normalize_item_feature_defaults,
    normalize_user_profile_defaults,
)
from app.models import MLCandidateStat, MLConsumerDeadLetter, MLItemFeature, MLUserItemEvent, MLUserProfile
from app.repositories.feature_store import FeatureStoreRepository


class _RecordingSession:
    def __init__(self) -> None:
        self.calls = []

    async def execute(self, statement, params=None):
        self.calls.append((str(statement), params))


@pytest.mark.asyncio
async def test_ensure_event_partition_uses_literal_bounds() -> None:
    repo = FeatureStoreRepository(settings)
    session = _RecordingSession()

    await repo.ensure_event_partition(session, datetime(2026, 4, 27, 18, 54, tzinfo=UTC))

    assert len(session.calls) == 1
    statement, params = session.calls[0]
    assert params is None
    assert "ml_user_item_events_2026_04" in statement
    assert "FOR VALUES FROM ('2026-04-01T00:00:00+00:00')" in statement
    assert "TO ('2026-05-01T00:00:00+00:00')" in statement


def test_user_item_event_row_id_matches_uuid_schema() -> None:
    column_type = MLUserItemEvent.__table__.c.event_row_id.type

    assert isinstance(column_type, PGUUID)
    assert column_type.as_uuid is True

    assert MLUserItemEvent.__table__.c.event_row_id.default.is_callable is True
    assert MLUserItemEvent.__table__.c.event_row_id.default.arg.__name__ == "uuid4"


def test_embedding_job_id_matches_uuid_schema() -> None:
    from app.models import MLEmbeddingJob

    column_type = MLEmbeddingJob.__table__.c.id.type

    assert isinstance(column_type, PGUUID)
    assert column_type.as_uuid is True

    assert MLEmbeddingJob.__table__.c.id.default.is_callable is True
    assert MLEmbeddingJob.__table__.c.id.default.arg.__name__ == "uuid4"


def test_consumer_dead_letter_id_matches_uuid_schema() -> None:
    column_type = MLConsumerDeadLetter.__table__.c.id.type

    assert isinstance(column_type, PGUUID)
    assert column_type.as_uuid is True

    assert MLConsumerDeadLetter.__table__.c.id.default.is_callable is True
    assert MLConsumerDeadLetter.__table__.c.id.default.arg.__name__ == "uuid4"


def test_new_orm_defaults_are_materialized_before_flush() -> None:
    profile = normalize_user_profile_defaults(MLUserProfile(user_id="user-1"))
    item = normalize_item_feature_defaults(MLItemFeature(content_id="content-1"))
    stat = normalize_candidate_stat_defaults(MLCandidateStat(content_id="content-1", stats_window="7d"))

    assert profile.creator_affinities == {}
    assert profile.total_completions == 0
    assert profile.avg_watch_time_seconds == 0.0
    assert item.hashtags == []
    assert item.total_view_count == 0
    assert item.quality_score == 0.0
    assert stat.view_count == 0
    assert stat.engagement_score == 0.0


def test_existing_none_defaults_are_coalesced() -> None:
    profile = MLUserProfile(user_id="user-1")
    profile.total_views = None
    profile.creator_affinities = None
    item = MLItemFeature(content_id="content-1")
    item.total_view_count = None
    item.hashtags = None
    stat = MLCandidateStat(content_id="content-1", stats_window="7d")
    stat.view_count = None

    normalize_user_profile_defaults(profile)
    normalize_item_feature_defaults(item)
    normalize_candidate_stat_defaults(stat)

    assert profile.total_views == 0
    assert profile.creator_affinities == {}
    assert item.total_view_count == 0
    assert item.hashtags == []
    assert stat.view_count == 0


class _CandidateStatSession:
    def __init__(self) -> None:
        self.rows = {}

    async def get(self, _model, identity):
        return self.rows.get((identity["content_id"], identity["stats_window"]))

    def add(self, row) -> None:
        self.rows[(row.content_id, row.stats_window)] = row


@pytest.mark.asyncio
async def test_increment_candidate_stats_initializes_new_rows() -> None:
    repo = FeatureStoreRepository(settings)
    session = _CandidateStatSession()

    await repo.increment_candidate_stats(
        session,
        "content-1",
        {"view_count": 1, "like_count": 1},
    )

    for window in ("1d", "7d", "30d"):
        row = session.rows[("content-1", window)]
        assert row.view_count == 1
        assert row.like_count == 1
        assert row.skip_count == 0
        assert row.engagement_score == 0.0

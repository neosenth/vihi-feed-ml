from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy.dialects.postgresql import UUID as PGUUID

from app.config import settings
from app.models import MLUserItemEvent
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

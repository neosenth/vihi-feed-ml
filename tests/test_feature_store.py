from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.config import settings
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

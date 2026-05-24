from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import pytest

from app.config import settings
from app.domain import NormalizedEvent
from app.models import MLConsumerDeadLetter
from app.services.maintenance import FeatureMaintenanceService
from app.services.normalizer import NormalizedEnvelope
from app.services.runtime import FeedMLRuntime


def _event() -> NormalizedEvent:
    return NormalizedEvent(
        source_subject="vihi.interaction.engagement.events.v1",
        source_event_id="event-1",
        source_event_type="interaction.view.counted",
        occurred_at=datetime(2026, 5, 25, tzinfo=UTC),
        user_id="user-1",
        actor_id="user-1",
        creator_id=None,
        content_id="content-1",
        gig_id=None,
        session_id="session-1",
        view_id="view-1",
        action_label="view_counted",
        action_value=1.0,
        metadata={},
    )


class _FailingFeatureUpdates:
    async def enrich_envelope(self, envelope):
        return envelope

    async def apply_envelope(self, _session, _envelope, _raw_payload_hash):
        raise RuntimeError("database write failed")


class _SuccessfulFeatureUpdates:
    def __init__(self) -> None:
        self.applied = 0

    async def enrich_envelope(self, envelope):
        return envelope

    async def apply_envelope(self, _session, _envelope, _raw_payload_hash):
        self.applied += 1
        return True


class _Normalizer:
    def normalize(self, **_kwargs):
        return NormalizedEnvelope(event=_event())


class _DeadLetterRepository:
    def __init__(self) -> None:
        self.saved = []

    async def save_consumer_dead_letter(self, _session, **kwargs):
        self.saved.append(kwargs)


class _RuntimeMessage:
    def __init__(self, attempts: int) -> None:
        self.data = b'{"id":"event-1"}'
        self.metadata = type("Metadata", (), {"num_delivered": attempts})()
        self.acked = False
        self.naked = False
        self.nak_delay = None

    async def ack(self):
        self.acked = True

    async def nak(self, delay=None):
        self.naked = True
        self.nak_delay = delay


@asynccontextmanager
async def _session_scope():
    yield object()


@pytest.mark.asyncio
async def test_max_attempt_failure_writes_dead_letter_before_ack(monkeypatch) -> None:
    monkeypatch.setattr("app.services.runtime.session_scope", _session_scope)
    repo = _DeadLetterRepository()
    runtime = FeedMLRuntime(
        settings,
        repo,
        _Normalizer(),
        _FailingFeatureUpdates(),
        maintenance=None,
        embedding_provider=None,
    )
    message = _RuntimeMessage(attempts=settings.nats_max_delivery_attempts)

    await runtime._process_message("vihi.interaction.engagement.events.v1", message)

    assert message.acked is True
    assert message.naked is False
    assert len(repo.saved) == 1
    assert repo.saved[0]["subject"] == "vihi.interaction.engagement.events.v1"
    assert repo.saved[0]["attempts"] == settings.nats_max_delivery_attempts


class _ReplaySession:
    def __init__(self, row: MLConsumerDeadLetter) -> None:
        self.row = row

    async def get(self, _model, _id, with_for_update=False):
        return self.row


class _ReplayRepository:
    def __init__(self, row: MLConsumerDeadLetter) -> None:
        self.row = row

    async def list_dead_letters(self, _session, **_kwargs):
        return [self.row]

    def mark_dead_letter_replaying(self, row):
        row.status = "replaying"
        row.replay_count = (row.replay_count or 0) + 1
        row.last_replayed_at = datetime.now(tz=UTC)

    def mark_dead_letter_resolved(self, row):
        row.status = "resolved"
        row.resolved_at = datetime.now(tz=UTC)

    def mark_dead_letter_failed(self, row, error):
        row.status = "pending"
        row.error_class = error.__class__.__name__


def _dead_letter_row() -> MLConsumerDeadLetter:
    payload = {
        "id": "event-1",
        "type": "interaction.view.counted",
        "time": "2026-05-25T00:00:00Z",
        "data": {
            "content_id": "content-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "view_id": "view-1",
        },
    }
    return MLConsumerDeadLetter(
        id=uuid.uuid4(),
        subject="vihi.interaction.engagement.events.v1",
        payload_hash="hash-1",
        payload=json.dumps(payload).encode("utf-8"),
        error_class="RuntimeError",
        error_message="database write failed",
        attempts=5,
        status="pending",
    )


@pytest.mark.asyncio
async def test_dead_letter_replay_processes_successfully_after_fix(monkeypatch) -> None:
    row = _dead_letter_row()
    feature_updates = _SuccessfulFeatureUpdates()

    @asynccontextmanager
    async def replay_session_scope():
        yield _ReplaySession(row)

    monkeypatch.setattr("app.services.maintenance.session_scope", replay_session_scope)
    maintenance = FeatureMaintenanceService(
        settings,
        _ReplayRepository(row),
        content_client=None,
        gig_client=None,
        feature_updates=feature_updates,
    )

    result = await maintenance.replay_dead_letters(limit=10)

    assert result == {"resolved": 1, "failed": 0, "malformed": 0}
    assert row.status == "resolved"
    assert feature_updates.applied == 1

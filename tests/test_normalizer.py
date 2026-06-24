from __future__ import annotations

import json

from app.services.normalizer import EventNormalizer


def test_normalize_interaction_behavioral_event_includes_view_id() -> None:
    payload = {
        "specversion": "1.0",
        "type": "interaction.behavioral",
        "source": "test",
        "id": "evt-1",
        "time": "2026-04-08T12:00:00Z",
        "data": {
            "content_id": "content-1",
            "user_id": "user-1",
            "session_id": "session-1",
            "view_id": "view-1",
            "behavior_type": "profile_tap",
            "playback_position_ms": 1200,
            "metadata": {"target_user_id": "creator-1"},
        },
    }

    envelope = EventNormalizer().normalize(
        subject="vihi.interaction.engagement.events.v1",
        payload=json.dumps(payload).encode("utf-8"),
        published_at=None,
    )

    assert envelope is not None
    assert envelope.event.action_label == "behavior_profile_tap"
    assert envelope.event.view_id == "view-1"
    assert envelope.event.metadata["target_user_id"] == "creator-1"
    assert envelope.event.metadata["playback_position_ms"] == "1200"


def test_normalize_content_event_creates_snapshot() -> None:
    payload = {
        "specversion": "1.0",
        "type": "content.updated",
        "source": "test",
        "id": "evt-2",
        "time": "2026-04-08T12:00:00Z",
        "data": {
            "content_id": "content-1",
            "creator_id": "creator-1",
            "content_type": "video",
            "state": "live",
            "visibility": "public",
            "caption": "hello",
            "updated_at_unix_ms": 1712577600000,
        },
    }

    envelope = EventNormalizer().normalize(
        subject="vihi.content.events.v1",
        payload=json.dumps(payload).encode("utf-8"),
        published_at=None,
    )

    assert envelope is not None
    assert envelope.event.action_label == "content_updated"
    assert envelope.content_snapshot is not None
    assert envelope.content_snapshot.content_id == "content-1"

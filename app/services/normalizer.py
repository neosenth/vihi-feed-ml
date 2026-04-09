"""Subject-aware event normalization for the Feed ML service."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Dict, Optional

from app.domain import ContentSnapshot, GigMappingSnapshot, NormalizedEvent


def _parse_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=UTC)
    if isinstance(value, str):
        try:
            normalized = value.replace("Z", "+00:00")
            return datetime.fromisoformat(normalized).astimezone(UTC)
        except ValueError:
            return None
    return None


def _to_str_map(value: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key, raw in value.items():
        if raw is None:
            continue
        if isinstance(raw, bool):
            out[key] = "true" if raw else "false"
        elif isinstance(raw, (str, int, float)):
            out[key] = str(raw)
        elif isinstance(raw, list):
            out[key] = json.dumps(raw, separators=(",", ":"))
        elif isinstance(raw, dict):
            out[key] = json.dumps(raw, separators=(",", ":"))
    return out


def payload_hash(payload: bytes) -> str:
    """Stable payload hash for dedupe diagnostics."""

    return sha256(payload).hexdigest()


@dataclass(slots=True)
class NormalizedEnvelope:
    """Normalized output for one message."""

    event: NormalizedEvent
    content_snapshot: Optional[ContentSnapshot] = None
    gig_mapping: Optional[GigMappingSnapshot] = None


class EventNormalizer:
    """Normalizes upstream events into ML-friendly canonical shapes."""

    def normalize(
        self,
        *,
        subject: str,
        payload: bytes,
        published_at: Optional[datetime],
    ) -> Optional[NormalizedEnvelope]:
        if subject.endswith("gig.events.v1"):
            return self._normalize_gig(subject=subject, payload=payload, published_at=published_at)
        return self._normalize_cloudevent(subject=subject, payload=payload, published_at=published_at)

    def _normalize_cloudevent(
        self,
        *,
        subject: str,
        payload: bytes,
        published_at: Optional[datetime],
    ) -> Optional[NormalizedEnvelope]:
        envelope = json.loads(payload.decode("utf-8"))
        event_type = str(envelope.get("type") or "").strip()
        event_id = str(envelope.get("id") or "").strip()
        data = envelope.get("data") or {}
        if isinstance(data, str):
            data = json.loads(data)
        occurred_at = _parse_datetime(envelope.get("time")) or published_at or datetime.now(tz=UTC)

        if subject.endswith("interaction.engagement.events.v1"):
            return self._normalize_interaction(subject, event_id, event_type, occurred_at, data)
        if subject.endswith("content.events.v1"):
            return self._normalize_content(subject, event_id, event_type, occurred_at, data)
        if subject.endswith("user.events.v1"):
            return self._normalize_user(subject, event_id, event_type, occurred_at, data)
        return None

    def _normalize_interaction(
        self,
        subject: str,
        event_id: str,
        event_type: str,
        occurred_at: datetime,
        data: Dict[str, Any],
    ) -> Optional[NormalizedEnvelope]:
        content_id = data.get("content_id")
        user_id = data.get("user_id")
        actor_id = user_id
        action_label = {
            "interaction.view.started": "view_started",
            "interaction.view.counted": "view_counted",
            "interaction.view.completed": "view_completed",
            "interaction.like.created": "like_added",
            "interaction.like.deleted": "like_removed",
            "interaction.comment.created": "comment_created",
            "interaction.comment.deleted": "comment_deleted",
            "interaction.share.created": "share_created",
            "interaction.bookmark.created": "bookmark_added",
            "interaction.bookmark.deleted": "bookmark_removed",
        }.get(event_type)
        metadata: Dict[str, str] = {}
        action_value: Optional[float] = None

        if event_type == "interaction.behavioral":
            behavior_type = str(data.get("behavior_type") or "").strip()
            action_label = f"behavior_{behavior_type}" if behavior_type else None
            action_value = 1.0
            metadata = _to_str_map(data.get("metadata") or {})
            if position := data.get("playback_position_ms"):
                metadata["playback_position_ms"] = str(position)
        elif event_type == "interaction.view.completed":
            action_value = float(data.get("watch_percentage") or 0.0)
            metadata = _to_str_map(
                {
                    "watch_time_ms": data.get("watch_time_ms"),
                    "watch_percentage": data.get("watch_percentage"),
                    "replay_count": data.get("replay_count"),
                    "loop_count": data.get("loop_count"),
                    "exit_reason": data.get("exit_reason"),
                }
            )
        elif action_label:
            action_value = 1.0
            metadata = _to_str_map(
                {
                    "like_count": data.get("like_count"),
                    "comment_count": data.get("comment_count"),
                    "share_count": data.get("share_count"),
                    "bookmark_count": data.get("bookmark_count"),
                    "platform": data.get("platform"),
                    "parent_id": data.get("parent_id"),
                    "recipient_id": data.get("recipient_id"),
                }
            )

        if action_label is None:
            return None

        return NormalizedEnvelope(
            event=NormalizedEvent(
                source_subject=subject,
                source_event_id=event_id,
                source_event_type=event_type,
                occurred_at=occurred_at,
                user_id=user_id,
                actor_id=actor_id,
                creator_id=None,
                content_id=content_id,
                gig_id=None,
                session_id=data.get("session_id"),
                view_id=data.get("view_id"),
                action_label=action_label,
                action_value=action_value,
                metadata=metadata,
            )
        )

    def _normalize_content(
        self,
        subject: str,
        event_id: str,
        event_type: str,
        occurred_at: datetime,
        data: Dict[str, Any],
    ) -> Optional[NormalizedEnvelope]:
        action_label = {
            "content.updated": "content_updated",
            "content.published": "content_published",
            "content.archived": "content_archived",
            "content.tombstoned": "content_tombstoned",
            "content.hero_media_changed": "content_hero_media_changed",
            "content.gig_extension_updated": "content_gig_extension_updated",
        }.get(event_type)
        if action_label is None:
            return None

        snapshot = ContentSnapshot(
            content_id=str(data.get("content_id") or ""),
            creator_id=str(data.get("creator_id") or ""),
            content_type=str(data.get("content_type") or ""),
            state=str(data.get("state") or ""),
            visibility=str(data.get("visibility") or ""),
            caption=str(data.get("caption") or ""),
            gig_id=data.get("gig_id"),
            gig_status=data.get("gig_status"),
            hero_media_asset_id=data.get("hero_media_asset_id"),
            hls_url=data.get("hls_url"),
            thumbnail_url=data.get("thumbnail_url"),
            updated_at=_parse_datetime(data.get("updated_at_unix_ms") / 1000 if data.get("updated_at_unix_ms") else None),
        )
        mapping = GigMappingSnapshot(
            gig_id=snapshot.gig_id or "",
            content_id=snapshot.content_id or None,
            client_id=snapshot.creator_id or None,
            hired_user_id=None,
            latest_status=snapshot.gig_status,
            creator_id=snapshot.creator_id or None,
        ) if snapshot.gig_id else None

        return NormalizedEnvelope(
            event=NormalizedEvent(
                source_subject=subject,
                source_event_id=event_id,
                source_event_type=event_type,
                occurred_at=occurred_at,
                user_id=snapshot.creator_id,
                actor_id=snapshot.creator_id,
                creator_id=snapshot.creator_id,
                content_id=snapshot.content_id,
                gig_id=snapshot.gig_id,
                session_id=None,
                view_id=None,
                action_label=action_label,
                action_value=1.0,
                metadata=_to_str_map(
                    {
                        "content_type": snapshot.content_type,
                        "state": snapshot.state,
                        "visibility": snapshot.visibility,
                        "processing_status": data.get("processing_status"),
                        "gig_status": snapshot.gig_status,
                    }
                ),
            ),
            content_snapshot=snapshot,
            gig_mapping=mapping,
        )

    def _normalize_user(
        self,
        subject: str,
        event_id: str,
        event_type: str,
        occurred_at: datetime,
        data: Dict[str, Any],
    ) -> Optional[NormalizedEnvelope]:
        action_label = {
            "vihi.user.follow.created": "follow_created",
            "vihi.user.unfollow.created": "follow_removed",
            "user.discovery_settings.updated": "discovery_settings_updated",
        }.get(event_type)
        if action_label is None:
            return None
        return NormalizedEnvelope(
            event=NormalizedEvent(
                source_subject=subject,
                source_event_id=event_id,
                source_event_type=event_type,
                occurred_at=occurred_at,
                user_id=data.get("follower_id") or data.get("user_id"),
                actor_id=data.get("follower_id") or data.get("user_id"),
                creator_id=data.get("following_id"),
                content_id=None,
                gig_id=None,
                session_id=None,
                view_id=None,
                action_label=action_label,
                action_value=1.0,
                metadata=_to_str_map(data),
            )
        )

    def _normalize_gig(
        self,
        *,
        subject: str,
        payload: bytes,
        published_at: Optional[datetime],
    ) -> Optional[NormalizedEnvelope]:
        data = json.loads(payload.decode("utf-8"))
        raw_event_type = str(data.get("event") or "").strip()
        if not raw_event_type:
            return None
        action_label = {
            "gig.created": "gig_created",
            "gig.updated": "gig_updated",
            "gig.quote.placed": "gig_quote_placed",
            "gig.quote.withdrawn": "gig_quote_withdrawn",
            "gig.quote.accepted": "gig_quote_accepted",
            "gig.quote.rejected": "gig_quote_rejected",
            "gig.hired": "gig_hired",
            "gig.completed": "gig_completed",
            "gig.cancelled": "gig_cancelled",
        }.get(raw_event_type)
        if action_label is None:
            return None

        actor_id: Optional[str]
        if raw_event_type in {"gig.quote.placed", "gig.quote.withdrawn"}:
            actor_id = data.get("quoter_id")
        elif raw_event_type in {"gig.created", "gig.updated", "gig.cancelled", "gig.quote.accepted", "gig.hired"}:
            actor_id = data.get("client_id")
        elif raw_event_type == "gig.completed":
            actor_id = data.get("hired_user_id") or data.get("client_id")
        else:
            actor_id = data.get("client_id")

        occurred_at = published_at or datetime.now(tz=UTC)
        metadata = _to_str_map(
            {
                "quote_id": data.get("quote_id"),
                "conversation_id": data.get("conversation_id"),
                "amount": data.get("amount"),
                "quota_refunded": data.get("quota_refunded"),
                "cancelled_by": data.get("cancelled_by"),
                "rejected_quoter_ids": data.get("rejected_quoter_ids"),
            }
        )
        mapping = GigMappingSnapshot(
            gig_id=str(data.get("gig_id") or ""),
            content_id=data.get("content_id"),
            client_id=data.get("client_id"),
            hired_user_id=data.get("hired_user_id"),
            latest_status=raw_event_type.removeprefix("gig."),
            creator_id=data.get("client_id"),
        )
        unresolved_reason = None
        if not mapping.content_id:
            unresolved_reason = "missing_content_id"

        return NormalizedEnvelope(
            event=NormalizedEvent(
                source_subject=subject,
                source_event_id=str(data.get("event_id") or f"{mapping.gig_id}:{raw_event_type}"),
                source_event_type=raw_event_type,
                occurred_at=occurred_at,
                user_id=actor_id,
                actor_id=actor_id,
                creator_id=data.get("client_id"),
                content_id=data.get("content_id"),
                gig_id=mapping.gig_id,
                session_id=None,
                view_id=None,
                action_label=action_label,
                action_value=1.0,
                metadata=metadata,
                unresolved_reason=unresolved_reason,
            ),
            gig_mapping=mapping if mapping.gig_id else None,
        )

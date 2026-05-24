"""Client for InternalContentService."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Dict, Iterable

from content.v1 import content_pb2
from content.v1.content_connect import InternalContentServiceClient
from gig.v1 import gig_pb2

from app.clients._internal import internal_service_headers
from app.config import Settings
from app.domain import ContentSnapshot


def _unix_to_datetime(value: int) -> datetime | None:
    if value <= 0:
        return None
    if value > 10_000_000_000:
        value = value / 1000
    return datetime.fromtimestamp(value, tz=UTC)


def _localized_text(value) -> str:
    if value is None:
        return ""
    return getattr(value, "display_text", "") or getattr(value, "source_text", "") or ""


def _gig_urgency_name(value: int | None) -> str | None:
    if not value:
        return None
    try:
        return gig_pb2.GigUrgency.Name(value).lower().replace("gig_urgency_", "")
    except ValueError:
        return None


class ContentClient:
    """Thin async client for content enrichment."""

    def __init__(self, settings: Settings):
        self._headers = internal_service_headers(settings)
        self.client = InternalContentServiceClient(
            settings.content_service_url,
            grpc=True,
            timeout_ms=settings.connect_timeout_ms,
        )

    async def batch_get_contents_by_ids(self, content_ids: Iterable[str]) -> Dict[str, ContentSnapshot]:
        ids = [value for value in content_ids if value]
        if not ids:
            return {}
        response = await self.client.batch_get_contents_by_ids(
            content_pb2.BatchGetContentsByIdsRequest(content_ids=ids),
            headers=self._headers,
        )
        items: Dict[str, ContentSnapshot] = {}
        for item in response.items:
            has_location = item.HasField("location")
            has_gig = item.HasField("gig")
            location = item.location if has_location else None
            gig = item.gig if has_gig else None
            items[item.content_id] = ContentSnapshot(
                content_id=item.content_id,
                creator_id=item.creator_id,
                content_type=content_pb2.ContentType.Name(item.content_type).lower().replace("content_type_", ""),
                state=content_pb2.ContentState.Name(item.state).lower().replace("content_state_", ""),
                visibility=content_pb2.ContentVisibility.Name(item.visibility).lower().replace("content_visibility_", ""),
                caption=_localized_text(getattr(item, "body", None)),
                hashtags=list(item.hashtags),
                mentions=list(item.mentions),
                latitude=location.latitude if location else None,
                longitude=location.longitude if location else None,
                place_name=location.place_name or None if location else None,
                place_id=location.place_id or None if location else None,
                location_name=gig.location_name or None if gig else None,
                hero_media_asset_id=item.hero_media.media_asset_id or None,
                hls_url=item.hero_media.hls_url or None,
                thumbnail_url=item.hero_media.thumbnail_url or None,
                gig_id=gig.gig_id or None if gig else None,
                gig_title=_localized_text(getattr(gig, "title", None)) or None if gig else None,
                gig_type=None,
                gig_status=gig.gig_status or None if gig else None,
                gig_currency=gig.currency or None if gig else None,
                gig_estimated_price=float(gig.estimated_price) if gig and gig.estimated_price else None,
                gig_accepted_price=float(gig.accepted_price) if gig and gig.accepted_price else None,
                gig_quote_count=gig.quote_count if gig else 0,
                gig_urgency=_gig_urgency_name(gig.urgency) if gig else None,
                created_at=_unix_to_datetime(item.created_at),
                updated_at=_unix_to_datetime(item.updated_at),
                archived_at=_unix_to_datetime(item.archived_at),
                tombstoned_at=_unix_to_datetime(item.tombstoned_at),
            )
        return items

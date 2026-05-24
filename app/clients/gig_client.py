"""Client for InternalGigService."""

from __future__ import annotations

from typing import Dict, Iterable

from gig.v1 import gig_pb2
from gig.v1.gig_connect import InternalGigServiceClient

from app.clients._internal import internal_service_headers
from app.config import Settings
from app.domain import GigMappingSnapshot


def _localized_text(value) -> str:
    if value is None:
        return ""
    return getattr(value, "display_text", "") or getattr(value, "source_text", "") or ""


class GigClient:
    """Thin async client for gig enrichment."""

    def __init__(self, settings: Settings):
        self._headers = internal_service_headers(settings)
        self.client = InternalGigServiceClient(
            settings.gig_service_url,
            grpc=True,
            timeout_ms=settings.connect_timeout_ms,
        )

    async def batch_get_gigs_by_gig_ids(self, gig_ids: Iterable[str]) -> Dict[str, GigMappingSnapshot]:
        ids = [value for value in gig_ids if value]
        if not ids:
            return {}
        response = await self.client.batch_get_gigs_by_gig_ids(
            gig_pb2.BatchGetGigsByGigIdsRequest(gig_ids=ids),
            headers=self._headers,
        )
        items: Dict[str, GigMappingSnapshot] = {}
        for gig_id, item in response.gigs.items():
            client_id = item.client.id if item.HasField("client") else (item.client_id or None)
            status_name = gig_pb2.GigStatus.Name(item.status).lower().replace("gig_status_", "")
            items[gig_id] = GigMappingSnapshot(
                gig_id=gig_id,
                content_id=item.content_id or None,
                client_id=client_id,
                hired_user_id=item.hired_user_id or None,
                latest_status=status_name or None,
                creator_id=client_id,
            )
        return items

    async def batch_get_gigs_by_content_ids(self, content_ids: Iterable[str]) -> Dict[str, GigMappingSnapshot]:
        ids = [value for value in content_ids if value]
        if not ids:
            return {}
        response = await self.client.batch_get_gigs_by_content_ids(
            gig_pb2.BatchGetGigsByContentIdsRequest(content_ids=ids),
            headers=self._headers,
        )
        items: Dict[str, GigMappingSnapshot] = {}
        for content_id, gig in response.gigs.items():
            client_id = gig.client.id if gig.HasField("client") else (gig.client_id or None)
            status_name = gig_pb2.GigStatus.Name(gig.status).lower().replace("gig_status_", "")
            items[content_id] = GigMappingSnapshot(
                gig_id=gig.id,
                content_id=gig.content_id or None,
                client_id=client_id,
                hired_user_id=gig.hired_user_id or None,
                latest_status=status_name or None,
                creator_id=client_id,
            )
        return items

    async def batch_get_gig_fields_by_content_ids(self, content_ids: Iterable[str]) -> Dict[str, Dict[str, object]]:
        """Fetch gig-specific feature fields keyed by content id."""

        ids = [value for value in content_ids if value]
        if not ids:
            return {}
        response = await self.client.batch_get_gigs_by_content_ids(
            gig_pb2.BatchGetGigsByContentIdsRequest(content_ids=ids),
            headers=self._headers,
        )
        items: Dict[str, Dict[str, object]] = {}
        for content_id, gig in response.gigs.items():
            items[content_id] = {
                "gig_id": gig.id or None,
                "gig_type": gig_pb2.GigType.Name(gig.gig_type).lower().replace("gig_type_", "") if gig.gig_type else None,
                "gig_status": gig_pb2.GigStatus.Name(gig.status).lower().replace("gig_status_", "") if gig.status else None,
                "gig_title": _localized_text(getattr(gig, "title", None)) or None,
                "gig_currency": gig.currency or None,
                "gig_estimated_price": float(gig.estimated_price) if gig.estimated_price else None,
                "gig_accepted_price": float(gig.accepted_price) if gig.accepted_price else None,
                "gig_quote_count": int(gig.total_quote_count or 0),
                "gig_urgency": gig_pb2.GigUrgency.Name(gig.urgency).lower().replace("gig_urgency_", "") if gig.urgency else None,
                "location_name": gig.location_name or None,
                "latitude": float(gig.location_lat) if gig.location_lat else None,
                "longitude": float(gig.location_lng) if gig.location_lng else None,
                "client_id": gig.client_id or (gig.client.id if gig.HasField("client") else None),
                "hired_user_id": gig.hired_user_id or None,
            }
        return items

"""Client for InternalUserService."""

from __future__ import annotations

from typing import List

from common.v1 import pagination_pb2
from user.v1 import user_pb2
from user.v1.user_connect import InternalUserServiceClient

from app.clients._internal import internal_service_headers
from app.config import Settings


class UserClient:
    """Thin async client for user enrichment."""

    def __init__(self, settings: Settings):
        self._headers = internal_service_headers(settings)
        self.client = InternalUserServiceClient(
            settings.user_service_url,
            grpc=True,
            timeout_ms=settings.connect_timeout_ms,
        )

    async def get_following(self, user_id: str, *, limit: int, offset: int = 0) -> List[str]:
        page_size = max(1, limit)
        page = max(1, (offset // page_size) + 1)
        response = await self.client.get_following(
            user_pb2.GetFollowingRequest(
                user_id=user_id,
                pagination=pagination_pb2.PaginationRequest(page=page, page_size=page_size),
            ),
            headers=self._headers,
        )
        return [item.id for item in response.following]

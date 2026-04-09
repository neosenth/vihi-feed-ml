"""Client for InternalUserService."""

from __future__ import annotations

from typing import List

from common.v1 import pagination_pb2
from user.v1 import user_pb2
from user.v1.user_connect import InternalUserServiceClient

from app.config import Settings


class UserClient:
    """Thin async client for user enrichment."""

    def __init__(self, settings: Settings):
        self.client = InternalUserServiceClient(
            settings.user_service_url,
            grpc=True,
            timeout_ms=settings.connect_timeout_ms,
        )

    async def get_following(self, user_id: str, *, limit: int, offset: int = 0) -> List[str]:
        response = await self.client.get_following(
            user_pb2.GetFollowingRequest(
                user_id=user_id,
                pagination=pagination_pb2.PaginationRequest(limit=limit, offset=offset),
            )
        )
        return [item.id for item in response.following]

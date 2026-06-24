from __future__ import annotations

from types import SimpleNamespace
from importlib.metadata import version

import pytest

from content.v1 import content_pb2

from app.clients.content_client import ContentClient
from app.clients.user_client import UserClient
from app.config import settings


class _HeaderCapturingContentStub:
    last_headers = None

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def batch_get_contents_by_ids(self, _request, *, headers=None, timeout_ms=None):
        type(self).last_headers = headers
        return SimpleNamespace(items=[])


class _HeaderCapturingUserStub:
    last_headers = None
    last_request = None

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def get_following(self, _request, *, headers=None, timeout_ms=None):
        type(self).last_headers = headers
        type(self).last_request = _request
        return SimpleNamespace(following=[])


class _ParsingContentStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def batch_get_contents_by_ids(self, _request, *, headers=None, timeout_ms=None):
        response = content_pb2.BatchGetContentsByIdsResponse()
        item = response.items.add()
        item.content_id = "content-1"
        item.creator_id = "creator-1"
        item.content_type = content_pb2.CONTENT_TYPE_VIDEO_POST
        item.state = content_pb2.CONTENT_STATE_LIVE
        item.visibility = content_pb2.CONTENT_VISIBILITY_PUBLIC
        item.body.display_text = "A great video"
        item.hashtags.append("photo")
        item.mentions.append("creator")
        item.location.latitude = 12.9
        item.location.longitude = 77.6
        item.location.place_name = "Bengaluru"
        item.hero_media.media_asset_id = "asset-1"
        item.hero_media.hls_url = "https://media.example/video.m3u8"
        item.created_at = 1779667200
        item.updated_at = 1779667300000
        return response


@pytest.mark.asyncio
async def test_content_client_sends_internal_service_header(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.content_client.InternalContentServiceClient", _HeaderCapturingContentStub)

    client = ContentClient(settings)
    await client.batch_get_contents_by_ids(["content-1"])

    assert _HeaderCapturingContentStub.last_headers == {"X-Service-Name": settings.service_name}


@pytest.mark.asyncio
async def test_user_client_sends_internal_service_header(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.user_client.InternalUserServiceClient", _HeaderCapturingUserStub)

    client = UserClient(settings)
    await client.get_following("user-1", limit=10, offset=20)

    assert _HeaderCapturingUserStub.last_headers == {"X-Service-Name": settings.service_name}
    assert _HeaderCapturingUserStub.last_request.pagination.page == 3
    assert _HeaderCapturingUserStub.last_request.pagination.page_size == 10


def test_generated_sdk_import_version_smoke() -> None:
    assert version("vihi-api") == "0.0.195"
    assert "items" in content_pb2.BatchGetContentsByIdsResponse.DESCRIPTOR.fields_by_name


@pytest.mark.asyncio
async def test_content_batch_response_parsing(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.content_client.InternalContentServiceClient", _ParsingContentStub)

    client = ContentClient(settings)
    snapshots = await client.batch_get_contents_by_ids(["content-1"])

    snapshot = snapshots["content-1"]
    assert snapshot.creator_id == "creator-1"
    assert snapshot.content_type == "video_post"
    assert snapshot.state == "live"
    assert snapshot.visibility == "public"
    assert snapshot.hashtags == ["photo"]
    assert snapshot.latitude == pytest.approx(12.9)
    assert snapshot.place_name == "Bengaluru"
    assert snapshot.created_at is not None
    assert snapshot.created_at.year == 2026
    assert snapshot.updated_at is not None
    assert snapshot.updated_at.year == 2026

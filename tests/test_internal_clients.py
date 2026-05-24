from __future__ import annotations

from types import SimpleNamespace
from importlib.metadata import version

import pytest

from content.v1 import content_pb2
from gig.v1 import gig_pb2

from app.clients.content_client import ContentClient
from app.clients.gig_client import GigClient
from app.clients.user_client import UserClient
from app.config import settings


class _HeaderCapturingContentStub:
    last_headers = None

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def batch_get_contents_by_ids(self, _request, *, headers=None, timeout_ms=None):
        type(self).last_headers = headers
        return SimpleNamespace(items=[])


class _HeaderCapturingGigStub:
    last_headers = None

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def batch_get_gigs_by_gig_ids(self, _request, *, headers=None, timeout_ms=None):
        type(self).last_headers = headers
        return SimpleNamespace(gigs={})

    async def batch_get_gigs_by_content_ids(self, _request, *, headers=None, timeout_ms=None):
        type(self).last_headers = headers
        return SimpleNamespace(gigs={})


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
        item.content_type = content_pb2.CONTENT_TYPE_GIG_POST
        item.state = content_pb2.CONTENT_STATE_LIVE
        item.visibility = content_pb2.CONTENT_VISIBILITY_PUBLIC
        item.body.display_text = "Need a photographer"
        item.hashtags.append("photo")
        item.mentions.append("creator")
        item.location.latitude = 12.9
        item.location.longitude = 77.6
        item.location.place_name = "Bengaluru"
        item.hero_media.media_asset_id = "asset-1"
        item.hero_media.hls_url = "https://media.example/video.m3u8"
        item.gig.gig_id = "gig-1"
        item.gig.title.display_text = "Photography"
        item.gig.gig_status = "open"
        item.gig.currency = "INR"
        item.gig.estimated_price = 1000
        item.gig.quote_count = 2
        item.gig.urgency = gig_pb2.GIG_URGENCY_URGENT
        item.created_at = 1779667200
        item.updated_at = 1779667300000
        return response


class _ParsingGigStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass

    async def batch_get_gigs_by_gig_ids(self, _request, *, headers=None, timeout_ms=None):
        response = gig_pb2.BatchGetGigsByGigIdsResponse()
        gig = response.gigs["gig-1"]
        gig.id = "gig-1"
        gig.content_id = "content-1"
        gig.client_id = "client-1"
        gig.status = gig_pb2.GIG_STATUS_OPEN
        gig.hired_user_id = "worker-1"
        return response

    async def batch_get_gigs_by_content_ids(self, _request, *, headers=None, timeout_ms=None):
        response = gig_pb2.BatchGetGigsByContentIdsResponse()
        gig = response.gigs["content-1"]
        gig.id = "gig-1"
        gig.content_id = "content-1"
        gig.client_id = "client-1"
        gig.title.display_text = "Photography"
        gig.gig_type = gig_pb2.GIG_TYPE_ONSITE
        gig.status = gig_pb2.GIG_STATUS_OPEN
        gig.currency = "INR"
        gig.estimated_price = 1000
        gig.accepted_price = 900
        gig.total_quote_count = 2
        gig.urgency = gig_pb2.GIG_URGENCY_HIGH_PRIORITY
        gig.location_name = "Bengaluru"
        gig.location_lat = 12.9
        gig.location_lng = 77.6
        return response


@pytest.mark.asyncio
async def test_content_client_sends_internal_service_header(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.content_client.InternalContentServiceClient", _HeaderCapturingContentStub)

    client = ContentClient(settings)
    await client.batch_get_contents_by_ids(["content-1"])

    assert _HeaderCapturingContentStub.last_headers == {"X-Service-Name": settings.service_name}


@pytest.mark.asyncio
async def test_gig_client_sends_internal_service_header(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.gig_client.InternalGigServiceClient", _HeaderCapturingGigStub)

    client = GigClient(settings)
    await client.batch_get_gigs_by_gig_ids(["gig-1"])
    assert _HeaderCapturingGigStub.last_headers == {"X-Service-Name": settings.service_name}

    await client.batch_get_gigs_by_content_ids(["content-1"])
    assert _HeaderCapturingGigStub.last_headers == {"X-Service-Name": settings.service_name}


@pytest.mark.asyncio
async def test_user_client_sends_internal_service_header(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.user_client.InternalUserServiceClient", _HeaderCapturingUserStub)

    client = UserClient(settings)
    await client.get_following("user-1", limit=10, offset=20)

    assert _HeaderCapturingUserStub.last_headers == {"X-Service-Name": settings.service_name}
    assert _HeaderCapturingUserStub.last_request.pagination.page == 3
    assert _HeaderCapturingUserStub.last_request.pagination.page_size == 10


def test_generated_sdk_import_version_smoke() -> None:
    assert version("vihi-api") == "0.0.166"
    assert "items" in content_pb2.BatchGetContentsByIdsResponse.DESCRIPTOR.fields_by_name
    assert "gigs" in gig_pb2.BatchGetGigsByContentIdsResponse.DESCRIPTOR.fields_by_name


@pytest.mark.asyncio
async def test_content_batch_response_parsing(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.content_client.InternalContentServiceClient", _ParsingContentStub)

    client = ContentClient(settings)
    snapshots = await client.batch_get_contents_by_ids(["content-1"])

    snapshot = snapshots["content-1"]
    assert snapshot.creator_id == "creator-1"
    assert snapshot.content_type == "gig_post"
    assert snapshot.state == "live"
    assert snapshot.visibility == "public"
    assert snapshot.hashtags == ["photo"]
    assert snapshot.gig_id == "gig-1"
    assert snapshot.gig_quote_count == 2
    assert snapshot.gig_urgency == "urgent"
    assert snapshot.created_at is not None
    assert snapshot.created_at.year == 2026
    assert snapshot.updated_at is not None
    assert snapshot.updated_at.year == 2026


@pytest.mark.asyncio
async def test_gig_batch_response_parsing_by_content_id_and_gig_id(monkeypatch) -> None:
    monkeypatch.setattr("app.clients.gig_client.InternalGigServiceClient", _ParsingGigStub)

    client = GigClient(settings)
    by_content_id = await client.batch_get_gigs_by_content_ids(["content-1"])
    by_gig_id = await client.batch_get_gigs_by_gig_ids(["gig-1"])
    fields = await client.batch_get_gig_fields_by_content_ids(["content-1"])

    assert by_content_id["content-1"].gig_id == "gig-1"
    assert by_content_id["content-1"].content_id == "content-1"
    assert by_content_id["content-1"].creator_id == "client-1"
    assert by_gig_id["gig-1"].content_id == "content-1"
    assert by_gig_id["gig-1"].latest_status == "open"
    assert fields["content-1"]["gig_type"] == "onsite"
    assert fields["content-1"]["gig_quote_count"] == 2

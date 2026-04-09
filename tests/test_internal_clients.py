from __future__ import annotations

from types import SimpleNamespace

import pytest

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

"""Shared helpers for internal service-to-service RPC clients."""

from __future__ import annotations

from typing import Dict

from app.config import Settings


SERVICE_NAME_HEADER = "X-Service-Name"


def internal_service_headers(settings: Settings) -> Dict[str, str]:
    """Headers required for internal service-to-service RPCs."""

    return {SERVICE_NAME_HEADER: settings.service_name}

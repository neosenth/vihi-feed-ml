"""Shared domain types for the Feed ML service."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass(slots=True)
class NormalizedEvent:
    """Canonical event shape used by ML consumers and updaters."""

    source_subject: str
    source_event_id: str
    source_event_type: str
    occurred_at: datetime
    user_id: Optional[str]
    actor_id: Optional[str]
    creator_id: Optional[str]
    content_id: Optional[str]
    gig_id: Optional[str]
    session_id: Optional[str]
    view_id: Optional[str]
    action_label: str
    action_value: Optional[float]
    metadata: Dict[str, str] = field(default_factory=dict)
    unresolved_reason: Optional[str] = None


@dataclass(slots=True)
class ContentSnapshot:
    """Public content metadata used for ML item feature hydration."""

    content_id: str
    creator_id: str
    content_type: str
    state: str
    visibility: str
    caption: str = ""
    hashtags: List[str] = field(default_factory=list)
    mentions: List[str] = field(default_factory=list)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    place_name: Optional[str] = None
    place_id: Optional[str] = None
    location_name: Optional[str] = None
    hero_media_asset_id: Optional[str] = None
    hls_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    gig_id: Optional[str] = None
    gig_title: Optional[str] = None
    gig_type: Optional[str] = None
    gig_status: Optional[str] = None
    gig_currency: Optional[str] = None
    gig_estimated_price: Optional[float] = None
    gig_accepted_price: Optional[float] = None
    gig_quote_count: int = 0
    gig_urgency: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    archived_at: Optional[datetime] = None
    tombstoned_at: Optional[datetime] = None


@dataclass(slots=True)
class GigMappingSnapshot:
    """Gig-to-content linkage resolved from internal RPCs or bootstrap jobs."""

    gig_id: str
    content_id: Optional[str]
    client_id: Optional[str]
    hired_user_id: Optional[str]
    latest_status: Optional[str]
    creator_id: Optional[str] = None


@dataclass(slots=True)
class ScoredContent:
    """A content item and its score for ranking."""

    content_id: str
    score: float
    score_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class RecommendationRequest:
    """Internal recommendation request."""

    user_id: str
    limit: int = 50
    exclude_content_ids: List[str] = field(default_factory=list)
    feed_type: str = "fyp"
    viewer_lat: Optional[float] = None
    viewer_lng: Optional[float] = None
    surface: str = "unspecified"
    candidate_content_ids: List[str] = field(default_factory=list)
    include_score_breakdown: bool = False
    request_id: str = ""
    show_only_nearby_gigs: bool = False
    gig_radius_km: int = 0


@dataclass(slots=True)
class RecommendationResponse:
    """Recommendation response returned by the service layer."""

    contents: List[ScoredContent]
    model_version: str
    used_fallback_features: bool = False


@dataclass(slots=True)
class NotificationRecipientRankingRequest:
    """Internal request to rank recipients for one content item."""

    content_id: str
    creator_id: str
    surface: str
    limit: int = 100
    exclude_user_ids: List[str] = field(default_factory=list)
    # For the gig_nearby surface: caller-supplied, already radius-filtered
    # candidate users to score. When set, the lane scores these instead of
    # querying the follow graph / affinity indexes for candidates.
    candidate_user_ids: List[str] = field(default_factory=list)
    gig_latitude: Optional[float] = None
    gig_longitude: Optional[float] = None
    gig_radius_km: int = 0


@dataclass(slots=True)
class ScoredNotificationRecipient:
    """A user candidate scored for new-post delivery."""

    user_id: str
    score: float
    lane: str
    score_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class NotificationRecipientRankingResponse:
    """Recipient-ranking response returned by the ML service layer."""

    recipients: List[ScoredNotificationRecipient]
    model_version: str
    used_fallback_features: bool = False
    candidate_count: int = 0
    threshold_drops: int = 0
    # True when the content item is not yet present/rankable in the feature
    # store (publish->ingest race), so callers can retry rather than treat the
    # empty result as "zero eligible recipients".
    item_not_ingested: bool = False

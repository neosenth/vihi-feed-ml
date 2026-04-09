from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.config import settings
from app.domain import RecommendationRequest
from app.models import MLCandidateStat, MLItemFeature, MLUserProfile
from app.services.recommender import RecommendationService


class FakeRepository:
    def __init__(self) -> None:
        self.recent_candidate_calls = 0
        self.profile = MLUserProfile(
            user_id="user-1",
            creator_affinities={"creator-1": 8.0},
            hashtag_affinities={"#tools": 5.0},
            gig_type_affinities={"on_site": 6.0},
        )
        self.profile.embedding = [1.0] + [0.0] * 383

        near_item = MLItemFeature(
            content_id="content-1",
            creator_id="creator-1",
            caption="nearby tool repair",
            hashtags=["#tools"],
            latitude=28.61,
            longitude=77.20,
            is_rankable=True,
            quality_score=0.7,
            conversion_score=0.5,
            gig_type="on_site",
            gig_urgency="urgent",
            published_at=datetime(2026, 4, 8, 10, 0, tzinfo=UTC),
        )
        near_item.embedding = [1.0] + [0.0] * 383

        far_item = MLItemFeature(
            content_id="content-2",
            creator_id="creator-2",
            caption="far away generic content",
            latitude=40.71,
            longitude=-74.0,
            is_rankable=True,
            quality_score=0.5,
            conversion_score=0.1,
            published_at=datetime(2026, 4, 8, 9, 0, tzinfo=UTC),
        )
        far_item.embedding = [0.0, 1.0] + [0.0] * 382

        self.items = {
            near_item.content_id: near_item,
            far_item.content_id: far_item,
        }
        self.stats = {
            "content-1": MLCandidateStat(
                content_id="content-1",
                stats_window="7d",
                engagement_score=0.9,
                quality_score=0.8,
                conversion_score=0.7,
            ),
            "content-2": MLCandidateStat(
                content_id="content-2",
                stats_window="7d",
                engagement_score=0.3,
                quality_score=0.3,
                conversion_score=0.1,
            ),
        }

    async def get_user_profile(self, user_id: str):
        return self.profile if user_id == "user-1" else None

    async def get_recent_candidate_ids(self, **_: object):
        self.recent_candidate_calls += 1
        return ["content-1", "content-2"]

    async def get_similar_candidate_ids(self, *_args, **_kwargs):
        return []

    async def get_item_features(self, content_ids):
        return {content_id: self.items[content_id] for content_id in content_ids if content_id in self.items}

    async def get_candidate_stats(self, content_ids, window="7d"):
        return {content_id: self.stats[content_id] for content_id in content_ids if content_id in self.stats}


@pytest.mark.asyncio
async def test_recommender_uses_feature_store_and_returns_model_metadata() -> None:
    repository = FakeRepository()
    recommender = RecommendationService(settings, repository)
    response = await recommender.get_recommendations(
        RecommendationRequest(
            user_id="user-1",
            limit=2,
            viewer_lat=28.6139,
            viewer_lng=77.2090,
            surface="for_you_mixed",
            include_score_breakdown=True,
        )
    )

    assert response.model_version == settings.model_version
    assert response.used_fallback_features is False
    assert [item.content_id for item in response.contents] == ["content-1", "content-2"]
    assert response.contents[0].score > response.contents[1].score
    assert "location" in response.contents[0].score_breakdown
    assert "total" in response.contents[0].score_breakdown
    assert "urgency" in response.contents[0].score_breakdown


@pytest.mark.asyncio
async def test_recommender_treats_candidate_content_ids_as_strict_rerank_set() -> None:
    repository = FakeRepository()
    recommender = RecommendationService(settings, repository)

    response = await recommender.get_recommendations(
        RecommendationRequest(
            user_id="user-1",
            limit=5,
            candidate_content_ids=["content-2"],
            surface="search_content",
        )
    )

    assert [item.content_id for item in response.contents] == ["content-2"]
    assert repository.recent_candidate_calls == 0


@pytest.mark.asyncio
async def test_discover_gigs_surface_prefers_conversion_signals() -> None:
    repository = FakeRepository()
    repository.profile.creator_affinities = {}
    repository.profile.hashtag_affinities = {}
    repository.profile.gig_type_affinities = {}
    repository.items["content-2"].gig_id = "gig-2"
    repository.items["content-2"].gig_type = "remote"
    repository.items["content-2"].gig_urgency = "urgent"
    repository.stats["content-2"].conversion_score = 0.95
    repository.stats["content-2"].quality_score = 0.8
    repository.stats["content-2"].engagement_score = 0.4

    recommender = RecommendationService(settings, repository)
    response = await recommender.get_recommendations(
        RecommendationRequest(
            user_id="user-1",
            limit=2,
            candidate_content_ids=["content-1", "content-2"],
            surface="discover_home_gigs",
        )
    )

    assert [item.content_id for item in response.contents][:1] == ["content-2"]


@pytest.mark.asyncio
async def test_priority_scoring_prefers_urgent_then_high_priority_then_regular() -> None:
    repository = FakeRepository()
    repository.items["content-1"].gig_id = "gig-1"
    repository.items["content-2"].gig_id = "gig-2"

    high_priority_item = MLItemFeature(
        content_id="content-3",
        creator_id="creator-1",
        caption="nearby high priority repair",
        hashtags=["#tools"],
        latitude=28.6138,
        longitude=77.2091,
        is_rankable=True,
        quality_score=0.7,
        conversion_score=0.5,
        gig_type="on_site",
        gig_urgency="high_priority",
        published_at=datetime(2026, 4, 8, 10, 0, tzinfo=UTC),
    )
    high_priority_item.embedding = [1.0] + [0.0] * 383

    regular_item = MLItemFeature(
        content_id="content-4",
        creator_id="creator-1",
        caption="nearby regular repair",
        hashtags=["#tools"],
        latitude=28.6137,
        longitude=77.2092,
        is_rankable=True,
        quality_score=0.7,
        conversion_score=0.5,
        gig_type="on_site",
        gig_urgency="regular",
        published_at=datetime(2026, 4, 8, 10, 0, tzinfo=UTC),
    )
    regular_item.embedding = [1.0] + [0.0] * 383

    repository.items["content-3"] = high_priority_item
    repository.items["content-4"] = regular_item
    repository.stats["content-3"] = repository.stats["content-1"]
    repository.stats["content-4"] = repository.stats["content-1"]

    recommender = RecommendationService(settings, repository)
    response = await recommender.get_recommendations(
        RecommendationRequest(
            user_id="user-1",
            limit=4,
            candidate_content_ids=["content-1", "content-3", "content-4"],
            viewer_lat=28.6139,
            viewer_lng=77.2090,
            surface="for_you_mixed",
            include_score_breakdown=True,
        )
    )

    assert [item.content_id for item in response.contents] == [
        "content-1",
        "content-3",
        "content-4",
    ]


@pytest.mark.asyncio
async def test_priority_gate_does_not_use_fallback_similarity_as_preference() -> None:
    repository = FakeRepository()
    repository.profile.creator_affinities = {}
    repository.profile.hashtag_affinities = {}
    repository.profile.gig_type_affinities = {}
    repository.profile.embedding = None

    repository.items["content-1"].gig_id = "gig-1"
    repository.items["content-1"].gig_urgency = "urgent"
    repository.items["content-1"].embedding = None

    recommender = RecommendationService(settings, repository)
    response = await recommender.get_recommendations(
        RecommendationRequest(
            user_id="user-1",
            limit=1,
            candidate_content_ids=["content-1"],
            surface="for_you_mixed",
            include_score_breakdown=True,
        )
    )

    assert response.contents[0].score_breakdown["urgency"] == 0.0

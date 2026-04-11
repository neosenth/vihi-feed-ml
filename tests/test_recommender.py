from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.config import settings
from app.domain import NotificationRecipientRankingRequest, RecommendationRequest
from app.models import MLCandidateStat, MLItemFeature, MLUserProfile
from app.services.recommender import RecommendationService


class FakeRepository:
    def __init__(self) -> None:
        published_at = datetime.now(tz=UTC) - timedelta(hours=2)
        self.recent_candidate_calls = 0
        self.profile = MLUserProfile(
            user_id="user-1",
            creator_affinities={"creator-1": 8.0},
            hashtag_affinities={"#tools": 5.0},
            gig_type_affinities={"onsite": 6.0},
        )
        self.profile.embedding = [1.0] + [0.0] * 383
        self.follower_profile = MLUserProfile(
            user_id="user-following",
            creator_affinities={"creator-1": 9.0},
            hashtag_affinities={"#tools": 6.0},
            gig_type_affinities={"onsite": 7.0},
            completion_tendency=0.8,
            share_tendency=0.3,
            bookmark_tendency=0.4,
            conversion_tendency=0.2,
            last_active_at=datetime(2026, 4, 12, 8, 0, tzinfo=UTC),
        )
        self.follower_profile.embedding = [1.0] + [0.0] * 383
        self.interest_profile = MLUserProfile(
            user_id="user-interest",
            creator_affinities={"creator-1": 6.0},
            hashtag_affinities={"#tools": 9.0},
            gig_type_affinities={"onsite": 5.0},
            completion_tendency=0.6,
            share_tendency=0.2,
            bookmark_tendency=0.5,
            conversion_tendency=0.1,
            last_active_at=datetime(2026, 4, 12, 8, 30, tzinfo=UTC),
        )
        self.interest_profile.embedding = [1.0] + [0.0] * 383
        self.low_interest_profile = MLUserProfile(
            user_id="user-low-interest",
            creator_affinities={"creator-9": 1.0},
            hashtag_affinities={"#other": 1.0},
            gig_type_affinities={},
            completion_tendency=0.1,
            share_tendency=0.0,
            bookmark_tendency=0.0,
            conversion_tendency=0.0,
            last_active_at=datetime(2026, 4, 12, 8, 45, tzinfo=UTC),
        )
        self.low_interest_profile.embedding = [0.0, 1.0] + [0.0] * 382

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
            gig_type="onsite",
            gig_urgency="urgent",
            published_at=published_at,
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
            published_at=published_at - timedelta(hours=1),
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
        self.notification_followers = ["user-following"]
        self.notification_interest_scores = {
            "user-interest": 8.0,
            "user-low-interest": 0.5,
        }

    async def get_user_profile(self, user_id: str):
        return self.profile if user_id == "user-1" else None

    async def get_user_profiles(self, user_ids):
        profiles = {
            "user-following": self.follower_profile,
            "user-interest": self.interest_profile,
            "user-low-interest": self.low_interest_profile,
        }
        return {user_id: profiles[user_id] for user_id in user_ids if user_id in profiles}

    async def get_recent_candidate_ids(self, **_: object):
        self.recent_candidate_calls += 1
        return ["content-1", "content-2"]

    async def get_similar_candidate_ids(self, *_args, **_kwargs):
        return []

    async def get_item_features(self, content_ids):
        return {content_id: self.items[content_id] for content_id in content_ids if content_id in self.items}

    async def get_item_feature(self, content_id):
        return self.items.get(content_id)

    async def get_candidate_stats(self, content_ids, window="7d"):
        return {content_id: self.stats[content_id] for content_id in content_ids if content_id in self.stats}

    async def get_active_follower_recipient_ids(self, **_kwargs):
        return list(self.notification_followers)

    async def get_interest_recipient_seed_scores(self, **_kwargs):
        return dict(self.notification_interest_scores)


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
async def test_notification_following_lane_prefers_follower_with_creator_affinity() -> None:
    repository = FakeRepository()
    recommender = RecommendationService(settings, repository)

    response = await recommender.rank_notification_recipients(
        NotificationRecipientRankingRequest(
            content_id="content-1",
            creator_id="creator-1",
            surface="notification_new_post_following",
            limit=10,
        )
    )

    assert response.model_version == settings.model_version
    assert [item.user_id for item in response.recipients] == ["user-following"]
    assert response.recipients[0].lane == "following"
    assert response.recipients[0].score >= settings.notification_following_send_threshold


@pytest.mark.asyncio
async def test_notification_interest_lane_filters_low_score_candidates() -> None:
    repository = FakeRepository()
    recommender = RecommendationService(settings, repository)

    response = await recommender.rank_notification_recipients(
        NotificationRecipientRankingRequest(
            content_id="content-1",
            creator_id="creator-1",
            surface="notification_new_post_interest",
            limit=10,
        )
    )

    assert [item.user_id for item in response.recipients] == ["user-interest"]
    assert response.recipients[0].lane == "interest"
    assert response.threshold_drops >= 1

"""Recommendation service backed by the ML-owned feature store."""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime, timedelta
from typing import Dict, List, Sequence

import numpy as np

from app.config import Settings
from app.domain import (
    NotificationRecipientRankingRequest,
    NotificationRecipientRankingResponse,
    RecommendationRequest,
    RecommendationResponse,
    ScoredContent,
    ScoredNotificationRecipient,
)
from app.models import MLCandidateStat, MLItemFeature, MLUserProfile
from app.repositories.feature_store import FeatureStoreRepository
from app.services.location import LocationScorer


logger = logging.getLogger(__name__)


class RecommendationService:
    """Generates heuristic recommendations from the ML feature store."""

    def __init__(self, settings: Settings, repository: FeatureStoreRepository):
        self.settings = settings
        self.repository = repository
        self.location_scorer = LocationScorer(settings)

    async def initialize(self) -> None:
        """Initialize the recommendation service."""

        logger.info("Recommendation service initialized with feature-store reads")

    async def get_recommendations(self, request: RecommendationRequest) -> RecommendationResponse:
        """Fetch and score content recommendations."""

        profile = await self.repository.get_user_profile(request.user_id)
        candidate_ids = await self._get_candidate_ids(request, profile)
        items = await self.repository.get_item_features(candidate_ids)
        stats = await self.repository.get_candidate_stats(candidate_ids, window="7d")

        scored_contents: List[ScoredContent] = []
        used_fallback_features = profile is None
        for content_id in candidate_ids:
            item = items.get(content_id)
            if item is None or not item.is_rankable:
                used_fallback_features = True
                continue

            stat = stats.get(content_id)
            item_score = self._score_item(
                request=request,
                profile=profile,
                item=item,
                stat=stat,
            )
            used_fallback_features = used_fallback_features or item_score["used_fallback"]
            breakdown = item_score["breakdown"]
            scored_contents.append(
                ScoredContent(
                    content_id=content_id,
                    score=breakdown["total"],
                    score_breakdown=breakdown if request.include_score_breakdown else {},
                )
            )

        scored_contents.sort(key=lambda item: item.score, reverse=True)
        return RecommendationResponse(
            contents=scored_contents[: request.limit],
            model_version=self.settings.model_version,
            used_fallback_features=used_fallback_features,
        )

    async def rank_notification_recipients(
        self,
        request: NotificationRecipientRankingRequest,
    ) -> NotificationRecipientRankingResponse:
        """Fetch and score recipients for a newly published content item."""

        item = await self.repository.get_item_feature(request.content_id)
        if item is None or not item.is_rankable:
            # Signal the publish->ingest race so callers retry instead of
            # treating the empty result as "zero eligible recipients".
            return NotificationRecipientRankingResponse(
                recipients=[],
                model_version=self.settings.model_version,
                used_fallback_features=True,
                candidate_count=0,
                threshold_drops=0,
                item_not_ingested=True,
            )

        candidate_stat_map = await self.repository.get_candidate_stats([request.content_id], window="7d")
        stat = candidate_stat_map.get(request.content_id)
        inactive_since = datetime.now(tz=UTC) - timedelta(days=self.settings.notification_active_user_cutoff_days)
        exclusions = {value for value in request.exclude_user_ids if value}
        exclusions.add(request.creator_id)

        seed_scores: Dict[str, float]
        lane = self._notification_lane(request.surface)
        if lane == "following":
            candidate_ids = await self.repository.get_active_follower_recipient_ids(
                creator_id=request.creator_id,
                limit=min(max(request.limit, 1), self.settings.notification_following_candidate_limit),
                exclude_user_ids=list(exclusions),
                inactive_since=inactive_since,
            )
            seed_scores = {user_id: 1.0 for user_id in candidate_ids}
        elif lane == "gig_nearby":
            # Caller (feed-service) supplies the already radius-filtered nearby
            # candidate set; ML only ranks/boosts by gig-type affinity here.
            nearby_ids = [
                user_id
                for user_id in request.candidate_user_ids
                if user_id and user_id not in exclusions
            ][: self.settings.notification_gig_nearby_candidate_limit]
            seed_scores = {user_id: 1.0 for user_id in nearby_ids}
        else:
            seed_scores = await self.repository.get_interest_recipient_seed_scores(
                item=item,
                creator_id=request.creator_id,
                limit=min(max(request.limit, 1), self.settings.notification_interest_candidate_limit),
                exclude_user_ids=list(exclusions),
                inactive_since=inactive_since,
            )

        candidate_ids = list(seed_scores.keys())
        profiles = await self.repository.get_user_profiles(candidate_ids)
        recipients: List[ScoredNotificationRecipient] = []
        used_fallback_features = stat is None or item.embedding is None
        threshold_drops = 0
        # The following and gig_nearby lanes are explicit opt-ins (followers /
        # nearby users who set their gig radius), so they bypass the send
        # threshold; only the interest lane is gated on score.
        threshold = self.settings.notification_interest_send_threshold
        threshold_bypass_lanes = {"following", "gig_nearby"}
        fallback_score = self.settings.notification_following_fallback_score

        for user_id in candidate_ids:
            profile = profiles.get(user_id)
            if profile is None:
                used_fallback_features = True
                # Cold start: opted-in followers / nearby gig candidates with no
                # ML profile yet must still be notified. Other lanes skip.
                if lane in threshold_bypass_lanes:
                    recipients.append(
                        ScoredNotificationRecipient(
                            user_id=user_id,
                            score=fallback_score,
                            lane=lane,
                            score_breakdown={"total": fallback_score, "profile_fallback": 1.0},
                        )
                    )
                continue
            score_info = self._score_notification_recipient(
                lane=lane,
                profile=profile,
                item=item,
                stat=stat,
                seed_score=seed_scores.get(user_id, 0.0),
            )
            used_fallback_features = used_fallback_features or score_info["used_fallback"]
            breakdown = score_info["breakdown"]
            if lane not in threshold_bypass_lanes and breakdown["total"] < threshold:
                threshold_drops += 1
                continue
            recipients.append(
                ScoredNotificationRecipient(
                    user_id=user_id,
                    score=breakdown["total"],
                    lane=lane,
                    score_breakdown=breakdown,
                )
            )

        recipients.sort(key=lambda item: item.score, reverse=True)
        return NotificationRecipientRankingResponse(
            recipients=recipients[: request.limit],
            model_version=self.settings.model_version,
            used_fallback_features=used_fallback_features,
            candidate_count=len(candidate_ids),
            threshold_drops=threshold_drops,
        )

    async def _get_candidate_ids(
        self,
        request: RecommendationRequest,
        profile: MLUserProfile | None,
    ) -> List[str]:
        if request.candidate_content_ids:
            deduped: List[str] = []
            seen: set[str] = set(request.exclude_content_ids)
            for content_id in request.candidate_content_ids:
                if not content_id or content_id in seen:
                    continue
                seen.add(content_id)
                deduped.append(content_id)
            return deduped

        candidate_ids: List[str] = []

        recent_ids = await self.repository.get_recent_candidate_ids(
            limit=self.settings.candidate_pool_size,
            exclude_content_ids=request.exclude_content_ids,
            candidate_content_ids=request.candidate_content_ids,
            user_id=request.user_id,
            viewer_lat=request.viewer_lat,
            viewer_lng=request.viewer_lng,
        )
        candidate_ids.extend(recent_ids)

        if profile and profile.embedding:
            similar_ids = await self.repository.get_similar_candidate_ids(
                profile.embedding,
                limit=self.settings.candidate_pool_size,
                exclude_content_ids=request.exclude_content_ids + candidate_ids,
            )
            candidate_ids.extend(similar_ids)

        deduped: List[str] = []
        seen: set[str] = set()
        for content_id in candidate_ids:
            if not content_id or content_id in seen:
                continue
            seen.add(content_id)
            deduped.append(content_id)
            if len(deduped) >= self.settings.candidate_pool_size:
                break
        return deduped

    def _score_item(
        self,
        *,
        request: RecommendationRequest,
        profile: MLUserProfile | None,
        item: MLItemFeature,
        stat: MLCandidateStat | None,
    ) -> Dict[str, object]:
        surface_profile = self._surface_profile(request.surface, item)
        location_score = 0.0
        if (
            request.viewer_lat is not None
            and request.viewer_lng is not None
            and item.latitude is not None
            and item.longitude is not None
        ):
            location_score = self.location_scorer.score(
                user_lat=request.viewer_lat,
                user_lng=request.viewer_lng,
                video_lat=item.latitude,
                video_lng=item.longitude,
            )

        similarity_score = 0.5
        creator_affinity_score = 0.0
        used_fallback = False
        if profile is not None:
            creator_affinity_score = self._creator_affinity_score(profile, item)
            if profile.embedding and item.embedding:
                similarity_score = self._cosine_similarity(profile.embedding, item.embedding)
            else:
                used_fallback = True
        else:
            used_fallback = True

        collaborative_score = 0.0
        engagement_score = item.quality_score or 0.0
        conversion_score = item.conversion_score or 0.0
        if stat is not None:
            collaborative_score = max(
                0.0,
                min(1.0, ((stat.engagement_score or 0.0) + (stat.quality_score or 0.0) + (stat.conversion_score or 0.0)) / 3.0),
            )
            engagement_score = max(engagement_score, stat.engagement_score or 0.0, stat.quality_score or 0.0)
            conversion_score = max(conversion_score, stat.conversion_score or 0.0)
        else:
            used_fallback = True

        freshness_score = self._freshness_score(item)
        urgency_score = self._urgency_score(item)
        novelty_score = freshness_score
        effective_engagement = engagement_score
        effective_conversion = conversion_score

        if item.gig_id:
            effective_engagement = max(
                0.0,
                min(
                    1.0,
                    engagement_score * surface_profile["gig_engagement_weight"]
                    + conversion_score * surface_profile["gig_conversion_weight"],
                ),
            )
            effective_conversion = max(conversion_score, urgency_score*0.5)

        total_score = (
            location_score * surface_profile["location"]
            + similarity_score * surface_profile["similarity"]
            + collaborative_score * surface_profile["collaborative"]
            + effective_engagement * surface_profile["engagement"]
            + freshness_score * surface_profile["freshness"]
            + creator_affinity_score * surface_profile["creator_affinity"]
            + effective_conversion * surface_profile["conversion"]
            + urgency_score * surface_profile["urgency"]
            + novelty_score * surface_profile["novelty"]
        )
        breakdown = {
            "location": round(location_score, 6),
            "similarity": round(similarity_score, 6),
            "collaborative": round(collaborative_score, 6),
            "engagement": round(effective_engagement, 6),
            "freshness": round(freshness_score, 6),
            "creator_affinity": round(creator_affinity_score, 6),
            "conversion": round(effective_conversion, 6),
            "urgency": round(urgency_score, 6),
            "novelty": round(novelty_score, 6),
            "total": round(max(0.0, min(1.0, total_score)), 6),
        }
        return {"breakdown": breakdown, "used_fallback": used_fallback}

    def _surface_profile(self, surface: str, item: MLItemFeature) -> Dict[str, float]:
        surface = (surface or "unspecified").strip().lower()
        if surface == "for_you_mixed":
            return {
                "location": 0.14,
                "similarity": 0.18,
                "collaborative": 0.18,
                "engagement": 0.18,
                "freshness": 0.08,
                "creator_affinity": 0.08,
                "conversion": 0.12 if item.gig_id else 0.04,
                "urgency": 0.06 if item.gig_id else 0.0,
                "novelty": 0.08,
                "gig_engagement_weight": 0.35,
                "gig_conversion_weight": 0.65,
            }
        if surface == "following":
            return {
                "location": 0.16,
                "similarity": 0.08,
                "collaborative": 0.12,
                "engagement": 0.18,
                "freshness": 0.18,
                "creator_affinity": 0.18,
                "conversion": 0.06 if item.gig_id else 0.02,
                "urgency": 0.02 if item.gig_id else 0.0,
                "novelty": 0.02,
                "gig_engagement_weight": 0.45,
                "gig_conversion_weight": 0.55,
            }
        if surface == "discover_home_gigs":
            return {
                "location": 0.08,
                "similarity": 0.02,
                "collaborative": 0.10,
                "engagement": 0.06,
                "freshness": 0.05,
                "creator_affinity": 0.02,
                "conversion": 0.40,
                "urgency": 0.15,
                "novelty": 0.05,
                "gig_engagement_weight": 0.15,
                "gig_conversion_weight": 0.85,
            }
        if surface in {"discover_home_videos", "search_content"}:
            return {
                "location": 0.18,
                "similarity": 0.14,
                "collaborative": 0.18,
                "engagement": 0.20,
                "freshness": 0.10,
                "creator_affinity": 0.06,
                "conversion": 0.06 if item.gig_id else 0.0,
                "urgency": 0.02 if item.gig_id else 0.0,
                "novelty": 0.06,
                "gig_engagement_weight": 0.40,
                "gig_conversion_weight": 0.60,
            }
        return {
            "location": self.settings.location_weight,
            "similarity": self.settings.similarity_weight,
            "collaborative": self.settings.collaborative_weight,
            "engagement": self.settings.engagement_weight,
            "freshness": self.settings.freshness_weight,
            "creator_affinity": self.settings.creator_affinity_weight,
            "conversion": 0.0,
            "urgency": 0.0,
            "novelty": 0.0,
            "gig_engagement_weight": 0.50,
            "gig_conversion_weight": 0.50,
        }

    def _notification_lane(self, surface: str) -> str:
        normalized = (surface or "").strip().lower()
        if normalized.endswith("following"):
            return "following"
        if normalized.endswith("gig_nearby"):
            return "gig_nearby"
        return "interest"

    def _notification_surface_profile(self, lane: str, item: MLItemFeature) -> Dict[str, float]:
        if lane == "gig_nearby":
            # Nearby gig lane: candidates are already geo-qualified, so weight
            # gig-type interaction affinity + conversion/urgency highest.
            return {
                "lane_prior": 0.20,
                "creator_affinity": 0.04,
                "hashtag_affinity": 0.04,
                "gig_type_affinity": 0.22,
                "similarity": 0.04,
                "collaborative": 0.06,
                "freshness": 0.12,
                "engagement_tendency": 0.06,
                "share_tendency": 0.02,
                "conversion_tendency": 0.10,
                "urgency": 0.10,
                "local_preference": 0.0,
            }
        if lane == "following":
            return {
                "lane_prior": 0.12,
                "creator_affinity": 0.24,
                "hashtag_affinity": 0.06,
                "gig_type_affinity": 0.05 if item.gig_id else 0.0,
                "similarity": 0.10,
                "collaborative": 0.08,
                "freshness": 0.16,
                "engagement_tendency": 0.10,
                "share_tendency": 0.05,
                "conversion_tendency": 0.06 if item.gig_id else 0.0,
                "urgency": 0.05 if item.gig_id else 0.0,
                "local_preference": 0.08 if item.latitude is not None and item.longitude is not None else 0.0,
            }
        return {
            "lane_prior": 0.10,
            "creator_affinity": 0.14,
            "hashtag_affinity": 0.18,
            "gig_type_affinity": 0.08 if item.gig_id else 0.0,
            "similarity": 0.22,
            "collaborative": 0.10,
            "freshness": 0.14,
            "engagement_tendency": 0.08,
            "share_tendency": 0.04,
            "conversion_tendency": 0.07 if item.gig_id else 0.0,
            "urgency": 0.04 if item.gig_id else 0.0,
            "local_preference": 0.05 if item.latitude is not None and item.longitude is not None else 0.0,
        }

    def _score_notification_recipient(
        self,
        *,
        lane: str,
        profile: MLUserProfile,
        item: MLItemFeature,
        stat: MLCandidateStat | None,
        seed_score: float,
    ) -> Dict[str, object]:
        profile_weights = self._notification_surface_profile(lane, item)
        creator_affinity = self._normalize_affinity_value((profile.creator_affinities or {}).get(item.creator_id))
        hashtag_affinity = self._hashtag_affinity_score(profile, item)
        gig_type_affinity = self._normalize_affinity_value((profile.gig_type_affinities or {}).get(item.gig_type))
        similarity = 0.5
        used_fallback = False
        if profile.embedding and item.embedding:
            similarity = self._cosine_similarity(profile.embedding, item.embedding)
        else:
            used_fallback = True
        collaborative = 0.0
        if stat is not None:
            collaborative = max(
                0.0,
                min(1.0, ((stat.engagement_score or 0.0) + (stat.quality_score or 0.0) + (stat.conversion_score or 0.0)) / 3.0),
            )
        else:
            used_fallback = True
        freshness = self._freshness_score(item)
        urgency = self._urgency_score(item)
        engagement_tendency = max(
            0.0,
            min(
                1.0,
                (
                    (profile.completion_tendency or 0.0)
                    + (profile.bookmark_tendency or 0.0)
                    + (profile.share_tendency or 0.0)
                )
                / 3.0,
            ),
        )
        share_tendency = max(0.0, min(1.0, profile.share_tendency or 0.0))
        conversion_tendency = max(0.0, min(1.0, profile.conversion_tendency or 0.0))
        local_preference = 0.0
        if item.latitude is not None and item.longitude is not None:
            local_preference = self._normalize_affinity_value(
                (profile.local_preference_hints or {}).get("local_positive_events")
            )
        lane_prior = max(0.0, min(1.0, seed_score / 10.0 if lane == "interest" else seed_score))

        total_score = (
            lane_prior * profile_weights["lane_prior"]
            + creator_affinity * profile_weights["creator_affinity"]
            + hashtag_affinity * profile_weights["hashtag_affinity"]
            + gig_type_affinity * profile_weights["gig_type_affinity"]
            + similarity * profile_weights["similarity"]
            + collaborative * profile_weights["collaborative"]
            + freshness * profile_weights["freshness"]
            + engagement_tendency * profile_weights["engagement_tendency"]
            + share_tendency * profile_weights["share_tendency"]
            + conversion_tendency * profile_weights["conversion_tendency"]
            + urgency * profile_weights["urgency"]
            + local_preference * profile_weights["local_preference"]
        )
        breakdown = {
            "lane_prior": round(lane_prior, 6),
            "creator_affinity": round(creator_affinity, 6),
            "hashtag_affinity": round(hashtag_affinity, 6),
            "gig_type_affinity": round(gig_type_affinity, 6),
            "similarity": round(similarity, 6),
            "collaborative": round(collaborative, 6),
            "freshness": round(freshness, 6),
            "engagement_tendency": round(engagement_tendency, 6),
            "share_tendency": round(share_tendency, 6),
            "conversion_tendency": round(conversion_tendency, 6),
            "urgency": round(urgency, 6),
            "local_preference": round(local_preference, 6),
            "total": round(max(0.0, min(1.0, total_score)), 6),
        }
        return {"breakdown": breakdown, "used_fallback": used_fallback}

    def _urgency_score(self, item: MLItemFeature) -> float:
        urgency = (item.gig_urgency or "").strip().lower()
        if urgency == "urgent":
            return 1.0
        if urgency == "high_priority":
            return 0.6
        if urgency == "regular":
            return 0.0
        return 0.0

    def _creator_affinity_score(self, profile: MLUserProfile, item: MLItemFeature) -> float:
        components: List[float] = []
        if item.creator_id:
            components.append(self._normalize_affinity_value((profile.creator_affinities or {}).get(item.creator_id)))
        if item.gig_type:
            components.append(self._normalize_affinity_value((profile.gig_type_affinities or {}).get(item.gig_type)))
        if item.hashtags:
            tag_values = [
                self._normalize_affinity_value((profile.hashtag_affinities or {}).get(tag))
                for tag in item.hashtags
            ]
            tag_values = [value for value in tag_values if value > 0]
            if tag_values:
                components.append(sum(tag_values) / len(tag_values))
        if not components:
            return 0.0
        return max(0.0, min(1.0, sum(components) / len(components)))

    def _hashtag_affinity_score(self, profile: MLUserProfile, item: MLItemFeature) -> float:
        if not item.hashtags:
            return 0.0
        values = [
            self._normalize_affinity_value((profile.hashtag_affinities or {}).get(tag))
            for tag in item.hashtags
        ]
        values = [value for value in values if value > 0]
        if not values:
            return 0.0
        return max(0.0, min(1.0, sum(values) / len(values)))

    def _freshness_score(self, item: MLItemFeature) -> float:
        reference = item.published_at or item.updated_at or item.created_at
        if reference is None:
            return 0.5
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=UTC)
        age_hours = max((datetime.now(tz=UTC) - reference.astimezone(UTC)).total_seconds() / 3600.0, 0.0)
        return max(0.0, min(1.0, float(math.exp(-age_hours / 48.0))))

    def _normalize_affinity_value(self, value: float | int | str | None) -> float:
        if value is None:
            return 0.0
        numeric = float(value)
        if numeric <= 0:
            return 0.0
        return max(0.0, min(1.0, numeric / 10.0))

    def _cosine_similarity(self, left: Sequence[float], right: Sequence[float]) -> float:
        lhs = np.asarray(list(left), dtype=np.float32)
        rhs = np.asarray(list(right), dtype=np.float32)
        if lhs.size == 0 or rhs.size == 0:
            return 0.5
        lhs_norm = np.linalg.norm(lhs)
        rhs_norm = np.linalg.norm(rhs)
        if lhs_norm == 0 or rhs_norm == 0:
            return 0.5
        cosine = float(np.dot(lhs, rhs) / (lhs_norm * rhs_norm))
        return max(0.0, min(self.settings.max_similarity_score, (cosine + 1.0) / 2.0))

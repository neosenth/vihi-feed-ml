"""Main recommendation service combining all scoring signals."""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np

from app.config import Settings
from app.services.location import LocationScorer
from app.services.similarity import SimilarityScorer
from app.services.collaborative import CollaborativeScorer
from app.features.user_profile import UserProfileStore
from app.features.video_index import VideoIndex

logger = logging.getLogger(__name__)


@dataclass
class ScoredContent:
    """A content item with its recommendation score."""
    content_id: str
    score: float
    score_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class RecommendationRequest:
    """Request for recommendations."""
    user_id: str
    user_lat: Optional[float] = None
    user_lng: Optional[float] = None
    count: int = 50
    exclude_content_ids: List[str] = field(default_factory=list)
    feed_type: str = "fyp"


class RecommendationService:
    """Orchestrates recommendation scoring from multiple signals."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.video_index = VideoIndex(settings)
        self.user_profile_store = UserProfileStore(settings)
        
        self.location_scorer = LocationScorer(settings)
        self.similarity_scorer = SimilarityScorer(settings, self.video_index)
        self.collaborative_scorer = CollaborativeScorer(settings)
    
    async def initialize(self):
        """Initialize all components."""
        logger.info("Initializing recommendation service...")
        await self.video_index.initialize()
        await self.user_profile_store.initialize()
        logger.info("Recommendation service initialized")
    
    async def get_recommendations(
        self,
        request: RecommendationRequest
    ) -> List[ScoredContent]:
        """
        Get personalized video recommendations.
        
        Args:
            request: Recommendation request parameters
        
        Returns:
            List of scored content items, sorted by score descending
        """
        logger.info(f"Getting recommendations for user {request.user_id}")
        
        # Get user profile
        user_profile = await self.user_profile_store.get_profile(request.user_id)
        
        # Get candidate pool
        candidates = await self._get_candidates(request, user_profile)
        
        if not candidates:
            logger.warning(f"No candidates found for user {request.user_id}")
            return []
        
        # Score candidates
        scored = await self._score_candidates(
            candidates=candidates,
            request=request,
            user_profile=user_profile
        )
        
        # Sort by score
        scored.sort(key=lambda x: x.score, reverse=True)
        
        # Return top N
        return scored[:request.count]
    
    async def _get_candidates(
        self,
        request: RecommendationRequest,
        user_profile: Optional[Dict]
    ) -> List[str]:
        """Get candidate video IDs from multiple sources."""
        candidates = set()
        exclude_set = set(request.exclude_content_ids)
        
        # Source 1: Nearby videos
        if request.user_lat and request.user_lng:
            nearby = await self.video_index.get_nearby_videos(
                lat=request.user_lat,
                lng=request.user_lng,
                radius_km=self.settings.location_regional_km,
                limit=200
            )
            for v in nearby:
                if v not in exclude_set:
                    candidates.add(v)
        
        # Source 2: Similar to user's embedding (content-based)
        if user_profile and user_profile.get("embedding") is not None:
            similar = await self.video_index.get_similar_videos(
                embedding=user_profile["embedding"],
                limit=200,
                exclude_content_ids=list(exclude_set)
            )
            for v, score in similar:
                candidates.add(v)
        
        # Source 3: Top quality videos (fallback/popular)
        top_videos = await self.video_index.get_top_videos(limit=200)
        for v in top_videos:
            if v not in exclude_set:
                candidates.add(v)
        
        return list(candidates)[:self.settings.candidate_pool_size]
    
    async def _score_candidates(
        self,
        candidates: List[str],
        request: RecommendationRequest,
        user_profile: Optional[Dict]
    ) -> List[ScoredContent]:
        """Score all candidate videos."""
        scored_contents = []
        
        # Get video metadata in batch
        video_metadata = await self.video_index.get_video_metadata(candidates)
        
        for video_id in candidates:
            metadata = video_metadata.get(video_id, {})
            
            # Calculate individual scores
            location_score = 0.0
            if request.user_lat and request.user_lng:
                location_score = self.location_scorer.score(
                    user_lat=request.user_lat,
                    user_lng=request.user_lng,
                    video_lat=metadata.get("latitude"),
                    video_lng=metadata.get("longitude")
                )
            
            similarity_score = await self.similarity_scorer.score(
                user_profile=user_profile,
                video_id=video_id
            )
            
            collaborative_score = await self.collaborative_scorer.score(
                user_id=request.user_id,
                video_id=video_id
            )
            
            engagement_score = self._engagement_score(metadata)
            freshness_score = self._freshness_score(metadata)
            creator_affinity = self._creator_affinity_score(user_profile, metadata)
            
            # Combine scores with weights
            total_score = (
                location_score * self.settings.location_weight +
                similarity_score * self.settings.similarity_weight +
                collaborative_score * self.settings.collaborative_weight +
                engagement_score * self.settings.engagement_weight +
                freshness_score * self.settings.freshness_weight +
                creator_affinity * self.settings.creator_affinity_weight
            )
            
            scored_contents.append(ScoredContent(
                content_id=video_id,
                score=total_score,
                score_breakdown={
                    "location": location_score,
                    "similarity": similarity_score,
                    "collaborative": collaborative_score,
                    "engagement": engagement_score,
                    "freshness": freshness_score,
                    "creator_affinity": creator_affinity,
                }
            ))
        
        return scored_contents
    
    def _engagement_score(self, metadata: Dict) -> float:
        """Calculate engagement score from video metrics."""
        views = metadata.get("view_count", 0)
        likes = metadata.get("like_count", 0)
        comments = metadata.get("comment_count", 0)
        shares = metadata.get("share_count", 0)
        
        if views == 0:
            return 0.0
        
        # Engagement rate with weighted actions
        engagement = (likes + comments * 2 + shares * 3) / views
        
        # Normalize to 0-1 (assuming max engagement rate of 0.2)
        return min(engagement / 0.2, 1.0)
    
    def _freshness_score(self, metadata: Dict) -> float:
        """Calculate freshness score based on video age."""
        import time
        
        created_at = metadata.get("created_at")
        if not created_at:
            return 0.5
        
        # Age in hours
        age_hours = (time.time() - created_at) / 3600
        
        # Exponential decay: 1.0 at 0 hours, 0.5 at 24 hours, 0.25 at 48 hours
        return np.exp(-age_hours / 24)
    
    def _creator_affinity_score(
        self,
        user_profile: Optional[Dict],
        metadata: Dict
    ) -> float:
        """Calculate affinity between user and creator."""
        if not user_profile:
            return 0.0
        
        creator_id = metadata.get("creator_id")
        if not creator_id:
            return 0.0
        
        # Check creator affinities in user profile
        creator_affinities = user_profile.get("creator_affinities", {})
        return creator_affinities.get(creator_id, 0.0)

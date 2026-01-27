"""Collaborative filtering for recommendations."""

import logging
from typing import List, Dict, Set, Optional

from app.config import Settings

logger = logging.getLogger(__name__)


class CollaborativeScorer:
    """
    Collaborative filtering: users with similar tastes liked similar videos.
    
    Uses user-user collaborative filtering approach:
    1. Find users with similar interaction patterns
    2. Recommend videos those similar users liked
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
        # In-memory caches (would be Redis in production)
        self.user_likes: Dict[str, Set[str]] = {}  # user_id -> set of video_ids
        self.video_likers: Dict[str, Set[str]] = {}  # video_id -> set of user_ids
        self.user_similarities: Dict[str, List[tuple]] = {}  # user_id -> [(similar_user, score)]
    
    async def get_collaborative_recommendations(
        self,
        user_id: str,
        limit: int = 100
    ) -> List[str]:
        """
        Get video recommendations based on similar users.
        
        Args:
            user_id: Target user
            limit: Maximum recommendations
        
        Returns:
            List of recommended video IDs
        """
        # Find similar users
        similar_users = await self._find_similar_users(user_id, top_k=20)
        
        if not similar_users:
            return []
        
        # Get user's liked videos to exclude
        user_likes = self.user_likes.get(user_id, set())
        
        # Collect videos liked by similar users
        video_scores: Dict[str, float] = {}
        
        for similar_user_id, similarity in similar_users:
            their_likes = self.user_likes.get(similar_user_id, set())
            
            for video_id in their_likes:
                if video_id not in user_likes:
                    video_scores[video_id] = video_scores.get(video_id, 0) + similarity
        
        # Sort by score
        sorted_videos = sorted(
            video_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [v[0] for v in sorted_videos[:limit]]
    
    async def score(
        self,
        user_id: str,
        video_id: str
    ) -> float:
        """
        Score how likely a user would like a video based on similar users.
        
        Args:
            user_id: Target user
            video_id: Video to score
        
        Returns:
            Score between 0 and 1
        """
        # Get similar users
        similar_users = await self._find_similar_users(user_id, top_k=20)
        
        if not similar_users:
            return 0.5
        
        # Get users who liked this video
        video_likers = self.video_likers.get(video_id, set())
        
        if not video_likers:
            return 0.5
        
        # Calculate weighted score based on similar users who liked
        total_weight = 0.0
        liked_weight = 0.0
        
        for similar_user_id, similarity in similar_users:
            total_weight += similarity
            if similar_user_id in video_likers:
                liked_weight += similarity
        
        if total_weight == 0:
            return 0.5
        
        return liked_weight / total_weight
    
    async def _find_similar_users(
        self,
        user_id: str,
        top_k: int = 20
    ) -> List[tuple]:
        """
        Find users with similar taste to the target user.
        
        Uses Jaccard similarity on liked videos.
        
        Returns:
            List of (user_id, similarity_score) tuples
        """
        # Check cache
        if user_id in self.user_similarities:
            return self.user_similarities[user_id][:top_k]
        
        user_likes = self.user_likes.get(user_id, set())
        
        if not user_likes:
            return []
        
        similarities = []
        
        for other_user_id, other_likes in self.user_likes.items():
            if other_user_id == user_id:
                continue
            
            # Jaccard similarity
            intersection = len(user_likes & other_likes)
            union = len(user_likes | other_likes)
            
            if union > 0:
                similarity = intersection / union
                if similarity > 0.1:  # Threshold
                    similarities.append((other_user_id, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Cache
        self.user_similarities[user_id] = similarities
        
        return similarities[:top_k]
    
    async def record_like(self, user_id: str, video_id: str):
        """Record a user liking a video (for building the model)."""
        if user_id not in self.user_likes:
            self.user_likes[user_id] = set()
        self.user_likes[user_id].add(video_id)
        
        if video_id not in self.video_likers:
            self.video_likers[video_id] = set()
        self.video_likers[video_id].add(user_id)
        
        # Invalidate similarity cache
        if user_id in self.user_similarities:
            del self.user_similarities[user_id]
    
    async def record_unlike(self, user_id: str, video_id: str):
        """Record a user unliking a video."""
        if user_id in self.user_likes:
            self.user_likes[user_id].discard(video_id)
        
        if video_id in self.video_likers:
            self.video_likers[video_id].discard(user_id)
        
        # Invalidate similarity cache
        if user_id in self.user_similarities:
            del self.user_similarities[user_id]


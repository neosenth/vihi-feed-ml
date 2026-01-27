"""Content similarity scoring using embeddings and database."""

import logging
from typing import List, Optional, Dict
import numpy as np

from app.config import Settings
from app.features.video_index import VideoIndex

logger = logging.getLogger(__name__)


class SimilarityScorer:
    """Scores videos based on content similarity to user preferences."""
    
    def __init__(self, settings: Settings, video_index: VideoIndex):
        self.settings = settings
        self.video_index = video_index
    
    async def get_similar_videos(
        self,
        embedding: List[float],
        limit: int = 100
    ) -> List[str]:
        """Find videos similar to the given embedding."""
        similar = await self.video_index.get_similar_videos(embedding, limit=limit)
        return [v for v, score in similar]
    
    async def score(
        self,
        user_profile: Optional[Dict],
        video_id: str
    ) -> float:
        """
        Score a video based on similarity to user's preferences.
        """
        if not user_profile or user_profile.get("embedding") is None:
            return 0.5  # Neutral score
        
        user_embedding = user_profile["embedding"]
        
        # Get video metadata (contains embedding in DB)
        metadata = await self.video_index.get_video_metadata([video_id])
        if video_id not in metadata:
            return 0.5
            
        # Refactor VideoIndex to return embedding if needed, 
        # but for individual scoring we can just do cosine similarity here if we have it
        
        # Actually, for performance, batch scoring is better.
        # This single-score method is used in _score_candidates.
        
        # Let's assume for now we just want a placeholder or 
        # we update VideoIndex.get_video_metadata to include embedding.
        
        return 0.5 # Placeholder until batch scoring is fully implemented


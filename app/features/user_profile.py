"""User profile feature store using SQLAlchemy."""

import logging
from typing import Dict, Optional, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import UserEngagementProfile
from app.database import AsyncSessionLocal

logger = logging.getLogger(__name__)


class UserProfileStore:
    """Stores and retrieves user preference profiles from PostgreSQL."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
    
    async def initialize(self):
        """Initialize the profile store."""
        logger.info("User profile store initialized (DB-backed)")
    
    async def get_profile(self, user_id: str) -> Optional[Dict]:
        """Get user's recommendation profile from DB."""
        async with AsyncSessionLocal() as session:
            query = select(UserEngagementProfile).where(UserEngagementProfile.user_id == user_id)
            result = await session.execute(query)
            profile = result.scalar_one_or_none()
            
            if not profile:
                return None
                
            return {
                "user_id": str(profile.user_id),
                "category_affinities": profile.category_affinities or {},
                "hashtag_affinities": profile.hashtag_affinities or {},
                "creator_affinities": profile.creator_affinities or {},
                "avg_watch_time_seconds": profile.avg_watch_time_seconds,
                "total_videos_watched": profile.total_videos_watched,
                "embedding": profile.embedding
            }
    
    async def update_profile(
        self,
        user_id: str,
        liked_video_id: Optional[str] = None,
        viewed_video_id: Optional[str] = None,
        video_metadata: Optional[Dict] = None
    ):
        """Update user profile in DB."""
        async with AsyncSessionLocal() as session:
            async with session.begin():
                query = select(UserEngagementProfile).where(UserEngagementProfile.user_id == user_id)
                result = await session.execute(query)
                profile = result.scalar_one_or_none()
                
                if not profile:
                    profile = UserEngagementProfile(user_id=user_id)
                    session.add(profile)
                
                # Update based on interaction
                if liked_video_id:
                    profile.total_likes = (profile.total_likes or 0) + 1
                    if video_metadata:
                        self._update_affinities(profile, video_metadata, weight=1.0)
                
                if viewed_video_id:
                    profile.total_videos_watched = (profile.total_videos_watched or 0) + 1
                    if video_metadata:
                        self._update_affinities(profile, video_metadata, weight=0.2)
                
            await session.commit()
    
    def _update_affinities(
        self,
        profile: UserEngagementProfile,
        video_metadata: Dict,
        weight: float
    ):
        """Update affinities in the profile model."""
        decay = 0.99
        
        # We need to create new dicts to ensure SQLAlchemy detects changes
        cat_affs = dict(profile.category_affinities or {})
        categories = video_metadata.get("categories", [])
        for cat in categories:
            cat_affs[cat] = cat_affs.get(cat, 0) * decay + weight
        profile.category_affinities = cat_affs
        
        hash_affs = dict(profile.hashtag_affinities or {})
        hashtags = video_metadata.get("hashtags", [])
        for tag in hashtags:
            hash_affs[tag] = hash_affs.get(tag, 0) * decay + weight
        profile.hashtag_affinities = hash_affs
        
        creator_affs = dict(profile.creator_affinities or {})
        creator_id = video_metadata.get("creator_id")
        if creator_id:
            creator_id_str = str(creator_id)
            creator_affs[creator_id_str] = creator_affs.get(creator_id_str, 0) * decay + weight
        profile.creator_affinities = creator_affs


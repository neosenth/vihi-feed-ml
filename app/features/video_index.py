"""Video index for recommendation retrieval using pgvector."""

import logging
from typing import Dict, List, Optional
from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

from app.config import Settings
from app.models import ContentMetadata
from app.database import AsyncSessionLocal

logger = logging.getLogger(__name__)


class VideoIndex:
    """
    Index of videos for efficient retrieval using PostgreSQL + pgvector.
    """
    
    def __init__(self, settings: Settings):
        self.settings = settings
    
    async def initialize(self):
        """Initialize the video index."""
        logger.info("Video index initialized (DB-backed)")
    
    async def get_nearby_videos(
        self,
        lat: float,
        lng: float,
        radius_km: float,
        limit: int = 100
    ) -> List[str]:
        """
        Get videos within a radius of a location.
        Uses PostGIS if available, or haversine-like calculation in DB.
        """
        async with AsyncSessionLocal() as session:
            # Simple bounding box or distance query (assuming PostGIS is enabled per Go service)
            # In Go they used: ST_SetSRID(ST_MakePoint($lon, $lat), 4326)::GEOGRAPHY
            
            # Using raw SQL for PostGIS distance query as it's cleaner than building ST_DWithin in SQLAlchemy core
            query = select(ContentMetadata.content_id).where(
                func.ST_DWithin(
                    func.ST_SetSRID(func.ST_MakePoint(ContentMetadata.longitude, ContentMetadata.latitude), 4326).cast(func.GEOGRAPHY),
                    func.ST_SetSRID(func.ST_MakePoint(lng, lat), 4326).cast(func.GEOGRAPHY),
                    radius_km * 1000
                )
            ).order_by(ContentMetadata.quality_score.desc()).limit(limit)
            
            result = await session.execute(query)
            return [str(row[0]) for row in result.all()]
    
    async def get_similar_videos(
        self,
        embedding: List[float],
        limit: int = 100,
        exclude_content_ids: Optional[List[str]] = None
    ) -> List[tuple]:
        """
        Get videos similar to an embedding using cosine similarity in pgvector.
        Returns list of (video_id, similarity_score).
        """
        async with AsyncSessionLocal() as session:
            # Cosine distance: <=>
            # Similarity = 1 - distance
            distance = ContentMetadata.embedding.cosine_distance(embedding)
            
            query = select(ContentMetadata.content_id, (1 - distance).label("similarity")).where(
                ContentMetadata.embedding.is_not(None)
            )
            
            if exclude_content_ids:
                query = query.where(ContentMetadata.content_id.notin_(exclude_content_ids))
                
            query = query.order_by(distance).limit(limit)
            
            result = await session.execute(query)
            return [(str(row[0]), float(row[1])) for row in result.all()]

    async def get_top_videos(self, limit: int = 100) -> List[str]:
        """Get top videos by quality score."""
        async with AsyncSessionLocal() as session:
            query = select(ContentMetadata.content_id).order_by(
                ContentMetadata.quality_score.desc()
            ).limit(limit)
            
            result = await session.execute(query)
            return [str(row[0]) for row in result.all()]
    
    async def get_video_metadata(
        self,
        video_ids: List[str]
    ) -> Dict[str, Dict]:
        """Get metadata for multiple videos."""
        if not video_ids:
            return {}
            
        async with AsyncSessionLocal() as session:
            query = select(ContentMetadata).where(ContentMetadata.content_id.in_(video_ids))
            result = await session.execute(query)
            
            metadata = {}
            for row in result.scalars():
                metadata[str(row.content_id)] = {
                    "content_id": str(row.content_id),
                    "creator_id": str(row.creator_id) if row.creator_id else None,
                    "latitude": row.latitude,
                    "longitude": row.longitude,
                    "view_count": row.view_count,
                    "like_count": row.like_count,
                    "comment_count": row.comment_count,
                    "share_count": row.share_count,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                    "quality_score": row.quality_score,
                }
            return metadata
    
    async def index_video(
        self,
        video_id: str,
        metadata: Dict
    ):
        """Add or update a video in the index."""
        async with AsyncSessionLocal() as session:
            async with session.begin():
                # Check if exists
                query = select(ContentMetadata).where(ContentMetadata.content_id == video_id)
                result = await session.execute(query)
                video = result.scalar_one_or_none()
                
                if not video:
                    video = ContentMetadata(content_id=video_id)
                    session.add(video)
                
                # Update fields
                if "creator_id" in metadata:
                    video.creator_id = metadata["creator_id"]
                if "latitude" in metadata:
                    video.latitude = metadata["latitude"]
                if "longitude" in metadata:
                    video.longitude = metadata["longitude"]
                if "view_count" in metadata:
                    video.view_count = metadata["view_count"]
                if "like_count" in metadata:
                    video.like_count = metadata["like_count"]
                if "comment_count" in metadata:
                    video.comment_count = metadata["comment_count"]
                if "share_count" in metadata:
                    video.share_count = metadata["share_count"]
                if "embedding" in metadata:
                    video.embedding = metadata["embedding"]
                
                # Re-calculate quality score
                video.quality_score = self._calculate_quality_score(metadata)
                
            await session.commit()
    
    def _calculate_quality_score(self, metadata: Dict) -> float:
        """Calculate quality score from engagement metrics."""
        views = int(metadata.get("view_count", 0))
        likes = int(metadata.get("like_count", 0))
        comments = int(metadata.get("comment_count", 0))
        shares = int(metadata.get("share_count", 0))
        
        if views == 0:
            return 0.0
        
        # Engagement rate
        engagement = (likes + comments * 2 + shares * 3) / views
        
        # Volume factor (log scale)
        import math
        volume = math.log10(max(views, 1)) / 6  # Normalize to ~1.0 at 1M views
        
        # Combined score
        return engagement * 0.7 + volume * 0.3

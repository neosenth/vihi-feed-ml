"""Database models for Feed ML service."""

from sqlalchemy import Column, String, Float, BigInteger, DateTime, JSON, ForeignKey, func
from sqlalchemy.dialects.postgresql import UUID
from pgvector.sqlalchemy import Vector
from app.database import Base

class ContentMetadata(Base):
    """Metadata and engagement scores for feed content."""
    __tablename__ = "content_scores"

    content_id = Column(UUID(as_uuid=True), primary_key=True)
    creator_id = Column(UUID(as_uuid=True), nullable=True)
    
    # Engagement metrics
    view_count = Column(BigInteger, default=0)
    like_count = Column(BigInteger, default=0)
    comment_count = Column(BigInteger, default=0)
    share_count = Column(BigInteger, default=0)
    bookmark_count = Column(BigInteger, default=0)
    
    engagement_rate = Column(Float, default=0.0)
    completion_rate = Column(Float, default=0.0)
    avg_watch_percentage = Column(Float, default=0.0)
    
    quality_score = Column(Float, default=0.0)
    
    # Location
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    
    # ML Features
    # Assuming 384 dimensions for embeddings (e.g., all-MiniLM-L6-v2)
    embedding = Column(Vector(384), nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())


class UserEngagementProfile(Base):
    """Aggregated user preferences and engagement history."""
    __tablename__ = "user_engagement_profiles"

    user_id = Column(UUID(as_uuid=True), primary_key=True)
    
    # Affinities (stored as JSON)
    category_affinities = Column(JSON, default={})
    hashtag_affinities = Column(JSON, default={})
    creator_affinities = Column(JSON, default={})
    
    # Aggregated metrics
    avg_watch_time_seconds = Column(Float, default=0.0)
    like_rate = Column(Float, default=0.0)
    
    total_videos_watched = Column(BigInteger, default=0)
    total_likes = Column(BigInteger, default=0)
    
    # Global user embedding for collaborative filtering
    embedding = Column(Vector(384), nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

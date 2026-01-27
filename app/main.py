"""Main entry point for vihi-feed-ml Connect-RPC service."""

import logging
import uvicorn
from typing import List, Optional, Dict

from connectrpc.request import RequestContext
from connectrpc.errors import ConnectError
from connectrpc.code import Code

import feed.v1.feed_ml_pb2 as feed_ml_pb2
from feed.v1.feed_ml_connect import FeedMLService, FeedMLServiceASGIApplication

from app.config import settings
from app.services.recommender import RecommendationService, RecommendationRequest

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class FeedMLHandler(FeedMLService):
    """Implementation of the FeedMLService."""
    
    def __init__(self, recommender: RecommendationService):
        self.recommender = recommender

    async def get_recommendations(
        self, 
        request: feed_ml_pb2.GetRecommendationsRequest, 
        ctx: RequestContext
    ) -> feed_ml_pb2.GetRecommendationsResponse:
        """Get personalized video recommendations."""
        logger.info(f"Received recommendation request for user {request.user_id}")
        
        try:
            rec_request = RecommendationRequest(
                user_id=request.user_id,
                user_lat=request.location.latitude if request.location.latitude != 0 else None,
                user_lng=request.location.longitude if request.location.longitude != 0 else None,
                count=request.count or 50,
                exclude_video_ids=list(request.exclude_video_ids),
                feed_type=request.feed_type
            )
            
            scored_videos = await self.recommender.get_recommendations(rec_request)
            
            response = feed_ml_pb2.GetRecommendationsResponse()
            for v in scored_videos:
                scored_v = response.videos.add()
                scored_v.video_id = v.video_id
                scored_v.score = v.score
                # Fill score breakdown
                for k, val in v.score_breakdown.items():
                    scored_v.score_breakdown[k] = val
                    
            return response
            
        except Exception as e:
            logger.error(f"Recommendation error: {e}", exc_info=True)
            raise ConnectError(Code.INTERNAL, str(e))


# Main application instance
recommender = RecommendationService(settings)
handler = FeedMLHandler(recommender)
app = FeedMLServiceASGIApplication(handler)


async def initialize():
    """Manual initialization of services."""
    logger.info("Initializing vihi-feed-ml service...")
    await recommender.initialize()
    logger.info("Service initialized and ready")


if __name__ == "__main__":
    import asyncio
    # Simple way to initialize before uvicorn takes over
    asyncio.run(initialize())
    
    uvicorn.run(
        app,  # Pass the app object directly
        host=settings.service_host,
        port=settings.service_port,
    )


"""Main entry point for vihi-feed-ml."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time

import uvicorn
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from connectrpc.request import RequestContext

from feed.v1 import feed_ml_pb2, feed_pb2
from feed.v1.feed_ml_connect import FeedMLService, FeedMLServiceASGIApplication

from app.clients.content_client import ContentClient
from app.clients.gig_client import GigClient
from app.clients.user_client import UserClient
from app.config import settings
from app.domain import NotificationRecipientRankingRequest, RecommendationRequest
from app.observability import (
    AdminServer,
    AdminState,
    InFlightLimiter,
    record_notification_recipient_ranking,
    record_recommendation,
)
from app.repositories.feature_store import FeatureStoreRepository
from app.services.embedding import HashingSVDProvider
from app.services.feature_updates import FeatureUpdateService
from app.services.maintenance import FeatureMaintenanceService
from app.services.normalizer import EventNormalizer
from app.services.recommender import RecommendationService
from app.services.runtime import FeedMLRuntime


logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class FeedMLHandler(FeedMLService):
    """Connect-RPC handler for ML recommendations."""

    def __init__(
        self,
        recommender: RecommendationService,
        limiter: InFlightLimiter,
        maintenance: FeatureMaintenanceService,
    ):
        self.recommender = recommender
        self.limiter = limiter
        self.maintenance = maintenance

    async def get_recommendations(
        self,
        request: feed_ml_pb2.GetRecommendationsRequest,
        ctx: RequestContext,
    ) -> feed_ml_pb2.GetRecommendationsResponse:
        started_at = time.perf_counter()
        surface_name = feed_ml_pb2.RankingSurface.Name(request.surface).lower().replace(
            "ranking_surface_", ""
        )
        if not request.user_id:
            record_recommendation(
                surface=surface_name,
                outcome="invalid",
                duration_seconds=time.perf_counter() - started_at,
                candidate_count=len(request.candidate_content_ids),
                returned_count=0,
                used_fallback_features=False,
            )
            raise ConnectError(Code.INVALID_ARGUMENT, "user_id is required")

        acquired = False
        try:
            if not self.limiter.try_acquire():
                record_recommendation(
                    surface=surface_name,
                    outcome="resource_exhausted",
                    duration_seconds=time.perf_counter() - started_at,
                    candidate_count=len(request.candidate_content_ids),
                    returned_count=0,
                    used_fallback_features=False,
                )
                raise ConnectError(Code.RESOURCE_EXHAUSTED, "feed-ml overloaded")
            acquired = True
            viewer_lat = None
            viewer_lng = None
            if request.HasField("viewer_location"):
                viewer_lat = request.viewer_location.latitude
                viewer_lng = request.viewer_location.longitude

            feed_type_name = feed_pb2.FeedType.Name(request.feed_type).lower().replace("feed_type_", "")
            show_only_nearby_gigs = False
            gig_radius_km = 0
            if request.HasField("discovery_policy"):
                show_only_nearby_gigs = request.discovery_policy.show_only_nearby_gigs
                gig_radius_km = request.discovery_policy.gig_radius_km

            response = await self.recommender.get_recommendations(
                RecommendationRequest(
                    user_id=request.user_id,
                    limit=request.limit or settings.final_recommendations,
                    exclude_content_ids=list(request.exclude_content_ids),
                    feed_type=feed_type_name,
                    viewer_lat=viewer_lat,
                    viewer_lng=viewer_lng,
                    surface=surface_name,
                    candidate_content_ids=list(request.candidate_content_ids),
                    include_score_breakdown=request.include_score_breakdown,
                    request_id=request.request_id,
                    show_only_nearby_gigs=show_only_nearby_gigs,
                    gig_radius_km=gig_radius_km,
                )
            )

            proto_response = feed_ml_pb2.GetRecommendationsResponse(
                model_version=response.model_version,
                used_fallback_features=response.used_fallback_features,
            )
            for item in response.contents:
                proto_item = proto_response.contents.add()
                proto_item.content_id = item.content_id
                proto_item.score = item.score
                for key, value in item.score_breakdown.items():
                    proto_item.score_breakdown[key] = value
            record_recommendation(
                surface=surface_name,
                outcome="success",
                duration_seconds=time.perf_counter() - started_at,
                candidate_count=len(request.candidate_content_ids),
                returned_count=len(response.contents),
                used_fallback_features=response.used_fallback_features,
            )
            return proto_response
        except ConnectError:
            raise
        except Exception as exc:
            logger.exception("get_recommendations failed error_type=%s", exc.__class__.__name__)
            record_recommendation(
                surface=surface_name,
                outcome="error",
                duration_seconds=time.perf_counter() - started_at,
                candidate_count=len(request.candidate_content_ids),
                returned_count=0,
                used_fallback_features=False,
            )
            raise ConnectError(Code.INTERNAL, "internal recommendation error")
        finally:
            if acquired:
                self.limiter.release()

    async def rank_notification_recipients(
        self,
        request: feed_ml_pb2.RankNotificationRecipientsRequest,
        ctx: RequestContext,
    ) -> feed_ml_pb2.RankNotificationRecipientsResponse:
        started_at = time.perf_counter()
        lane_name = feed_ml_pb2.NotificationRankingSurface.Name(request.surface).lower().replace(
            "notification_ranking_surface_", ""
        )
        if not request.content_id or not request.creator_id:
            record_notification_recipient_ranking(
                lane=lane_name,
                outcome="invalid",
                duration_seconds=time.perf_counter() - started_at,
                candidate_count=0,
                returned_count=0,
                threshold_drops=0,
                used_fallback_features=False,
            )
            raise ConnectError(Code.INVALID_ARGUMENT, "content_id and creator_id are required")

        acquired = False
        try:
            if not self.limiter.try_acquire():
                record_notification_recipient_ranking(
                    lane=lane_name,
                    outcome="resource_exhausted",
                    duration_seconds=time.perf_counter() - started_at,
                    candidate_count=0,
                    returned_count=0,
                    threshold_drops=0,
                    used_fallback_features=False,
                )
                raise ConnectError(Code.RESOURCE_EXHAUSTED, "feed-ml overloaded")
            acquired = True
            response = await self.recommender.rank_notification_recipients(
                NotificationRecipientRankingRequest(
                    content_id=request.content_id,
                    creator_id=request.creator_id,
                    surface=lane_name,
                    limit=request.limit or settings.notification_interest_candidate_limit,
                    exclude_user_ids=list(request.exclude_user_ids),
                    candidate_user_ids=list(request.candidate_user_ids),
                    gig_latitude=request.gig_latitude,
                    gig_longitude=request.gig_longitude,
                    gig_radius_km=request.gig_radius_km,
                )
            )
            proto_response = feed_ml_pb2.RankNotificationRecipientsResponse(
                model_version=response.model_version,
                used_fallback_features=response.used_fallback_features,
                item_not_ingested=response.item_not_ingested,
                candidate_count=response.candidate_count,
                threshold_drops=response.threshold_drops,
            )
            for item in response.recipients:
                proto_item = proto_response.recipients.add()
                proto_item.user_id = item.user_id
                proto_item.score = item.score
                if item.lane == "following":
                    proto_item.lane = feed_pb2.NotificationRecipientLane.NOTIFICATION_RECIPIENT_LANE_FOLLOWING
                elif item.lane == "gig_nearby":
                    proto_item.lane = feed_pb2.NotificationRecipientLane.NOTIFICATION_RECIPIENT_LANE_GIG_NEARBY
                else:
                    proto_item.lane = feed_pb2.NotificationRecipientLane.NOTIFICATION_RECIPIENT_LANE_INTEREST
            record_notification_recipient_ranking(
                lane=lane_name,
                outcome="success",
                duration_seconds=time.perf_counter() - started_at,
                candidate_count=response.candidate_count,
                returned_count=len(response.recipients),
                threshold_drops=response.threshold_drops,
                used_fallback_features=response.used_fallback_features,
            )
            return proto_response
        except ConnectError:
            raise
        except Exception as exc:
            logger.exception("rank_notification_recipients failed error_type=%s", exc.__class__.__name__)
            record_notification_recipient_ranking(
                lane=lane_name,
                outcome="error",
                duration_seconds=time.perf_counter() - started_at,
                candidate_count=0,
                returned_count=0,
                threshold_drops=0,
                used_fallback_features=False,
            )
            raise ConnectError(Code.INTERNAL, "internal notification recipient ranking error")
        finally:
            if acquired:
                self.limiter.release()

    async def ensure_item_ingested(
        self,
        request: feed_ml_pb2.EnsureItemIngestedRequest,
        ctx: RequestContext,
    ) -> feed_ml_pb2.EnsureItemIngestedResponse:
        if not request.content_id:
            raise ConnectError(Code.INVALID_ARGUMENT, "content_id is required")
        acquired = False
        try:
            if not self.limiter.try_acquire():
                raise ConnectError(Code.RESOURCE_EXHAUSTED, "feed-ml overloaded")
            acquired = True
            ingested, is_rankable = await self.maintenance.ensure_item_ingested(
                request.content_id, request.creator_id
            )
            return feed_ml_pb2.EnsureItemIngestedResponse(
                ingested=ingested,
                is_rankable=is_rankable,
            )
        except ConnectError:
            raise
        except Exception as exc:
            logger.exception("ensure_item_ingested failed error_type=%s", exc.__class__.__name__)
            raise ConnectError(Code.INTERNAL, "internal ensure item ingested error")
        finally:
            if acquired:
                self.limiter.release()


def build_dependencies():
    repository = FeatureStoreRepository(settings)
    content_client = ContentClient(settings)
    gig_client = GigClient(settings)
    user_client = UserClient(settings)
    embedding_provider = HashingSVDProvider(settings)
    feature_updates = FeatureUpdateService(
        settings=settings,
        repository=repository,
        content_client=content_client,
        gig_client=gig_client,
        embedding_provider=embedding_provider,
    )
    maintenance = FeatureMaintenanceService(
        settings=settings,
        repository=repository,
        content_client=content_client,
        gig_client=gig_client,
        feature_updates=feature_updates,
    )
    recommender = RecommendationService(settings, repository)
    runtime = FeedMLRuntime(
        settings=settings,
        repository=repository,
        normalizer=EventNormalizer(),
        feature_updates=feature_updates,
        maintenance=maintenance,
        embedding_provider=embedding_provider,
    )
    return {
        "repository": repository,
        "content_client": content_client,
        "gig_client": gig_client,
        "user_client": user_client,
        "embedding_provider": embedding_provider,
        "feature_updates": feature_updates,
        "maintenance": maintenance,
        "recommender": recommender,
        "runtime": runtime,
    }


async def run_server() -> None:
    deps = build_dependencies()
    recommender: RecommendationService = deps["recommender"]
    maintenance: FeatureMaintenanceService = deps["maintenance"]
    runtime: FeedMLRuntime = deps["runtime"]
    admin_state = AdminState(
        require_database=True,
        require_nats=settings.enable_consumers or settings.enable_background_jobs,
        require_consumer_activity=settings.enable_consumers,
    )
    admin_server = AdminServer(settings.service_host, settings.feed_ml_admin_port, admin_state)
    limiter = InFlightLimiter(settings.feed_ml_max_in_flight)
    runtime.bind_admin_state(admin_state)
    admin_server.start()
    await recommender.initialize()
    await runtime.start()
    admin_state.set_started(True)
    app = FeedMLServiceASGIApplication(FeedMLHandler(recommender, limiter, maintenance))
    config = uvicorn.Config(
        app,
        host=settings.service_host,
        port=settings.service_port,
        log_level=settings.log_level.lower(),
    )
    server = uvicorn.Server(config)
    try:
        await server.serve()
    finally:
        admin_state.set_started(False)
        await runtime.stop()
        admin_server.stop()


async def run_command(args: argparse.Namespace) -> None:
    deps = build_dependencies()
    maintenance: FeatureMaintenanceService = deps["maintenance"]
    if args.command == "serve":
        await run_server()
        return
    if args.command == "bootstrap-content-catalog":
        await maintenance.bootstrap_content_catalog()
        return
    if args.command == "bootstrap-follow-graph":
        await maintenance.bootstrap_follow_graph()
        return
    if args.command == "bootstrap-recent-interactions":
        await maintenance.bootstrap_recent_interactions(
            lookback_hours=args.lookback_hours,
            lookback_days=args.lookback_days,
        )
        return
    if args.command == "reconcile-pending-gig-mappings":
        await maintenance.reconcile_pending_gig_mappings(limit=args.limit)
        return
    if args.command == "recompute-candidate-stats":
        await maintenance.recompute_candidate_stats(days=args.days)
        return
    if args.command == "rebuild-user-profile":
        await maintenance.rebuild_user_profile(args.user_id)
        return
    if args.command == "rebuild-item-features":
        await maintenance.rebuild_item_features(args.content_id)
        return
    if args.command == "replay-dead-letters":
        result = await maintenance.replay_dead_letters(limit=args.limit, subject=args.subject)
        print(result)
        return
    raise SystemExit(f"unknown command: {args.command}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="vihi-feed-ml")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("serve")
    subparsers.add_parser("bootstrap-content-catalog")
    subparsers.add_parser("bootstrap-follow-graph")

    interactions = subparsers.add_parser("bootstrap-recent-interactions")
    interactions.add_argument("--lookback-hours", type=int, default=None)
    interactions.add_argument("--lookback-days", type=int, default=None)

    reconcile = subparsers.add_parser("reconcile-pending-gig-mappings")
    reconcile.add_argument("--limit", type=int, default=200)

    recompute = subparsers.add_parser("recompute-candidate-stats")
    recompute.add_argument("--days", type=int, default=None)

    rebuild_user = subparsers.add_parser("rebuild-user-profile")
    rebuild_user.add_argument("--user-id", required=True)

    rebuild_item = subparsers.add_parser("rebuild-item-features")
    rebuild_item.add_argument("--content-id", required=True)

    dead_letters = subparsers.add_parser("replay-dead-letters")
    dead_letters.add_argument("--limit", type=int, default=100)
    dead_letters.add_argument("--subject", default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.command:
        args.command = "serve"
    asyncio.run(run_command(args))


if __name__ == "__main__":
    main()

"""Python-side defaults for ML ORM models.

SQLAlchemy column defaults are applied during flush, but the consumer mutates
new ORM objects before that point. These helpers keep arithmetic and JSON map
updates safe for first-time rows and for repair jobs that touch partial objects.
"""

from __future__ import annotations

from typing import Any

from app.models import MLCandidateStat, MLItemFeature, MLUserProfile


USER_PROFILE_MAP_FIELDS = (
    "creator_affinities",
    "hashtag_affinities",
    "gig_type_affinities",
    "local_preference_hints",
)
USER_PROFILE_INT_FIELDS = (
    "total_views",
    "total_completions",
    "total_likes",
    "total_comments",
    "total_shares",
    "total_bookmarks",
    "total_skips",
    "total_quotes",
    "total_hires",
    "total_gig_completions",
)
USER_PROFILE_FLOAT_FIELDS = (
    "avg_watch_time_seconds",
    "completion_tendency",
    "share_tendency",
    "bookmark_tendency",
    "conversion_tendency",
)

ITEM_LIST_FIELDS = ("hashtags", "mentions")
ITEM_INT_FIELDS = (
    "gig_quote_count",
    "total_view_count",
    "total_like_count",
    "total_comment_count",
    "total_share_count",
    "total_bookmark_count",
    "total_quote_count",
    "total_hire_count",
    "total_view_completion_count",
    "total_gig_completion_count",
    "total_skip_count",
    "total_replay_count",
    "total_loop_count",
)
ITEM_FLOAT_FIELDS = ("quality_score", "conversion_score")

CANDIDATE_STAT_INT_FIELDS = (
    "view_count",
    "completion_count",
    "skip_count",
    "replay_count",
    "share_count",
    "bookmark_count",
    "like_count",
    "comment_count",
    "quote_count",
    "hire_count",
    "completion_conversion_count",
)
CANDIDATE_STAT_FLOAT_FIELDS = (
    "engagement_score",
    "quality_score",
    "conversion_score",
)


def coalesce_int(value: Any) -> int:
    return max(0, int(value or 0))


def coalesce_float(value: Any) -> float:
    return float(value or 0.0)


def normalize_user_profile_defaults(profile: MLUserProfile) -> MLUserProfile:
    for field_name in USER_PROFILE_MAP_FIELDS:
        if getattr(profile, field_name, None) is None:
            setattr(profile, field_name, {})
    for field_name in USER_PROFILE_INT_FIELDS:
        if getattr(profile, field_name, None) is None:
            setattr(profile, field_name, 0)
    for field_name in USER_PROFILE_FLOAT_FIELDS:
        if getattr(profile, field_name, None) is None:
            setattr(profile, field_name, 0.0)
    return profile


def normalize_item_feature_defaults(item: MLItemFeature) -> MLItemFeature:
    if getattr(item, "caption", None) is None:
        item.caption = ""
    for field_name in ITEM_LIST_FIELDS:
        if getattr(item, field_name, None) is None:
            setattr(item, field_name, [])
    if getattr(item, "is_rankable", None) is None:
        item.is_rankable = False
    for field_name in ITEM_INT_FIELDS:
        if getattr(item, field_name, None) is None:
            setattr(item, field_name, 0)
    for field_name in ITEM_FLOAT_FIELDS:
        if getattr(item, field_name, None) is None:
            setattr(item, field_name, 0.0)
    return item


def normalize_candidate_stat_defaults(stat: MLCandidateStat) -> MLCandidateStat:
    for field_name in CANDIDATE_STAT_INT_FIELDS:
        if getattr(stat, field_name, None) is None:
            setattr(stat, field_name, 0)
    for field_name in CANDIDATE_STAT_FLOAT_FIELDS:
        if getattr(stat, field_name, None) is None:
            setattr(stat, field_name, 0.0)
    return stat

"""Operational metrics and lightweight admin server for vihi-feed-ml."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest


logger = logging.getLogger(__name__)


recommendation_requests_total = Counter(
    "feed_ml_recommendation_requests_total",
    "Recommendation requests by surface and outcome.",
    ["surface", "outcome"],
)
recommendation_request_duration_seconds = Histogram(
    "feed_ml_recommendation_duration_seconds",
    "Recommendation request duration by surface and outcome.",
    ["surface", "outcome"],
)
recommendation_candidates = Histogram(
    "feed_ml_recommendation_candidate_count",
    "Candidate counts for recommendation requests.",
    ["surface"],
    buckets=(10, 25, 50, 100, 150, 200, 300, 500),
)
recommendation_returned = Histogram(
    "feed_ml_recommendation_returned_count",
    "Returned result counts for recommendation requests.",
    ["surface"],
    buckets=(10, 25, 50, 100, 150, 200, 300, 500),
)
used_fallback_features_total = Counter(
    "feed_ml_used_fallback_features_total",
    "Requests that used fallback features.",
    ["surface"],
)
recommendation_in_flight = Gauge(
    "feed_ml_recommendation_in_flight",
    "In-flight recommendation requests.",
)
notification_recipient_requests_total = Counter(
    "feed_ml_notification_recipient_requests_total",
    "Notification recipient ranking requests by lane and outcome.",
    ["lane", "outcome"],
)
notification_recipient_duration_seconds = Histogram(
    "feed_ml_notification_recipient_duration_seconds",
    "Notification recipient ranking duration by lane and outcome.",
    ["lane", "outcome"],
)
notification_candidate_count = Histogram(
    "feed_ml_notification_candidate_count",
    "Candidate counts considered for notification ranking.",
    ["lane"],
    buckets=(10, 25, 50, 100, 150, 250, 500, 1000),
)
notification_returned_count = Histogram(
    "feed_ml_notification_returned_count",
    "Recipient counts returned for notification ranking.",
    ["lane"],
    buckets=(10, 25, 50, 100, 150, 250, 500),
)
notification_threshold_drops_total = Counter(
    "feed_ml_notification_threshold_drops_total",
    "Recipient candidates dropped by ranking threshold.",
    ["lane"],
)
notification_fallback_features_total = Counter(
    "feed_ml_notification_fallback_features_total",
    "Notification recipient requests that used fallback features.",
    ["lane"],
)
consumer_events_total = Counter(
    "feed_ml_consumer_events_total",
    "Consumer outcomes by subject and outcome.",
    ["subject", "outcome"],
)
consumer_failures_total = Counter(
    "feed_ml_consumer_failures_total",
    "Consumer failures by subject and bounded exception class.",
    ["subject", "error_class"],
)
pending_gig_reconcile = Gauge(
    "feed_ml_pending_gig_reconcile",
    "Pending gig-linked events waiting for content resolution.",
)
pending_embedding_jobs = Gauge(
    "feed_ml_pending_embedding_jobs",
    "Pending embedding jobs.",
)
admin_ready = Gauge(
    "feed_ml_admin_ready",
    "Admin readiness state for vihi-feed-ml.",
)
overload_rejections_total = Counter(
    "feed_ml_overload_rejections_total",
    "Recommendation requests rejected because max in-flight was exceeded.",
)
dependency_state = Gauge(
    "feed_ml_dependency_state",
    "Dependency health state for vihi-feed-ml where 1 means healthy and 0 means degraded.",
    ["dependency"],
)
dependency_checks_total = Counter(
    "feed_ml_dependency_checks_total",
    "Dependency health checks by dependency and outcome.",
    ["dependency", "outcome"],
)
consumer_activity_age_seconds = Gauge(
    "feed_ml_consumer_activity_age_seconds",
    "Seconds since the consumer runtime last showed activity.",
)


def sanitize_label(value: str | None, fallback: str = "unknown") -> str:
    value = (value or "").strip().lower()
    if not value:
        return fallback
    return (
        value.replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace(".", "_")
        .replace(":", "_")
    )


def record_recommendation(
    *,
    surface: str,
    outcome: str,
    duration_seconds: float,
    candidate_count: int,
    returned_count: int,
    used_fallback_features: bool,
) -> None:
    surface = sanitize_label(surface)
    outcome = sanitize_label(outcome)
    recommendation_requests_total.labels(surface=surface, outcome=outcome).inc()
    recommendation_request_duration_seconds.labels(surface=surface, outcome=outcome).observe(
        max(duration_seconds, 0.0)
    )
    recommendation_candidates.labels(surface=surface).observe(max(candidate_count, 0))
    recommendation_returned.labels(surface=surface).observe(max(returned_count, 0))
    if used_fallback_features:
        used_fallback_features_total.labels(surface=surface).inc()


def record_notification_recipient_ranking(
    *,
    lane: str,
    outcome: str,
    duration_seconds: float,
    candidate_count: int,
    returned_count: int,
    threshold_drops: int,
    used_fallback_features: bool,
) -> None:
    lane = sanitize_label(lane)
    outcome = sanitize_label(outcome)
    notification_recipient_requests_total.labels(lane=lane, outcome=outcome).inc()
    notification_recipient_duration_seconds.labels(lane=lane, outcome=outcome).observe(
        max(duration_seconds, 0.0)
    )
    notification_candidate_count.labels(lane=lane).observe(max(candidate_count, 0))
    notification_returned_count.labels(lane=lane).observe(max(returned_count, 0))
    if threshold_drops > 0:
        notification_threshold_drops_total.labels(lane=lane).inc(threshold_drops)
    if used_fallback_features:
        notification_fallback_features_total.labels(lane=lane).inc()


def record_consumer_event(subject: str, outcome: str) -> None:
    consumer_events_total.labels(
        subject=sanitize_label(subject),
        outcome=sanitize_label(outcome),
    ).inc()


def record_consumer_failure(subject: str, exc: BaseException) -> None:
    record_consumer_event(subject, "failure")
    consumer_failures_total.labels(
        subject=sanitize_label(subject),
        error_class=sanitize_label(exc.__class__.__name__),
    ).inc()


def set_pending_counts(*, pending_gig_events: int, pending_embedding_job_count: int) -> None:
    pending_gig_reconcile.set(max(pending_gig_events, 0))
    pending_embedding_jobs.set(max(pending_embedding_job_count, 0))


def record_dependency_check(dependency: str, healthy: bool) -> None:
    dependency_checks_total.labels(
        dependency=sanitize_label(dependency),
        outcome="success" if healthy else "failure",
    ).inc()


def set_dependency_state_metric(dependency: str, healthy: bool) -> None:
    dependency_state.labels(dependency=sanitize_label(dependency)).set(1.0 if healthy else 0.0)


def set_consumer_activity_age(seconds: float) -> None:
    consumer_activity_age_seconds.set(max(seconds, 0.0))


class InFlightLimiter:
    """Thread-safe in-flight guard for recommendation RPCs."""

    def __init__(self, max_in_flight: int):
        self.max_in_flight = max_in_flight
        self._lock = threading.Lock()
        self._current = 0
        recommendation_in_flight.set(0)

    def try_acquire(self) -> bool:
        if self.max_in_flight <= 0:
            with self._lock:
                self._current += 1
                recommendation_in_flight.set(self._current)
            return True
        with self._lock:
            if self._current >= self.max_in_flight:
                overload_rejections_total.inc()
                return False
            self._current += 1
            recommendation_in_flight.set(self._current)
            return True

    def release(self) -> None:
        with self._lock:
            self._current = max(0, self._current - 1)
            recommendation_in_flight.set(self._current)

    @contextmanager
    def acquire(self) -> Iterator[None]:
        if not self.try_acquire():
            raise RuntimeError("max in-flight exceeded")
        try:
            yield
        finally:
            self.release()


class AdminState:
    """Mutable readiness state shared with the admin HTTP server."""

    def __init__(
        self,
        *,
        require_database: bool,
        require_nats: bool,
        require_consumer_activity: bool,
    ) -> None:
        self._lock = threading.Lock()
        self._started = False
        self._require_database = require_database
        self._require_nats = require_nats
        self._require_consumer_activity = require_consumer_activity
        self._dependencies = {
            "database": not require_database,
            "nats": not require_nats,
            "consumer": not require_consumer_activity,
        }
        admin_ready.set(0)
        for dependency, healthy in self._dependencies.items():
            set_dependency_state_metric(dependency, healthy)

    def set_started(self, started: bool) -> None:
        with self._lock:
            self._started = started
            self._sync_locked()

    def set_dependency_health(self, dependency: str, healthy: bool) -> None:
        dependency = sanitize_label(dependency)
        with self._lock:
            self._dependencies[dependency] = healthy
            set_dependency_state_metric(dependency, healthy)
            self._sync_locked()

    def is_ready(self) -> bool:
        with self._lock:
            return self._compute_ready_locked()

    def _compute_ready_locked(self) -> bool:
        if not self._started:
            return False
        if self._require_database and not self._dependencies.get("database", False):
            return False
        if self._require_nats and not self._dependencies.get("nats", False):
            return False
        if self._require_consumer_activity and not self._dependencies.get("consumer", False):
            return False
        return True

    def _sync_locked(self) -> None:
        admin_ready.set(1 if self._compute_ready_locked() else 0)


class AdminServer:
    """Small HTTP server for /metrics, /health, and /ready."""

    def __init__(self, host: str, port: int, state: AdminState):
        self.host = host
        self.port = port
        self.state = state
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/metrics":
                    payload = generate_latest()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", CONTENT_TYPE_LATEST)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/health":
                    payload = b"OK"
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/ready":
                    payload = b"READY" if state.is_ready() else b"NOT_READY"
                    status = HTTPStatus.OK if state.is_ready() else HTTPStatus.SERVICE_UNAVAILABLE
                    self.send_response(status)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def log_message(self, format: str, *args) -> None:  # noqa: A003
                logger.debug("admin_http " + format, *args)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("feed-ml admin server listening on %s:%s", self.host, self.port)

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

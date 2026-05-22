from __future__ import annotations

from app.observability import AdminState, InFlightLimiter, consumer_failures_total, record_consumer_failure


def test_admin_state_requires_dependencies_before_ready() -> None:
    state = AdminState(
        require_database=True,
        require_nats=True,
        require_consumer_activity=True,
    )

    assert state.is_ready() is False

    state.set_started(True)
    state.set_dependency_health("database", True)
    state.set_dependency_health("nats", True)
    assert state.is_ready() is False

    state.set_dependency_health("consumer", True)
    assert state.is_ready() is True


def test_admin_state_ignores_optional_dependencies() -> None:
    state = AdminState(
        require_database=True,
        require_nats=False,
        require_consumer_activity=False,
    )

    state.set_started(True)
    state.set_dependency_health("database", True)
    assert state.is_ready() is True


def test_inflight_limiter_release_never_goes_negative() -> None:
    limiter = InFlightLimiter(1)

    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False

    limiter.release()
    limiter.release()

    assert limiter.try_acquire() is True


def test_consumer_failure_records_bounded_error_class() -> None:
    labels = {
        "subject": "vihi_interaction_engagement_events_v1",
        "error_class": "runtimeerror",
    }
    before = consumer_failures_total.labels(**labels)._value.get()

    record_consumer_failure("vihi.interaction.engagement.events.v1", RuntimeError("boom"))

    after = consumer_failures_total.labels(**labels)._value.get()
    assert after == before + 1

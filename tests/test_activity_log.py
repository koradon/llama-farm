from datetime import UTC, datetime, timedelta

from llm_home_lab.observability.activity_log import (
    ActivityLog,
    client_label_from_headers,
)


def test_ring_buffer_drops_oldest_when_full():
    log = ActivityLog(max_entries=3)
    base = datetime(2026, 1, 1, tzinfo=UTC)

    log.record(
        at=base,
        model="m1",
        node="n1",
        duration_ms=1.0,
        status="completed",
        client="c1",
    )
    log.record(
        at=base + timedelta(seconds=1),
        model="m2",
        node="n2",
        duration_ms=2.0,
        status="failed",
        client="c2",
    )
    log.record(
        at=base + timedelta(seconds=2),
        model="m3",
        node="n3",
        duration_ms=3.0,
        status="completed",
        client="c3",
    )
    log.record(
        at=base + timedelta(seconds=3),
        model="m4",
        node="n4",
        duration_ms=4.0,
        status="completed",
        client="c4",
    )

    recent = log.recent(limit=10, at=base + timedelta(seconds=3))

    assert [entry.model for entry in recent] == ["m4", "m3", "m2"]


def test_client_label_prefers_x_client_header():
    label = client_label_from_headers(
        x_client="llm-ask",
        user_agent="curl/8.7.1",
    )

    assert label == "llm-ask"


def test_client_label_shortens_user_agent():
    label = client_label_from_headers(x_client=None, user_agent="CustomBot/2.0 (compatible)")

    assert label == "CustomBot"


def test_recent_filters_by_model_client_and_age():
    log = ActivityLog(max_entries=100)
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    log.record(
        at=base - timedelta(minutes=10),
        model="old",
        node="n1",
        duration_ms=1.0,
        status="completed",
        client="curate",
    )
    log.record(
        at=base - timedelta(minutes=1),
        model="gemma",
        node="n2",
        duration_ms=2.0,
        status="completed",
        client="llm-ask",
    )
    log.record(
        at=base,
        model="gemma",
        node="n3",
        duration_ms=3.0,
        status="failed",
        client="llm-ask",
    )

    filtered = log.recent(
        limit=10,
        model="gemma",
        client="llm-ask",
        max_age=timedelta(minutes=5),
        at=base,
    )

    assert len(filtered) == 2
    assert filtered[0].status == "failed"
    assert filtered[1].status == "completed"

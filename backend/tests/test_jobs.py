from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from auraflow import db
from auraflow.api import jobs as jobs_api
from auraflow.app import app
from auraflow.jobs import JobConflictError, JobCoordinator, PHASES


def _wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not reached")


def test_fifo_single_slot_and_queued_ahead_updates() -> None:
    coordinator = JobCoordinator()
    releases = {meeting_id: threading.Event() for meeting_id in (1, 2, 3)}
    started = {meeting_id: threading.Event() for meeting_id in (1, 2, 3)}
    order: list[int] = []
    active = 0
    max_active = 0
    guard = threading.Lock()

    def work(meeting_id: int):
        def run(ctx) -> None:
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
                order.append(meeting_id)
            started[meeting_id].set()
            releases[meeting_id].wait(2)
            ctx.check_cancelled()
            with guard:
                active -= 1

        return run

    try:
        coordinator.submit(1, "transcribe", work(1))
        assert started[1].wait(1)
        coordinator.submit(2, "summary", work(2))
        coordinator.submit(3, "diarize", work(3))

        jobs = coordinator.list_jobs()
        assert [(job["meeting_id"], job["state"], job["queued_ahead"]) for job in jobs] == [
            (1, "running", 0),
            (2, "queued", 1),
            (3, "queued", 2),
        ]

        releases[1].set()
        assert started[2].wait(1)
        jobs = coordinator.list_jobs()
        assert [(job["meeting_id"], job["state"], job["queued_ahead"]) for job in jobs] == [
            (2, "running", 0),
            (3, "queued", 1),
        ]

        releases[2].set()
        assert started[3].wait(1)
        releases[3].set()
        assert coordinator.wait_until_idle()
        assert order == [1, 2, 3]
        assert max_active == 1
    finally:
        coordinator.shutdown()


def test_same_kind_is_idempotent_and_different_kind_conflicts() -> None:
    coordinator = JobCoordinator()
    started = threading.Event()
    release = threading.Event()

    def work(_ctx) -> None:
        started.set()
        release.wait(2)

    try:
        first = coordinator.submit(11, "summary", work)
        assert started.wait(1)
        same = coordinator.submit(11, "summary", lambda _ctx: pytest.fail("must not replace work"))
        assert same["meeting_id"] == first["meeting_id"]
        assert same["kind"] == "summary"

        with pytest.raises(JobConflictError) as exc:
            coordinator.submit(11, "diarize", lambda _ctx: None)
        assert exc.value.current["kind"] == "summary"
    finally:
        release.set()
        assert coordinator.wait_until_idle()
        coordinator.shutdown()


def test_queued_cancel_is_immediate_without_lifecycle_side_effects() -> None:
    coordinator = JobCoordinator()
    first_started = threading.Event()
    release_first = threading.Event()
    queued_started = threading.Event()
    queued_cancelled = threading.Event()

    def first(_ctx) -> None:
        first_started.set()
        release_first.wait(2)

    try:
        coordinator.submit(1, "transcribe", first)
        assert first_started.wait(1)
        coordinator.submit(
            2,
            "summary",
            lambda _ctx: queued_started.set(),
            on_cancel=queued_cancelled.set,
        )

        assert coordinator.cancel(2) == "cancelled"
        assert coordinator.get(2) is None
        assert not queued_started.is_set()
        assert not queued_cancelled.is_set()
    finally:
        release_first.set()
        assert coordinator.wait_until_idle()
        coordinator.shutdown()


def test_running_cancel_reports_cancelling_runs_cleanup_and_releases_slot() -> None:
    coordinator = JobCoordinator()
    running_started = threading.Event()
    cancellation_seen = threading.Event()
    let_running_exit = threading.Event()
    cancelled = threading.Event()
    next_started = threading.Event()

    def running(ctx) -> None:
        running_started.set()
        assert ctx.token.wait(2)
        cancellation_seen.set()
        let_running_exit.wait(2)
        ctx.check_cancelled()

    try:
        coordinator.submit(1, "diarize", running, on_cancel=cancelled.set)
        assert running_started.wait(1)
        coordinator.submit(2, "summary", lambda _ctx: next_started.set())

        assert coordinator.cancel(1) == "cancelling"
        assert cancellation_seen.wait(1)
        assert coordinator.get(1)["state"] == "cancelling"
        assert not next_started.is_set()

        let_running_exit.set()
        assert cancelled.wait(1)
        assert next_started.wait(1)
        assert coordinator.wait_until_idle()
    finally:
        let_running_exit.set()
        coordinator.shutdown()


def test_phase_defaults_and_dynamic_agent_phase() -> None:
    coordinator = JobCoordinator()
    first_started = threading.Event()
    release = threading.Event()

    def agent(ctx) -> None:
        first_started.set()
        assert ctx.token.wait(2) is False or ctx.cancelled
        ctx.set_phase(PHASES["agent"][1])

    try:
        coordinator.submit(1, "agent", agent)
        assert first_started.wait(1)
        for meeting_id, kind in enumerate(("transcribe", "retranscribe", "diarize", "summary"), 2):
            coordinator.submit(meeting_id, kind, lambda _ctx: None)

        jobs = coordinator.list_jobs()
        assert jobs[0]["phase"] == PHASES["agent"][0]
        assert [job["phase"] for job in jobs[1:]] == [
            PHASES["transcribe"][0],
            PHASES["retranscribe"][0],
            PHASES["diarize"][0],
            PHASES["summary"][0],
        ]
    finally:
        # Cancellation releases agent's token wait and removes all queued test work.
        coordinator.shutdown()


def test_deferred_follow_on_joins_fifo_after_already_queued_work() -> None:
    coordinator = JobCoordinator()
    a_started = threading.Event()
    release_a = threading.Event()
    b_started = threading.Event()
    release_b = threading.Event()
    order: list[str] = []

    def first(ctx) -> None:
        order.append("retranscribe")
        a_started.set()
        release_a.wait(2)
        ctx.defer("summary", lambda _ctx: order.append("auto-summary"))

    def second(_ctx) -> None:
        order.append("other-meeting")
        b_started.set()
        release_b.wait(2)

    try:
        coordinator.submit(1, "retranscribe", first)
        assert a_started.wait(1)
        coordinator.submit(2, "diarize", second)
        release_a.set()
        assert b_started.wait(1)
        assert coordinator.get(1)["kind"] == "summary"
        assert coordinator.get(1)["state"] == "queued"
        assert coordinator.get(1)["queued_ahead"] == 1
        release_b.set()
        assert coordinator.wait_until_idle()
        assert order == ["retranscribe", "other-meeting", "auto-summary"]
    finally:
        release_a.set()
        release_b.set()
        coordinator.shutdown()


def test_jobs_api_lists_and_cancels(monkeypatch) -> None:
    coordinator = JobCoordinator()
    started = threading.Event()

    def work(ctx) -> None:
        started.set()
        ctx.token.wait(2)
        ctx.check_cancelled()

    monkeypatch.setattr(jobs_api, "coordinator", coordinator)
    try:
        coordinator.submit(44, "summary", work)
        assert started.wait(1)
        client = TestClient(app)
        response = client.get("/jobs")
        assert response.status_code == 200
        assert response.json()["jobs"][0] == {
            "meeting_id": 44,
            "kind": "summary",
            "phase": "Summarizing…",
            "state": "running",
            "queued_ahead": 0,
            "progress": None,
        }

        response = client.post("/meetings/44/job/cancel")
        assert response.status_code == 200
        assert response.json() == {"meeting_id": 44, "state": "cancelling"}
        assert coordinator.wait_until_idle()
        assert client.post("/meetings/44/job/cancel").status_code == 404
    finally:
        coordinator.shutdown()


def test_reconcile_interrupted_jobs_and_list_has_summary(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    db.init_db()

    meetings = [db.create_meeting(str(i), "whisper") for i in range(6)]
    db.set_diarization_status(meetings[0]["id"], "running")
    db.set_transcribe_status(meetings[1]["id"], "running")
    db.set_retranscribe_status(meetings[2]["id"], "running")
    db.set_summary_status(meetings[3]["id"], "running")
    db.set_agent_status(meetings[4]["id"], "classifying")
    db.set_agent_status(meetings[5]["id"], "awaiting_confirm")
    db.save_summary(meetings[0]["id"], "done", "[]", "test")

    counts = db.reconcile_interrupted_jobs()
    assert counts == {
        "diarization_status": 1,
        "transcribe_status": 1,
        "retranscribe_status": 1,
        "summary_status": 1,
        "agent_status": 1,
    }
    assert db.get_meeting(meetings[0]["id"])["diarization_status"] == "error"
    assert db.get_meeting(meetings[1]["id"])["transcribe_status"] == "error"
    assert db.get_meeting(meetings[2]["id"])["retranscribe_status"] == "error"
    assert db.get_meeting(meetings[3]["id"])["summary_status"] == "error"
    assert db.get_meeting(meetings[4]["id"])["agent_status"] == "error"
    assert db.get_meeting(meetings[5]["id"])["agent_status"] == "awaiting_confirm"

    listed = {meeting["id"]: meeting for meeting in db.list_meetings()}
    assert listed[meetings[0]["id"]]["has_summary"] is True
    assert listed[meetings[1]["id"]]["has_summary"] is False

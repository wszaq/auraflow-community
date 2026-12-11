"""Automatic report generation and legacy confirmation API tests."""
import re
import threading
import time

import pytest
from starlette.testclient import TestClient

import auraflow.api.agent as agent_api
from auraflow import db
from auraflow.app import app
from auraflow.config import Settings


@pytest.fixture(autouse=True)
def _init_db(monkeypatch) -> None:
    # Most tests use the macOS pipeline. Windows tests set the platform explicitly.
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", _async({}))
    monkeypatch.setattr(agent_api.sys, "platform", "darwin")
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone


def _meeting_with_transcript(client) -> int:
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    db.add_segment(mid, 0, "Yesterday I finished X, today Y, blocked on Z.")
    return mid


def _poll_agent_status(client, mid, *, until) -> dict:
    m = {}
    for _ in range(100):
        m = client.get(f"/meetings/{mid}").json()
        if m["agent_status"] in until:
            break
        time.sleep(0.05)
    return m


def _async(value):
    async def f(*args, **kwargs):
        return value
    return f


# --- autostart_if_enabled: the report generation job ------------------------


def test_autostart_noop_when_flag_off(monkeypatch) -> None:
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=False))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    assert agent_api.autostart_if_enabled(mid) is False
    assert client.get(f"/meetings/{mid}").json()["agent_status"] == "none"


def test_autostart_classifies_and_generates_without_confirmation(monkeypatch) -> None:
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))

    async def fake_classify(segments, *, model=None, host=None, include_topic=False):
        return {
            "template": "sales",
            "confidence": 0.9,
            "low_confidence": False,
            "topic": "Acme renewal" if include_topic else None,
        }

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fake_classify)

    calls = []
    async def generate(meeting_id, **options):
        calls.append((meeting_id, options["selection"]["template"], options["force_recommend_actions"]))
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", generate)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    assert agent_api.autostart_if_enabled(mid) is True

    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert m["agent_template"] == "sales"
    assert m["agent_confidence"] == 0.9
    assert calls == [(mid, "sales", False)]
    assert m["title"].endswith("-Acme-renewal")
    assert re.match(r"^\d{2}-\d{2}-\d{4}-", m["title"]), m["title"]


def test_autostart_noop_when_no_transcript(monkeypatch) -> None:
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))

    async def fake_classify(*args, **kwargs):
        raise AssertionError("classify must not be called when there is no transcript")

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fake_classify)

    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]  # no segments
    assert agent_api.autostart_if_enabled(mid) is True

    m = _poll_agent_status(client, mid, until=("none", "awaiting_confirm", "error"))
    assert m["agent_status"] == "none"


# --- POST /{id}/agent/confirm ---------------------------------------------------------------


def test_confirm_awaiting_uses_detected_template(monkeypatch) -> None:
    captured = {}

    async def fake_generate(meeting_id, *, template_override=None, job_ctx=None):
        captured["template_override"] = template_override
        return {"summary": "s"}

    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", fake_generate)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "awaiting_confirm")
    db.set_agent_detection(mid, "sales", 0.9)

    r = client.post(f"/meetings/{mid}/agent/confirm")
    assert r.status_code == 200
    body = r.json()
    assert body == {"meeting_id": mid, "agent_status": "running", "template": "sales"}

    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert captured["template_override"] == "sales"


def test_confirm_with_body_overrides_detected_template(monkeypatch) -> None:
    captured = {}

    async def fake_generate(meeting_id, *, template_override=None, job_ctx=None):
        captured["template_override"] = template_override
        return {"summary": "s"}

    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", fake_generate)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "awaiting_confirm")
    db.set_agent_detection(mid, "sales", 0.9)

    r = client.post(f"/meetings/{mid}/agent/confirm", json={"template": "board"})
    assert r.status_code == 200
    assert r.json()["template"] == "board"

    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert captured["template_override"] == "board"


def test_confirm_error_sets_agent_status_error(monkeypatch) -> None:
    async def fake_generate(meeting_id, *, template_override=None, job_ctx=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", fake_generate)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "awaiting_confirm")
    db.set_agent_detection(mid, "sales", 0.9)

    r = client.post(f"/meetings/{mid}/agent/confirm")
    assert r.status_code == 200

    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "error"


def test_confirm_when_not_awaiting_is_409(monkeypatch) -> None:
    client = TestClient(app)
    mid = _meeting_with_transcript(client)  # agent_status defaults to "none"
    r = client.post(f"/meetings/{mid}/agent/confirm")
    assert r.status_code == 409


def test_confirm_missing_meeting_is_404() -> None:
    client = TestClient(app)
    assert client.post("/meetings/999999/agent/confirm").status_code == 404


# --- POST /{id}/agent/cancel -----------------------------------------------------------------


def test_cancel_sets_agent_status_none() -> None:
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "awaiting_confirm")
    db.set_agent_detection(mid, "sales", 0.9)

    r = client.post(f"/meetings/{mid}/agent/cancel")
    assert r.status_code == 200
    assert r.json() == {"meeting_id": mid, "agent_status": "none"}
    assert client.get(f"/meetings/{mid}").json()["agent_status"] == "none"


def test_cancel_missing_meeting_is_404() -> None:
    client = TestClient(app)
    assert client.post("/meetings/999999/agent/cancel").status_code == 404


def test_cancel_noop_when_not_at_gate_preserves_running() -> None:
    # Race: a confirm already won (awaiting_confirm -> running) when a stale cancel arrives. The
    # cancel must be a no-op — never reset a meeting that's already summarizing back to none.
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "running")

    r = client.post(f"/meetings/{mid}/agent/cancel")
    assert r.status_code == 200
    assert r.json() == {"meeting_id": mid, "agent_status": "running"}  # reported truthfully, not reset
    assert client.get(f"/meetings/{mid}").json()["agent_status"] == "running"


def test_dismiss_cannot_clear_a_queued_confirm_job(monkeypatch) -> None:
    async def fake_generate(meeting_id, *, template_override=None, job_ctx=None):
        return {"summary": "s"}

    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", fake_generate)
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    client = TestClient(app)
    blocker = _meeting_with_transcript(client)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "awaiting_confirm")
    db.set_agent_detection(mid, "sales", 0.9)

    def block(_ctx) -> None:
        blocker_started.set()
        assert release_blocker.wait(5)

    agent_api.coordinator.submit(blocker, "summary", block)
    try:
        assert blocker_started.wait(5)
        assert client.post(f"/meetings/{mid}/agent/confirm").status_code == 200
        assert agent_api.coordinator.get(mid)["state"] == "queued"
        dismissed = client.post(f"/meetings/{mid}/agent/cancel")
        assert dismissed.status_code == 409
        assert db.get_meeting(mid)["agent_status"] == "awaiting_confirm"
    finally:
        release_blocker.set()

    assert agent_api.coordinator.wait_until_idle(5)
    assert db.get_meeting(mid)["agent_status"] == "done"


# --- Windows: saved-WAV -> classify/title -> summary/actions, with no confirmation -------------


def test_windows_pipeline_order_status_title_and_forced_actions(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "win32")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True, recommend_actions=False))
    order = []
    statuses = []
    captured = {}
    original_set_status = db.set_agent_status

    def set_status(mid, status):
        statuses.append(status)
        original_set_status(mid, status)

    def file_transcribe(mid, job_ctx=None):
        order.append("transcribe")
        db.replace_segments(mid, [{"text": "clean saved transcript"}])
        return True

    async def detect(segments, *, include_topic=False, **kwargs):
        order.append("classify")
        assert include_topic is True
        assert [s["text"] for s in segments] == ["clean saved transcript"]
        return {
            "template": "general",
            "confidence": 0.91,
            "low_confidence": False,
            "topic": "Q3 Product Roadmap",
        }

    async def summarize(mid, *, selection, force_recommend_actions=False, job_ctx=None):
        order.append("summarize")
        captured.update(template=selection["template"], force=force_recommend_actions)
        return {"summary": "done"}

    monkeypatch.setattr(db, "set_agent_status", set_status)
    monkeypatch.setattr(agent_api.transcribe_api, "transcribe_saved_wav", file_transcribe)
    monkeypatch.setattr(agent_api.classify, "classify_meeting", detect)
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", summarize)

    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    started_at = db.get_meeting(mid)["started_at"]
    assert agent_api.autostart_if_enabled(mid) is True

    meeting = _poll_agent_status(client, mid, until=("done", "error"))
    assert meeting["agent_status"] == "done"
    assert order == ["transcribe", "classify", "summarize"]
    assert statuses == ["transcribing", "classifying", "running", "done"]
    assert "awaiting_confirm" not in statuses
    assert captured == {"template": "general", "force": True}
    assert meeting["title"] == agent_api.classify.build_meeting_title(
        started_at, "Q3 Product Roadmap", "general"
    )
    assert [s["text"] for s in meeting["segments"]] == ["clean saved transcript"]


def test_windows_pipeline_uses_live_fallback_after_file_failure(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "win32")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    seen = {}
    monkeypatch.setattr(agent_api.transcribe_api, "transcribe_saved_wav", lambda mid, job_ctx=None: False)

    async def detect(segments, **kwargs):
        seen["text"] = [s["text"] for s in segments]
        return {"template": "standup", "confidence": 0.8, "low_confidence": False, "topic": "Daily Team Blockers"}

    monkeypatch.setattr(agent_api.classify, "classify_meeting", detect)
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", _async({"summary": "s"}))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)

    assert agent_api.autostart_if_enabled(mid) is True
    assert _poll_agent_status(client, mid, until=("done", "error"))["agent_status"] == "done"
    assert seen["text"] == ["Yesterday I finished X, today Y, blocked on Z."]


def test_windows_pipeline_errors_only_when_no_transcript_remains(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "win32")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    monkeypatch.setattr(agent_api.transcribe_api, "transcribe_saved_wav", lambda mid, job_ctx=None: False)

    async def never(*args, **kwargs):
        raise AssertionError("classification must not run without a transcript")

    monkeypatch.setattr(agent_api.classify, "classify_meeting", never)
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "faster-whisper"}).json()["id"]

    assert agent_api.autostart_if_enabled(mid) is True
    assert _poll_agent_status(client, mid, until=("done", "error"))["agent_status"] == "error"


def test_windows_pipeline_dedupes_one_run(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "win32")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    started = threading.Event()
    release = threading.Event()
    calls = []

    def blocked_transcribe(mid, job_ctx=None):
        calls.append(mid)
        started.set()
        assert release.wait(5)
        return False

    monkeypatch.setattr(agent_api.transcribe_api, "transcribe_saved_wav", blocked_transcribe)
    monkeypatch.setattr(
        agent_api.classify,
        "classify_meeting",
        _async({"template": "general", "confidence": 0.5, "low_confidence": False, "topic": "Project Status Review"}),
    )
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", _async({"summary": "s"}))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)

    assert agent_api.autostart_if_enabled(mid) is True
    assert started.wait(5)
    assert agent_api.autostart_if_enabled(mid) is True
    release.set()
    assert _poll_agent_status(client, mid, until=("done", "error"))["agent_status"] == "done"
    assert calls == [mid]


def test_windows_generated_title_does_not_overwrite_manual_edit(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "win32")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    monkeypatch.setattr(agent_api.transcribe_api, "transcribe_saved_wav", lambda mid, job_ctx=None: False)
    monkeypatch.setattr(
        agent_api.classify,
        "classify_meeting",
        _async({"template": "sales", "confidence": 0.9, "low_confidence": False, "topic": "Enterprise Renewal Discussion"}),
    )
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", _async({"summary": "s"}))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.update_meeting(mid, title="Customer call - hand edited")

    assert agent_api.autostart_if_enabled(mid) is True
    meeting = _poll_agent_status(client, mid, until=("done", "error"))
    assert meeting["agent_status"] == "done"
    assert meeting["title"] == "Customer call - hand edited"


def test_windows_agent_reports_each_phase_and_cancel_preserves_title(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "win32")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    transcribe_started = threading.Event()
    release_transcribe = threading.Event()
    classify_started = threading.Event()
    release_classify = threading.Event()
    summary_started = threading.Event()
    release_summary = threading.Event()

    def transcribe(_mid, job_ctx=None):
        transcribe_started.set()
        assert release_transcribe.wait(5)
        return False

    async def detect(*_args, **_kwargs):
        classify_started.set()
        assert release_classify.wait(5)
        return {
            "template": "general",
            "confidence": 0.9,
            "low_confidence": False,
            "topic": "Cancellation Checkpoint",
        }

    async def summarize(*_args, **_kwargs):
        summary_started.set()
        assert release_summary.wait(5)
        return {"summary": "discard me"}

    monkeypatch.setattr(agent_api.transcribe_api, "transcribe_saved_wav", transcribe)
    monkeypatch.setattr(agent_api.classify, "classify_meeting", detect)
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", summarize)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)

    try:
        assert agent_api.autostart_if_enabled(mid) is True
        assert transcribe_started.wait(5)
        assert agent_api.coordinator.get(mid)["phase"] == agent_api.PHASES["agent"][0]

        release_transcribe.set()
        assert classify_started.wait(5)
        assert agent_api.coordinator.get(mid)["phase"] == agent_api.PHASES["agent"][1]

        release_classify.set()
        assert summary_started.wait(5)
        assert agent_api.coordinator.get(mid)["phase"] == agent_api.PHASES["agent"][2]
        generated_title = db.get_meeting(mid)["title"]
        assert client.post(f"/meetings/{mid}/job/cancel").json()["state"] == "cancelling"
        assert "Cancellation-Checkpoint" in generated_title
    finally:
        release_transcribe.set()
        release_classify.set()
        release_summary.set()

    assert agent_api.coordinator.wait_until_idle(5)
    meeting = db.get_meeting(mid)
    assert meeting["agent_status"] == "none"
    assert meeting["title"] == generated_title


def test_macos_optional_retranscription_stays_inside_agent_job(monkeypatch) -> None:
    monkeypatch.setattr(agent_api.sys, "platform", "darwin")
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    monkeypatch.setattr(agent_api.retranscribe_api, "autostart_ready", lambda _mid: True)
    order = []
    classify_started = threading.Event()
    release_classify = threading.Event()

    def retranscribe(mid, language, ctx):
        order.append("retranscribe")

    async def detect(*_args, **_kwargs):
        order.append("classify")
        classify_started.set()
        assert release_classify.wait(5)
        return {"template": "standup", "confidence": 0.8, "low_confidence": False}

    monkeypatch.setattr(agent_api.retranscribe_api, "_run_retranscription", retranscribe)
    monkeypatch.setattr(agent_api.classify, "classify_meeting", detect)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)

    try:
        assert agent_api.autostart_if_enabled(mid) is True
        assert classify_started.wait(5)
        job = agent_api.coordinator.get(mid)
        assert job["kind"] == "agent"
        assert job["phase"] == agent_api.PHASES["agent"][1]
        assert order == ["retranscribe", "classify"]
    finally:
        release_classify.set()

    assert agent_api.coordinator.wait_until_idle(5)
    meeting = db.get_meeting(mid)
    assert meeting["retranscribe_status"] == "done"
    assert meeting["agent_status"] == "done"


def test_autostart_titles_default_meeting_but_never_overwrites_a_user_title(monkeypatch) -> None:
    """The title is applied at classify time, so it must not clobber a name the user typed.

    `rename_meeting_if_default` carries that guarantee in its UPDATE predicate; this pins the
    macOS pipeline actually going through it rather than setting the title directly.
    """
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))

    async def fake_classify(segments, *, model=None, host=None, include_topic=False):
        return {
            "template": "standup",
            "confidence": 0.8,
            "low_confidence": False,
            "topic": "Sprint sync" if include_topic else None,
        }

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fake_classify)
    client = TestClient(app)

    named = _meeting_with_transcript(client)
    client.patch(f"/meetings/{named}", json={"title": "Rozmowa z klientem"})
    assert agent_api.autostart_if_enabled(named) is True
    m = _poll_agent_status(client, named, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert m["title"] == "Rozmowa z klientem"  # untouched
    assert "Sprint sync" not in m["title"]


# --- agent/retry: recover a failed run without losing classification ---------------------


def test_retry_reruns_the_agent_after_a_failure(monkeypatch) -> None:
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))

    async def fake_classify(segments, *, model=None, host=None, include_topic=False):
        return {
            "template": "board",
            "confidence": 0.77,
            "low_confidence": False,
            "topic": "Q3 review" if include_topic else None,
        }

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fake_classify)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "error")

    assert client.post(f"/meetings/{mid}/agent/retry").status_code == 200
    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert m["agent_template"] == "board"
    assert m["title"].endswith("-Q3-review")


def test_retry_rejects_a_meeting_that_did_not_fail() -> None:
    client = TestClient(app)
    mid = _meeting_with_transcript(client)  # agent_status 'none'
    r = client.post(f"/meetings/{mid}/agent/retry")
    assert r.status_code == 409
    assert "no failed agent run" in r.json()["detail"]


def test_retry_404s_for_an_unknown_meeting() -> None:
    client = TestClient(app)
    assert client.post("/meetings/999999/agent/retry").status_code == 404


def test_retry_ignores_the_auto_summarize_setting(monkeypatch) -> None:
    """The click is explicit. A user who turned auto-agent off after a failure can still retry."""
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=False))

    async def fake_classify(segments, *, model=None, host=None, include_topic=False):
        return {"template": "general", "confidence": 0.5, "low_confidence": True, "topic": None}

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fake_classify)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "error")

    assert client.post(f"/meetings/{mid}/agent/retry").status_code == 200
    assert _poll_agent_status(client, mid, until=("done", "error"))["agent_status"] == (
        "done"
    )


def test_retry_is_single_winner(monkeypatch) -> None:
    """Two retries racing on the same failed meeting: exactly one clears 'error' and submits.

    The endpoint's check-then-write is a CAS (error -> none), the same shape confirm/cancel use,
    so the loser cannot stamp 'none' over the run the winner already started.
    """
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=False))
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_agent_status(mid, "error")

    assert db.transition_agent_status(mid, "error", "none") is True
    assert db.transition_agent_status(mid, "error", "none") is False  # the loser
    assert db.get_meeting(mid)["agent_status"] == "none"
    # A status that has moved on is left alone by the loser's would-be rollback too.
    db.set_agent_status(mid, "classifying")
    assert db.transition_agent_status(mid, "none", "error") is False
    assert db.get_meeting(mid)["agent_status"] == "classifying"

    # Through the endpoint: once the first retry has cleared the failure, a second is refused.
    db.set_agent_status(mid, "error")
    monkeypatch.setattr(agent_api, "_submit_agent", lambda _mid: True)
    assert client.post(f"/meetings/{mid}/agent/retry").status_code == 200
    r = client.post(f"/meetings/{mid}/agent/retry")
    assert r.status_code == 409
    assert "no failed agent run" in r.json()["detail"]


def test_retry_does_not_redo_a_finished_retranscription(monkeypatch) -> None:
    """A failure downstream of re-transcription must not re-run it on retry: that would burn the
    whole MLX pass again and replace_segments would drop every speaker label written since."""
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    monkeypatch.setattr(agent_api.retranscribe_api, "autostart_ready", lambda _mid: True)

    def must_not_run(*args, **kwargs):
        raise AssertionError("re-transcription ran again on retry")

    monkeypatch.setattr(agent_api.retranscribe_api, "_run_retranscription", must_not_run)

    async def fake_classify(segments, *, model=None, host=None, include_topic=False):
        return {"template": "standup", "confidence": 0.9, "low_confidence": False, "topic": "Sync"}

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fake_classify)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    db.set_retranscribe_status(mid, "done")
    db.set_agent_status(mid, "error")

    assert client.post(f"/meetings/{mid}/agent/retry").status_code == 200
    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert m["retranscribe_status"] == "done"


def test_fallback_classification_does_not_title_the_meeting(monkeypatch) -> None:
    """rename_meeting_if_default is one-shot, so the LLM-unavailable fallback must not spend it on
    a junk '-General' name: the retry that classifies properly could never replace it."""
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))

    async def fallback(segments, *, model=None, host=None, include_topic=False):
        return {"template": "general", "confidence": 0.0, "low_confidence": True, "topic": None}

    monkeypatch.setattr(agent_api.classify, "classify_meeting", fallback)
    client = TestClient(app)
    mid = _meeting_with_transcript(client)
    assert agent_api.autostart_if_enabled(mid) is True
    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["agent_status"] == "done"
    assert m["agent_template"] == "general"
    assert m["title"] == "Untitled meeting"

    # The warm-model retry now gets to name it.
    async def real(segments, *, model=None, host=None, include_topic=False):
        return {"template": "sales", "confidence": 0.9, "low_confidence": False, "topic": "Acme renewal"}

    monkeypatch.setattr(agent_api.classify, "classify_meeting", real)
    db.set_agent_status(mid, "error")
    assert client.post(f"/meetings/{mid}/agent/retry").status_code == 200
    m = _poll_agent_status(client, mid, until=("done", "error"))
    assert m["title"].endswith("-Acme-renewal")

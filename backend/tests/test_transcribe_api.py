"""Transcribe job lifecycle (transcribe_wav is faked — no models in the suite)."""
import threading
import time

import pytest
from starlette.testclient import TestClient

import auraflow.api.transcribe as transcribe_api
from auraflow import db
from auraflow.app import app
from auraflow.config import meeting_audio_path


@pytest.fixture(autouse=True)
def _init_db() -> None:
    db.init_db()


def _meeting_with_audio(client) -> int:
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    meeting_audio_path(mid).write_bytes(b"fake wav bytes")  # endpoint only checks existence
    return mid


def test_transcribe_replaces_segments(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda engine, model_id: True)
    fake = [
        {"text": "Hello there", "start_ms": 0, "end_ms": 1000},
        {"text": "General Kenobi", "start_ms": 1000, "end_ms": 2000},
    ]
    monkeypatch.setattr(transcribe_api, "transcribe_wav", lambda *a, **k: fake)

    client = TestClient(app)
    mid = _meeting_with_audio(client)

    r = client.post(f"/meetings/{mid}/transcribe")
    assert r.status_code == 200 and r.json()["transcribe_status"] == "running"

    m = {}
    for _ in range(100):
        m = client.get(f"/meetings/{mid}").json()
        if m["transcribe_status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert m["transcribe_status"] == "done"
    segs = m["segments"]
    assert [s["text"] for s in segs] == ["Hello there", "General Kenobi"]
    assert (segs[0]["start_ms"], segs[0]["end_ms"]) == (0, 1000)


def test_transcribe_gated_when_model_missing(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda engine, model_id: False)
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    r = client.post(f"/meetings/{mid}/transcribe")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "model_missing"


def test_transcribe_without_recording_is_409() -> None:
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    assert client.post(f"/meetings/{mid}/transcribe").status_code == 409


def test_empty_decode_preserves_live_segments(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda *args: True)
    monkeypatch.setattr(transcribe_api, "transcribe_wav", lambda *args: [])
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    transcribe_api.db.add_segment(mid, 0, "live fallback")

    assert transcribe_api.transcribe_saved_wav(mid) is False
    meeting = client.get(f"/meetings/{mid}").json()
    assert meeting["transcribe_status"] == "error"
    assert [s["text"] for s in meeting["segments"]] == ["live fallback"]


def test_decoder_failure_preserves_live_segments(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda *args: True)

    def fail(*args):
        raise RuntimeError("decoder failed")

    monkeypatch.setattr(transcribe_api, "transcribe_wav", fail)
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    transcribe_api.db.add_segment(mid, 0, "live fallback")

    assert transcribe_api.transcribe_saved_wav(mid) is False
    meeting = client.get(f"/meetings/{mid}").json()
    assert meeting["transcribe_status"] == "error"
    assert [s["text"] for s in meeting["segments"]] == ["live fallback"]


def test_concurrent_call_waits_for_one_decoder(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda *args: True)
    started = threading.Event()
    release = threading.Event()
    calls = []

    def decode(*args):
        calls.append(1)
        started.set()
        assert release.wait(5)
        return [{"text": "saved file wins", "start_ms": 0, "end_ms": 1000}]

    monkeypatch.setattr(transcribe_api, "transcribe_wav", decode)
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    results = []
    first = threading.Thread(target=lambda: results.append(transcribe_api.transcribe_saved_wav(mid)))
    second = threading.Thread(target=lambda: results.append(transcribe_api.transcribe_saved_wav(mid)))

    first.start()
    assert started.wait(5)
    second.start()
    time.sleep(0.05)
    assert calls == [1]
    release.set()
    first.join(5)
    second.join(5)

    assert sorted(results) == [True, True]
    assert calls == [1]
    assert client.get(f"/meetings/{mid}").json()["transcribe_status"] == "done"


def test_validation_failure_releases_waiters_and_allows_retry(monkeypatch) -> None:
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    entered = threading.Event()
    release = threading.Event()
    calls = []
    results = []

    def fail_inputs(_meeting_id):
        calls.append(1)
        entered.set()
        assert release.wait(5)
        raise transcribe_api.HTTPException(status_code=409, detail="model disappeared")

    def invoke() -> None:
        try:
            results.append(transcribe_api.transcribe_saved_wav(mid))
        except transcribe_api.HTTPException:
            results.append("http-error")

    monkeypatch.setattr(transcribe_api, "_transcription_inputs", fail_inputs)
    first = threading.Thread(target=invoke)
    second = threading.Thread(target=invoke)
    first.start()
    assert entered.wait(5)
    second.start()
    release.set()
    first.join(5)
    second.join(5)

    assert calls == [1]
    assert sorted(results, key=str) == [False, "http-error"]
    assert mid not in transcribe_api._jobs

    monkeypatch.setattr(
        transcribe_api,
        "_transcription_inputs",
        lambda _meeting_id: (meeting_audio_path(mid), "base"),
    )
    monkeypatch.setattr(
        transcribe_api,
        "transcribe_wav",
        lambda *_args: [{"text": "retry succeeded", "start_ms": 0, "end_ms": 1000}],
    )
    assert transcribe_api.transcribe_saved_wav(mid) is True
    assert client.get(f"/meetings/{mid}").json()["transcribe_status"] == "done"


def test_status_write_failure_releases_reservation_and_allows_retry(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda *_args: True)
    monkeypatch.setattr(
        transcribe_api,
        "transcribe_wav",
        lambda *_args: [{"text": "retry succeeded", "start_ms": 0, "end_ms": 1000}],
    )
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    real_set_status = db.set_transcribe_status
    writes = []

    def flaky_set_status(meeting_id, status):
        writes.append(status)
        if status == "running" and writes.count("running") == 1:
            raise OSError("database temporarily unavailable")
        return real_set_status(meeting_id, status)

    monkeypatch.setattr(transcribe_api.db, "set_transcribe_status", flaky_set_status)

    assert transcribe_api.transcribe_saved_wav(mid) is False
    assert mid not in transcribe_api._jobs
    assert transcribe_api.transcribe_saved_wav(mid) is True
    assert mid not in transcribe_api._jobs
    assert client.get(f"/meetings/{mid}").json()["transcribe_status"] == "done"


def test_endpoint_idempotency_conflict_and_running_cancel_discard(monkeypatch) -> None:
    monkeypatch.setattr(transcribe_api.model_catalog, "is_downloaded", lambda *_args: True)
    started = threading.Event()
    release = threading.Event()

    def decode(*_args):
        started.set()
        assert release.wait(5)
        return [{"text": "cancelled replacement", "start_ms": 0, "end_ms": 1000}]

    monkeypatch.setattr(transcribe_api, "transcribe_wav", decode)
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    db.add_segment(mid, 0, "live transcript stays")

    try:
        assert client.post(f"/meetings/{mid}/transcribe").status_code == 200
        assert started.wait(5)
        same = client.post(f"/meetings/{mid}/transcribe")
        assert same.status_code == 200
        conflict = client.post(f"/meetings/{mid}/diarize", json={})
        assert conflict.status_code == 409
        assert conflict.json()["detail"]["code"] == "meeting_busy"

        cancelled = client.post(f"/meetings/{mid}/job/cancel")
        assert cancelled.json()["state"] == "cancelling"
        assert client.get("/jobs").json()["jobs"][0]["state"] == "cancelling"
    finally:
        release.set()

    assert transcribe_api.coordinator.wait_until_idle(5)
    meeting = client.get(f"/meetings/{mid}").json()
    assert meeting["transcribe_status"] == "none"
    assert [segment["text"] for segment in meeting["segments"]] == ["live transcript stays"]

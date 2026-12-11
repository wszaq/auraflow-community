"""Re-transcribe job lifecycle (transcribe_wav is faked — no MLX/Metal in the suite)."""
import threading
import time
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

import auraflow.api.agent as agent_api
import auraflow.api.retranscribe as retr_api
from auraflow import db
from auraflow.app import app
from auraflow.config import Settings, meeting_audio_path


@pytest.fixture(autouse=True)
def _init_db(monkeypatch, tmp_path):
    assert retr_api.coordinator.wait_until_idle(5)
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone
    yield
    assert retr_api.coordinator.wait_until_idle(5)


def _meeting_with_audio(client) -> int:
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    meeting_audio_path(mid).write_bytes(b"fake wav bytes")  # endpoint only checks existence
    return mid


def test_retranscribe_replaces_live_segments(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")  # MLX path is darwin-gated
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: True)
    clean = [
        {"text": "Czysta transkrypcja jeden", "start_ms": 0, "end_ms": 1000},
        {"text": "Czysta transkrypcja dwa", "start_ms": 1000, "end_ms": 2000},
    ]
    monkeypatch.setattr(retr_api.mlx, "transcribe_wav", lambda *a, **k: clean)

    client = TestClient(app)
    mid = _meeting_with_audio(client)
    db.add_segment(mid, 0, "garbled live one", 0)  # must be replaced, not appended
    db.add_segment(mid, 1, "garbled live two", 1000)

    r = client.post(f"/meetings/{mid}/retranscribe", json={"language": "pl"})
    assert r.status_code == 200 and r.json()["retranscribe_status"] == "running"

    m = {}
    for _ in range(100):
        m = client.get(f"/meetings/{mid}").json()
        if m["retranscribe_status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert m["retranscribe_status"] == "done"
    assert [s["text"] for s in m["segments"]] == [c["text"] for c in clean]  # garbled gone
    assert (m["segments"][0]["start_ms"], m["segments"][0]["end_ms"]) == (0, 1000)


def test_retranscribe_missing_meeting_is_404(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    assert TestClient(app).post("/meetings/999999/retranscribe", json={}).status_code == 404


def test_retranscribe_without_recording_is_409(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    assert client.post(f"/meetings/{mid}/retranscribe", json={}).status_code == 409


def test_retranscribe_gated_when_model_missing(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: False)
    client = TestClient(app)
    mid = _meeting_with_audio(client)  # WAV present, but weights are not
    r = client.post(f"/meetings/{mid}/retranscribe", json={})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "model_missing"


def test_retranscribe_non_darwin_is_409(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "linux")  # MLX/Metal is Apple-only
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    r = client.post(f"/meetings/{mid}/retranscribe", json={})
    assert r.status_code == 409 and "macOS" in r.json()["detail"]


# --- auto_transcribe: post-stop auto-start hook (called from the WS finalize path) -------------


def test_autostart_launches_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: True)
    monkeypatch.setattr(retr_api.mlx, "transcribe_wav", lambda *a, **k: [
        {"text": "turbo clean", "start_ms": 0, "end_ms": 1000},
    ])
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=True))

    client = TestClient(app)
    mid = _meeting_with_audio(client)
    db.add_segment(mid, 0, "live garbled", 0)  # must be replaced by the turbo pass

    assert retr_api.autostart_if_enabled(mid) is True
    m = {}
    for _ in range(100):
        m = client.get(f"/meetings/{mid}").json()
        if m["retranscribe_status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert m["retranscribe_status"] == "done"
    assert [s["text"] for s in m["segments"]] == ["turbo clean"]


def test_autostart_noop_when_flag_off(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: True)
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=False))
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    assert retr_api.autostart_if_enabled(mid) is False
    assert client.get(f"/meetings/{mid}").json()["retranscribe_status"] == "none"


def test_autostart_noop_non_darwin(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "linux")
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=True))
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    assert retr_api.autostart_if_enabled(mid) is False


def test_manual_retranscription_defers_auto_summary(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *_args: True)
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=True))
    monkeypatch.setattr(agent_api, "load_settings", lambda: Settings(auto_summarize=True))
    monkeypatch.setattr(agent_api.classify, "resolve_template", AsyncMock(
        return_value={"template": "universal", "confidence": 1.0, "topic": None},
    ))
    order = []
    summary_started = threading.Event()
    release_summary = threading.Event()

    def transcribe(*_args, **_kwargs):
        order.append("retranscribe")
        return [{"text": "improved", "start_ms": 0, "end_ms": 1000}]

    async def summarize(mid, **_kwargs):
        order.append("summary")
        summary_started.set()
        assert release_summary.wait(5)
        return {"summary": "done"}

    monkeypatch.setattr(retr_api.mlx, "transcribe_wav", transcribe)
    monkeypatch.setattr(agent_api.summaries, "generate_and_store_summary", summarize)
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    db.add_segment(mid, 0, "live")

    try:
        assert client.post(f"/meetings/{mid}/retranscribe", json={}).status_code == 200
        assert summary_started.wait(5)
        job = retr_api.coordinator.get(mid)
        assert job["kind"] == "agent"
        assert db.get_meeting(mid)["retranscribe_status"] == "done"
        assert db.get_meeting(mid)["agent_status"] == "running"
    finally:
        release_summary.set()

    assert retr_api.coordinator.wait_until_idle(5)
    assert order == ["retranscribe", "summary"]
    assert db.get_meeting(mid)["agent_status"] == "done"


def test_autostart_noop_when_model_missing(monkeypatch) -> None:
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: False)
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=True))
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    assert retr_api.autostart_if_enabled(mid) is False  # never silent-download ~1.5 GB

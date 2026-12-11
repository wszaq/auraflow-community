"""Diarize job lifecycle + speaker rename (diarize_wav is faked — no models in the suite)."""
import time

from starlette.testclient import TestClient

import auraflow.api.diarize as diar_api
from auraflow.app import app
from auraflow.config import meeting_audio_path


def _meeting_with_audio(client) -> int:
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    meeting_audio_path(mid).write_bytes(b"fake wav bytes")  # endpoint only checks existence
    return mid


def test_diarize_replaces_segments_and_renames(monkeypatch) -> None:
    monkeypatch.setattr(diar_api.model_catalog, "diarization_ready", lambda: True)
    monkeypatch.setattr(diar_api.model_catalog, "is_downloaded", lambda engine, model_id: True)
    monkeypatch.setattr(diar_api.model_catalog, "diarization_model_intact", lambda mid: True)
    fake = [
        {"text": "Hello", "speaker": "Speaker 1", "start_ms": 0, "end_ms": 1000},
        {"text": "Hi", "speaker": "Speaker 2", "start_ms": 1000, "end_ms": 2000},
    ]
    monkeypatch.setattr(diar_api, "diarize_wav", lambda *a, **k: fake)

    client = TestClient(app)
    mid = _meeting_with_audio(client)

    r = client.post(f"/meetings/{mid}/diarize", json={"num_speakers": 2})
    assert r.status_code == 200 and r.json()["diarization_status"] == "running"

    m = {}
    for _ in range(100):
        m = client.get(f"/meetings/{mid}").json()
        if m["diarization_status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert m["diarization_status"] == "done"
    segs = m["segments"]
    assert [s["speaker"] for s in segs] == ["Speaker 1", "Speaker 2"]
    assert (segs[0]["start_ms"], segs[0]["end_ms"]) == (0, 1000)

    assert client.patch(f"/meetings/{mid}/speakers", json={"old": "Speaker 1", "new": "Adam"}).json()["changed"] == 1
    assert client.get(f"/meetings/{mid}").json()["segments"][0]["speaker"] == "Adam"


def test_diarize_gated_when_models_missing(monkeypatch) -> None:
    monkeypatch.setattr(diar_api.model_catalog, "diarization_ready", lambda: False)
    client = TestClient(app)
    mid = _meeting_with_audio(client)
    r = client.post(f"/meetings/{mid}/diarize", json={})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "model_missing"


def test_diarize_removes_corrupt_model_and_reports(monkeypatch) -> None:
    """Models present (ready) but one is corrupt on disk: the endpoint drops the bad file and
    tells the client to re-download, instead of letting sherpa crash deep in the worker."""
    monkeypatch.setattr(diar_api.model_catalog, "diarization_ready", lambda: True)
    monkeypatch.setattr(diar_api.model_catalog, "is_downloaded", lambda engine, model_id: True)
    # embedding fails its hash check; segmentation is fine
    monkeypatch.setattr(diar_api.model_catalog, "diarization_model_intact", lambda mid: mid != "embedding")
    deleted: list[tuple[str, str]] = []
    monkeypatch.setattr(diar_api.model_catalog, "delete_model", lambda engine, mid: deleted.append((engine, mid)))

    client = TestClient(app)
    mid = _meeting_with_audio(client)
    r = client.post(f"/meetings/{mid}/diarize", json={})
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "model_corrupt"
    assert ("diarization", "embedding") in deleted
    # the meeting is not left flipped to running
    assert client.get(f"/meetings/{mid}").json()["diarization_status"] == "none"


def test_diarize_without_recording_is_409() -> None:
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "whisper"}).json()["id"]
    assert client.post(f"/meetings/{mid}/diarize", json={}).status_code == 409

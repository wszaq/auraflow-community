import asyncio
import threading
import time
import wave
from unittest.mock import AsyncMock

import numpy as np
import pytest
from starlette.testclient import TestClient

import auraflow.api.retranscribe as retr_api
import auraflow.api.ws as ws_api
from auraflow import db
from auraflow.app import app
from auraflow.audio.silence_guard import Config, SilenceGuard
from auraflow.config import Settings, meeting_audio_path
from auraflow.engines import models as model_catalog
from auraflow.engines import registry
from auraflow.engines.base import SttEngine, SttSession


def _sine_frame(amp01: float, n: int = 1600) -> bytes:
    """One 100 ms (1600-sample) 16 kHz int16 frame of a sine at ``amp01`` of full scale."""
    t = np.arange(n, dtype=np.float32)
    return (np.sin(2 * np.pi * 220.0 * t / 16000.0) * amp01 * 32767.0).astype(np.int16).tobytes()


@pytest.fixture(autouse=True)
def _init_db(monkeypatch) -> None:
    db.init_db()  # lifespan isn't triggered by bare TestClient(app); make the file runnable alone
    # Windows now enables the auto-agent by default. Most WS tests isolate capture/finalization;
    # explicit automation tests opt their hooks in separately.
    monkeypatch.setattr(ws_api.agent, "load_settings", lambda: Settings(auto_summarize=False))


class FakeSession(SttSession):
    """Emits one final segment shortly after receiving any audio (no real model)."""

    def __init__(self, on_result) -> None:
        self._on = on_result
        self._stop = False
        self._emitted = False
        self._got = bytearray()
        self._task = asyncio.create_task(self._run())

    def add_chunk(self, pcm: bytes) -> None:
        self._got += pcm

    async def _run(self) -> None:
        while not self._stop:
            await asyncio.sleep(0.01)
            if self._got and not self._emitted:
                self._emitted = True
                await self._on({"is_partial": False, "data": {"text": "fake transcript"}, "time": 1.0})

    async def close(self) -> None:
        self._stop = True
        await self._task


class FakeEngine(SttEngine):
    name = "fake"

    def create_session(self, on_result) -> FakeSession:
        return FakeSession(on_result)


class SilentFakeSession(SttSession):
    """Never emits a segment — models an STT that finds no words (an empty / silent room)."""

    def __init__(self, on_result) -> None:
        self._on = on_result

    def add_chunk(self, pcm: bytes) -> None:
        pass

    async def close(self) -> None:
        pass


class SilentFakeEngine(SttEngine):
    name = "silentfake"

    def create_session(self, on_result) -> SilentFakeSession:
        return SilentFakeSession(on_result)


def test_ws_round_trip_persists_segment(monkeypatch) -> None:
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)
        msg = ws.receive_json()  # persist-before-send → segment is saved by the time we get this
        assert msg["is_partial"] is False
        assert msg["data"]["text"] == "fake transcript"

    segments = client.get(f"/meetings/{mid}").json()["segments"]
    assert len(segments) == 1 and segments[0]["text"] == "fake transcript"


def test_ws_records_audio_wav(monkeypatch) -> None:
    # The streamed PCM is saved as a 16 kHz mono int16 WAV for later diarization,
    # and the recording is deleted together with the meeting.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)  # 1000 int16 samples
        ws.receive_json()

    path = meeting_audio_path(mid)
    assert path.exists()
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == 1000

    client.delete(f"/meetings/{mid}")
    assert not path.exists()


def test_meeting_audio_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    assert client.get(f"/meetings/{mid}/audio").status_code == 404  # nothing recorded yet
    assert client.get(f"/meetings/{mid}").json()["has_audio"] is False

    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)
        ws.receive_json()

    r = client.get(f"/meetings/{mid}/audio")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert len(r.content) == 44 + 2000  # 44-byte WAV header + 1000 int16 samples
    assert client.get(f"/meetings/{mid}").json()["has_audio"] is True


def test_ws_rejects_unknown_meeting(monkeypatch) -> None:
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    client = TestClient(app)
    with client.websocket_connect("/ws/transcribe?engine=fake&meeting_id=999999") as ws:
        msg = ws.receive_json()
        assert "error" in msg and "not found" in msg["error"]


def test_ws_auto_transcribe_replaces_transcript_on_stop(monkeypatch) -> None:
    # With auto_transcribe on (macOS + weights), stopping a recording kicks off a background
    # large-v3-turbo pass that replaces the live small-model transcript. transcribe_wav is faked.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: True)
    monkeypatch.setattr(retr_api.mlx, "transcribe_wav", lambda *a, **k: [
        {"text": "turbo clean", "start_ms": 0, "end_ms": 1000},
    ])
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=True))

    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)
        ws.receive_json()  # live "fake transcript" persisted before the socket closes

    m = {}
    for _ in range(100):  # WS finalize → autostart → background turbo pass
        m = client.get(f"/meetings/{mid}").json()
        if m["retranscribe_status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert m["retranscribe_status"] == "done"
    assert [s["text"] for s in m["segments"]] == ["turbo clean"]  # live transcript replaced


def test_ws_no_auto_transcribe_when_flag_off(monkeypatch) -> None:
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(retr_api.sys, "platform", "darwin")
    monkeypatch.setattr(retr_api.model_catalog, "is_downloaded", lambda *a, **k: True)
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=False))
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)
        ws.receive_json()

    m = client.get(f"/meetings/{mid}").json()
    assert m["retranscribe_status"] == "none"  # untouched
    assert [s["text"] for s in m["segments"]] == ["fake transcript"]  # live transcript kept


def test_ws_auto_summarize_on_stop(monkeypatch) -> None:
    # With auto_summarize on, stopping a recording generates the summary in the background off the
    # WS finalize path. generate_and_store_summary is faked (no LLM); auto_transcribe forced off so
    # this is isolated from the re-transcription chain.
    import threading

    import auraflow.api.agent as auto

    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(retr_api, "load_settings", lambda: Settings(auto_transcribe=False))
    monkeypatch.setattr(auto, "load_settings", lambda: Settings(auto_summarize=True))
    monkeypatch.setattr(auto.classify, "meeting_topic", AsyncMock(return_value=None))
    called = threading.Event()
    seen: list[int] = []

    async def fake_gen(mid, **_kwargs):
        seen.append(mid)
        called.set()

    monkeypatch.setattr(auto.summaries, "generate_and_store_summary", fake_gen)

    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)
        ws.receive_json()

    assert called.wait(5)  # WS finalize → autostart → background summary
    assert seen == [mid]


def test_ws_pause_tier_skips_stt_and_wav(monkeypatch) -> None:
    # With Silence Guard on, once the room goes silent past the pause threshold the WS stops
    # feeding STT and stops writing the WAV (the same `continue`). Tiny thresholds (pause after the
    # 3rd silent frame) make the count exact; the WAV frame count proves the gate.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=True))
    monkeypatch.setattr(
        ws_api, "_new_silence_guard",
        lambda: SilenceGuard(Config(pause_after_ms=300, stop_after_ms=10_000_000,
                                    veto_ms=1_000, sustained_speech_reset_ms=300)),
    )
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    speech = _sine_frame(0.15)      # voiced
    silent = b"\x00\x00" * 1600     # digital silence → not voiced
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        for _ in range(5):
            ws.send_bytes(speech)   # 5 ACTIVE frames → written + fed to STT
        for _ in range(10):
            ws.send_bytes(silent)   # frames 1-2 ACTIVE (silence_ms 100,200); frame 3 → PAUSED; 4-10 skipped

    with wave.open(str(meeting_audio_path(mid))) as w:
        assert w.getnframes() == 7 * 1600  # 5 speech + 2 pre-pause silent; the rest gated out


def test_ws_silence_guard_off_writes_everything(monkeypatch) -> None:
    # Flag off → guard is None, path byte-for-byte identical: every frame is written, none gated.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=False))
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    silent = b"\x00\x00" * 1600
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        for _ in range(10):
            ws.send_bytes(silent)

    with wave.open(str(meeting_audio_path(mid))) as w:
        assert w.getnframes() == 10 * 1600  # nothing gated when the feature is off


def _drain_until(ws, pred, cap: int = 100) -> list[dict]:
    """Receive frames until one matches ``pred`` (guaranteed to be produced), collecting all."""
    frames = []
    for _ in range(cap):
        f = ws.receive_json()
        frames.append(f)
        if pred(f):
            return frames
    raise AssertionError(f"expected frame never arrived; got {frames}")


def test_ws_veto_countdown_and_auto_stop(monkeypatch) -> None:
    # After the stop threshold the server emits a live veto countdown, then a single `auto_stop`
    # frame flagged empty (near-zero speech) for the client to finalize.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=True))
    monkeypatch.setattr(
        ws_api, "_new_silence_guard",
        lambda: SilenceGuard(Config(pause_after_ms=200, stop_after_ms=400,
                                    veto_ms=2000, sustained_speech_reset_ms=200)),
    )
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    speech = _sine_frame(0.15)
    silent = b"\x00\x00" * 1600
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(speech)                       # ~100 ms of speech (<10s → empty)
        for _ in range(40):                         # pause@200 → veto@400 → auto-stop@+2000ms
            ws.send_bytes(silent)
        frames = _drain_until(ws, lambda f: f.get("type") == "auto_stop")

    states = [f.get("state") for f in frames if f.get("type") == "silence_state"]
    vetos = [f.get("veto_seconds") for f in frames if f.get("state") == "veto"]
    assert "paused" in states
    assert "veto" in states
    assert any(v and v >= 1 for v in vetos)         # a real per-second countdown was pushed
    auto = next(f for f in frames if f.get("type") == "auto_stop")
    assert auto["empty"] is True                    # only ~100 ms of speech → junk recording


def test_ws_keep_recording_resumes(monkeypatch) -> None:
    # A {"keep": true} control frame during the veto re-arms the guard back to ACTIVE.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=True))
    monkeypatch.setattr(
        ws_api, "_new_silence_guard",
        lambda: SilenceGuard(Config(pause_after_ms=200, stop_after_ms=400,
                                    veto_ms=3000, sustained_speech_reset_ms=200)),
    )
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    speech = _sine_frame(0.15)
    silent = b"\x00\x00" * 1600
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        ws.send_bytes(speech)
        for _ in range(6):                          # into VETO (pause@2, veto@4 frames), pre-auto-stop
            ws.send_bytes(silent)
        into_veto = _drain_until(ws, lambda f: f.get("state") == "veto")
        ws.send_text('{"keep": true}')
        resumed = _drain_until(ws, lambda f: f.get("state") == "active")

    assert any(f.get("state") == "veto" for f in into_veto)
    assert resumed[-1]["state"] == "active"         # keep-recording brought us back to ACTIVE


def test_ws_blocks_when_model_not_downloaded(monkeypatch) -> None:
    # A catalog engine whose selected model is missing must be refused (no inline download),
    # rather than silently triggering a multi-GB fetch on the WS hot path. faster-whisper is
    # used because it's the one STT engine registered on every platform (whisper/parakeet are
    # macOS-only).
    monkeypatch.setattr(model_catalog, "is_downloaded", lambda engine, model_id: False)
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "faster-whisper"}).json()["id"]
    with client.websocket_connect(f"/ws/transcribe?engine=faster-whisper&meeting_id={mid}") as ws:
        msg = ws.receive_json()
        assert msg.get("code") == "model_missing"


def test_ws_empty_auto_stop_hard_deletes(monkeypatch) -> None:
    # A recording auto-stopped with no real speech AND no transcript is an empty room → discarded
    # entirely (DB row + WAV) on the finalize path, never surfaced as a meeting. The silent engine
    # models an STT that finds no words in silence.
    monkeypatch.setattr(registry, "get_engine", lambda name: SilentFakeEngine())
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=True))
    monkeypatch.setattr(
        ws_api, "_new_silence_guard",
        lambda: SilenceGuard(Config(pause_after_ms=200, stop_after_ms=400,
                                    veto_ms=200, sustained_speech_reset_ms=200)),
    )
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "silentfake"}).json()["id"]

    silent = b"\x00\x00" * 1600
    with client.websocket_connect(f"/ws/transcribe?engine=silentfake&meeting_id={mid}") as ws:
        for _ in range(12):     # never any speech → voiced_ms 0; pause → veto → auto-stop latches
            ws.send_bytes(silent)

    assert client.get(f"/meetings/{mid}").status_code == 404   # row gone
    assert not meeting_audio_path(mid).exists()                # WAV gone


def test_ws_auto_stop_with_transcript_kept_despite_low_voiced(monkeypatch) -> None:
    # Guard against a false-delete: the RMS detector undercounts real speech (word gaps), so a
    # genuine short recording can auto-stop with voiced_ms < EMPTY_VOICED_MS. If STT produced real
    # words, it is NOT an empty room and must be kept — the desktop transcript gate.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())  # emits "fake transcript"
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=True))
    # EMPTY_VOICED_MS default (10s); only ~300 ms of speech energy here → voiced_ms far under it.
    monkeypatch.setattr(
        ws_api, "_new_silence_guard",
        lambda: SilenceGuard(Config(pause_after_ms=200, stop_after_ms=400,
                                    veto_ms=200, sustained_speech_reset_ms=10_000)),
    )
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    speech = _sine_frame(0.15)
    silent = b"\x00\x00" * 1600
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        for _ in range(3):      # ~300 ms of speech → a transcript, but voiced_ms << 10s
            ws.send_bytes(speech)
        _drain_until(ws, lambda f: (f.get("data") or {}).get("text"))  # wait for the segment to persist
        for _ in range(12):     # silence → auto-stop (voiced_ms < EMPTY_VOICED_MS)
            ws.send_bytes(silent)

    assert client.get(f"/meetings/{mid}").status_code == 200   # kept — it has a real transcript


def test_ws_nonempty_auto_stop_keeps_meeting(monkeypatch) -> None:
    # An auto-stop after real speech keeps the meeting (finalized like a manual stop), not deleted.
    monkeypatch.setattr(registry, "get_engine", lambda name: FakeEngine())
    monkeypatch.setattr(ws_api, "load_settings", lambda: Settings(silence_guard=True))
    monkeypatch.setattr(ws_api, "EMPTY_VOICED_MS", 500)        # 0.5s of speech clears the empty bar
    monkeypatch.setattr(
        ws_api, "_new_silence_guard",
        lambda: SilenceGuard(Config(pause_after_ms=200, stop_after_ms=400,
                                    veto_ms=200, sustained_speech_reset_ms=10_000)),
    )
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "fake"}).json()["id"]

    speech = _sine_frame(0.15)
    silent = b"\x00\x00" * 1600
    with client.websocket_connect(f"/ws/transcribe?engine=fake&meeting_id={mid}") as ws:
        for _ in range(8):      # 800 ms of speech > EMPTY_VOICED_MS(500) → not junk
            ws.send_bytes(speech)
        for _ in range(12):     # then silence → auto-stop
            ws.send_bytes(silent)

    assert client.get(f"/meetings/{mid}").status_code == 200   # kept, not discarded


# --- model load must not block the event loop ------------------------------------------------
# Regression for the "press accept and nothing happens" bug: ws.py used to call
# engine.create_session() — which loads the model — directly on the event loop. whisper
# large-v3-turbo takes ~80 s to load, which starved the loop, so the handshake for a socket that
# had already been accepted never reached the renderer and Chromium tore it down after ~40 s.


class _ThreadRecordingEngine(SttEngine):
    """Records which thread load() and create_session() ran on."""

    name = "threadfake"

    def __init__(self, thread_safe: bool) -> None:
        self.model_load_is_thread_safe = thread_safe
        self.load_thread: str | None = None
        self.session_thread: str | None = None
        self.load_calls = 0

    def load(self) -> None:
        self.load_calls += 1
        self.load_thread = threading.current_thread().name

    def create_session(self, on_result) -> FakeSession:
        self.session_thread = threading.current_thread().name
        return FakeSession(on_result)


def _connect_with(engine, monkeypatch) -> None:
    monkeypatch.setattr(registry, "get_engine", lambda name: engine)
    client = TestClient(app)
    mid = client.post("/meetings", json={"engine": "threadfake"}).json()["id"]
    with client.websocket_connect(f"/ws/transcribe?engine=threadfake&meeting_id={mid}") as ws:
        ws.send_bytes(b"\x00\x01" * 1000)
        ws.receive_json()


def test_thread_safe_engine_loads_off_the_event_loop(monkeypatch) -> None:
    """A torch/CTranslate2 engine loads in an executor, so the loop stays free to flush the
    WebSocket handshake while a multi-GB model is still loading."""
    engine = _ThreadRecordingEngine(thread_safe=True)
    _connect_with(engine, monkeypatch)

    assert engine.load_calls == 1, "the handler must load the model itself, not leave it to create_session"
    assert engine.load_thread is not None and engine.session_thread is not None
    assert engine.load_thread != engine.session_thread, (
        f"load ran on the event-loop thread ({engine.load_thread}) — it must run in an executor"
    )


def test_mlx_style_engine_still_loads_on_the_event_loop(monkeypatch) -> None:
    """Parakeet/MLX keeps its model and ops thread-local, so its load must NOT be moved to a
    worker thread (CLAUDE.md). Default engines therefore still load inline via create_session."""
    engine = _ThreadRecordingEngine(thread_safe=False)
    assert engine.model_load_is_thread_safe is False  # the safe default
    _connect_with(engine, monkeypatch)

    assert engine.load_calls == 0, "the handler must not pre-load an MLX-style engine off-thread"
    assert engine.session_thread is not None

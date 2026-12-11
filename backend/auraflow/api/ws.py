"""WebSocket streaming transcription.

Client opens ``ws://127.0.0.1:<port>/ws/transcribe?engine=whisper&meeting_id=<id>`` and sends
raw 16 kHz mono int16 PCM binary frames. The server relays result frames
``{is_partial, data:{text}, time}`` and persists finalized segments to the meeting.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import wave

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from . import agent, retranscribe
from .. import db
from ..audio.energy_vad import EnergyVad
from ..audio.silence_guard import Config, SilenceGuard, State
from ..config import load_settings, meeting_audio_path
from ..engines import models as model_catalog
from ..engines import registry

router = APIRouter()

log = logging.getLogger("auraflow.silence_guard")

# Under this much detected speech over the whole recording, an *auto-stopped* meeting is treated
# as an empty room and hard-deleted (Slice 4) — mirrors the Android EMPTY_VOICED_MS.
EMPTY_VOICED_MS = 10_000


def _new_silence_guard() -> SilenceGuard:
    """Silence Guard state machine with production thresholds. A single seam so tests can inject
    tiny thresholds (monkeypatch this) and so a live/dev run can compress the minutes-long clocks
    to seconds via AURAFLOW_SILENCE_GUARD_FAST — never set that in production."""
    if os.environ.get("AURAFLOW_SILENCE_GUARD_FAST"):
        return SilenceGuard(Config(pause_after_ms=5_000, stop_after_ms=15_000, veto_ms=5_000,
                                   sustained_speech_reset_ms=5_000))
    return SilenceGuard()


def _wants_keep(text: str) -> bool:
    """A client control frame requesting to keep recording through the veto ({"keep": true})."""
    try:
        return bool(json.loads(text).get("keep"))
    except Exception:
        return False


def _has_transcript(meeting_id: int) -> bool:
    """Whether the meeting has any non-blank transcript segment — a stronger 'someone spoke' signal
    than voiced_ms on desktop, where STT runs live so real words are already persisted at stop time."""
    try:
        return any((s.get("text") or "").strip() for s in db.list_segments(meeting_id))
    except Exception:
        return False


@router.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket) -> None:
    await websocket.accept()
    engine_name = websocket.query_params.get("engine") or None
    raw_meeting = websocket.query_params.get("meeting_id")
    meeting_id = int(raw_meeting) if raw_meeting and raw_meeting.isdigit() else None

    engine = registry.get_engine(engine_name)
    if engine is None:
        await websocket.send_json({"error": f"unknown or unavailable engine: {engine_name}"})
        await websocket.close()
        return

    if meeting_id is not None and db.get_meeting(meeting_id) is None:
        await websocket.send_json({"error": f"meeting {meeting_id} not found"})
        await websocket.close()
        return

    # Refuse to start if the selected model isn't on disk, rather than triggering a silent
    # multi-GB download inline. Only catalog engines/models are gated; anything else (e.g. a
    # custom model name, or the test fake engine) passes through to load as before.
    settings = load_settings()
    resolved = engine_name or settings.default_engine
    selected = {
        "whisper": settings.whisper_model,
        "faster-whisper": settings.faster_whisper_model,
        "parakeet": settings.parakeet_model,
    }.get(resolved)
    if (
        resolved in model_catalog.engines_in_catalog()
        and selected
        and model_catalog.get_model(resolved, selected) is not None
        and not model_catalog.is_downloaded(resolved, selected)
    ):
        await websocket.send_json(
            {"error": f"model '{selected}' is not downloaded — download it in Settings", "code": "model_missing"}
        )
        await websocket.close()
        return

    # Load the model BEFORE minting the session, and off the event loop where we are allowed to.
    # Loading inline was the "press accept and nothing happens" bug: whisper large-v3-turbo takes
    # ~80 s to load, which starved the loop, so the WS handshake this client had already been
    # accepted for was never flushed and Chromium tore the socket down after ~40 s. The renderer
    # showed no feedback for that whole window. Parakeet/MLX must load on this thread (its ops are
    # thread-local, see CLAUDE.md), so it still loads inline via create_session below.
    state = {"idx": 0}

    async def on_result(result: dict) -> None:
        # Persist finalized segments BEFORE sending, so a closing/closed socket
        # (e.g. the user just hit Stop) can't drop the last segment.
        if not result.get("is_partial", True) and meeting_id is not None:
            text = (result.get("data", {}).get("text") or "").strip()
            if text:
                try:
                    db.add_segment(meeting_id, state["idx"], text, int(result.get("time", 0)))
                    state["idx"] += 1
                except Exception:
                    pass  # don't let a persist failure kill the session
        try:
            await websocket.send_json(result)
        except Exception:
            pass  # client gone; any finalized segment is already saved

    # Save the raw recording so it can be diarized later (post-hoc). 16 kHz mono int16 —
    # exactly the PCM frames the client streams — written incrementally as they arrive.
    # Only for a real meeting; an unsaved session records nothing.
    wav_writer = None
    if meeting_id is not None:
        try:
            wf = wave.open(str(meeting_audio_path(meeting_id)), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wav_writer = wf
        except Exception:
            pass  # never let recording-to-disk break transcription

    # Silence Guard (docs/plans/silence-guard-desktop-port.md): a per-frame RMS detector feeds the
    # ported state machine. Only for a real, saved meeting and only when enabled — otherwise the
    # whole path is skipped so behavior stays byte-for-byte identical. The client is told the
    # silence status over the same WS (paused eyebrow + live veto countdown), and can send back
    # {"keep": true} during the veto to keep recording.
    guard = _new_silence_guard() if (settings.silence_guard and meeting_id is not None) else None
    vad = EnergyVad() if guard is not None else None
    sg_prev_state: State | None = None          # for transition logging
    sg_prev_sent: tuple | None = None            # last (state, veto_seconds) pushed to the client
    sg_auto_stop_sent = False

    if engine.model_load_is_thread_safe:
        await asyncio.get_running_loop().run_in_executor(None, engine.load)
    session = engine.create_session(on_result)
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            text = message.get("text")
            if text is not None:
                # The only client control frame today: {"keep": true} — the user tapped "Keep
                # recording" during the veto. Re-arm the guard (doubling the backoff) to ACTIVE.
                if guard is not None and _wants_keep(text):
                    snap = guard.keep_recording()
                    sg_prev_state = snap.state
                    sg_auto_stop_sent = False
                    sg_prev_sent = (snap.state, snap.veto_seconds_remaining)
                    log.info("silence-guard[%s] keep-recording -> active", meeting_id)
                    try:
                        await websocket.send_json(
                            {"type": "silence_state", "state": snap.state.value, "veto_seconds": 0}
                        )
                    except Exception:
                        pass
                continue
            data = message.get("bytes")
            if data is None:
                continue

            if guard is not None and vad is not None:
                frame_ms = (len(data) // 2) / 16.0  # 16 kHz mono int16: 16 samples per ms
                snap = guard.on_frame(vad.is_voiced(data), frame_ms)
                if snap.state != sg_prev_state:
                    log.info(
                        "silence-guard[%s] %s -> %s (voiced_ms=%d silence_ms=%d floor=%.4f)",
                        meeting_id, sg_prev_state.value if sg_prev_state else "start",
                        snap.state.value, snap.voiced_ms, snap.silence_ms, vad.floor,
                    )
                    sg_prev_state = snap.state
                # Push the client-visible silence status (paused eyebrow + live per-second veto
                # countdown) whenever it changes. Skip the redundant initial ACTIVE so a control
                # frame never precedes the first transcript.
                sent = (snap.state, snap.veto_seconds_remaining)
                if sent != sg_prev_sent and not (sg_prev_sent is None and snap.state == State.ACTIVE):
                    try:
                        await websocket.send_json(
                            {"type": "silence_state", "state": snap.state.value,
                             "veto_seconds": snap.veto_seconds_remaining}
                        )
                    except Exception:
                        pass
                sg_prev_sent = sent
                # Veto expired → tell the client to stop (it runs the normal stop/finalize path,
                # mirroring Android routing auto-stop through the ViewModel, not a backend self-stop).
                # `empty` lets the client skip navigating into a junk recording; the backend
                # hard-deletes it in Slice 4. Send once.
                if snap.auto_stop_requested and not sg_auto_stop_sent:
                    sg_auto_stop_sent = True
                    empty = guard.voiced_ms < EMPTY_VOICED_MS
                    log.info(
                        "silence-guard[%s] auto-stop (voiced_ms=%d empty=%s)",
                        meeting_id, guard.voiced_ms, empty,
                    )
                    try:
                        await websocket.send_json({"type": "auto_stop", "empty": empty})
                    except Exception:
                        pass
                # Pause tier: transcribe + save only ACTIVE frames. Skipping the STT feed on
                # silence is the desktop payoff — no live inference on an empty room.
                if snap.state != State.ACTIVE:
                    continue
            if wav_writer is not None:
                try:
                    wav_writer.writeframes(data)
                except Exception:
                    pass
            session.add_chunk(data)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass  # e.g. a malformed frame; end the session cleanly
    finally:
        # Inner finally so the recording is always flushed and the auto-transcribe hook always
        # fires, even if session.close() raises (or the task is cancelled) — otherwise a close
        # error would leak the WAV handle and skip the hook.
        try:
            await session.close()
        finally:
            if wav_writer is not None:
                try:
                    wav_writer.close()
                except Exception:
                    pass
            # Silence Guard empty-content guard: if the recording ended via an auto-stop with under
            # EMPTY_VOICED_MS of detected speech AND no real transcript, it was an empty room —
            # discard it entirely (row + WAV) and skip the post-stop passes below, so a forgotten
            # recording never litters history or burns a summary/agent run on nothing.
            # The transcript check is a desktop-only guard the Android reference lacks (Android STT
            # is post-stop, so no segments exist yet): the RMS detector undercounts real speech by
            # ~17% (word gaps), so voiced_ms alone would false-delete a genuine ~11s recording. Both
            # signals must agree it's empty before an irreversible delete.
            if (
                meeting_id is not None
                and guard is not None
                and guard.auto_stop_requested
                and guard.voiced_ms < EMPTY_VOICED_MS
                and not _has_transcript(meeting_id)
            ):
                log.info(
                    "silence-guard[%s] empty auto-stop → hard-delete (voiced_ms=%d)",
                    meeting_id, guard.voiced_ms,
                )
                try:
                    db.delete_meeting(meeting_id)
                    meeting_audio_path(meeting_id).unlink(missing_ok=True)
                except Exception:
                    pass
            # Otherwise the WAV is flushed and post-stop automation may start. macOS optionally
            # re-transcribes with large-v3-turbo inside the agent's own coordinated slot, then generates the report.
            # Windows agent owns saved-WAV transcription + no-confirm classify/title/summary/actions.
            elif meeting_id is not None:
                try:
                    if not agent.autostart_if_enabled(meeting_id):
                        retranscribe.autostart_if_enabled(meeting_id)
                except Exception:
                    pass

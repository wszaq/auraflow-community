"""Detector + state machine together at PRODUCTION thresholds, mirroring the api/ws.py per-frame
loop over realistic PCM. The unit suites prove each half; this proves the seam — that the RMS
detector's classifications actually drive the real 60s/180s guard through pause → veto → auto-stop,
and that a speech burst resumes it.
"""
import numpy as np

from auraflow.audio.energy_vad import EnergyVad
from auraflow.audio.silence_guard import SilenceGuard, State

FRAME = 1600  # 100 ms


def _pcm(amp01: float) -> bytes:
    t = np.arange(FRAME, dtype=np.float32)
    return (np.sin(2 * np.pi * 220.0 * t / 16000.0) * amp01 * 32767.0).astype(np.int16).tobytes()


QUIET = _pcm(0.006)   # near-ambient quiet room
SPEECH = _pcm(0.15)   # normal speaking level


def _run(chunks):
    """Feed chunks through a fresh detector+guard exactly like api/ws.py; return (final_snap, states)."""
    vad, guard = EnergyVad(), SilenceGuard()
    snap = None
    states = []
    for c in chunks:
        frame_ms = (len(c) // 2) / 16.0
        snap = guard.on_frame(vad.is_voiced(c), frame_ms)
        states.append(snap.state)
    return snap, states


def _sec(pcm_frame, seconds):
    return [pcm_frame] * (seconds * 10)  # 10 frames/sec


def test_quiet_room_progresses_pause_then_veto_then_autostop():
    # 5s speech, then a long walk-away silence. Expect the guard to pause, then veto, then latch.
    snap, states = _run(_sec(SPEECH, 5) + _sec(QUIET, 215))
    assert State.PAUSED in states, "never paused on sustained silence"
    assert State.VETO in states, "never reached the veto countdown"
    assert snap.auto_stop_requested, "auto-stop never latched after the veto"
    # Ordering: first pause precedes first veto precedes the latch.
    assert states.index(State.PAUSED) < states.index(State.VETO)


def test_speech_burst_during_silence_resumes_active():
    # Quiet long enough to PAUSE, then a burst of speech → back to ACTIVE, no auto-stop.
    snap, states = _run(_sec(SPEECH, 3) + _sec(QUIET, 90) + _sec(SPEECH, 3))
    assert State.PAUSED in states
    assert snap.state == State.ACTIVE
    assert not snap.auto_stop_requested
    assert snap.voiced_ms > 0


def test_realistic_speech_never_pauses():
    # Real speech isn't a constant tone — it has sub-second gaps between words/breaths. That
    # cadence (3s talk / 0.4s gap, well under the 60s pause) must keep the guard ACTIVE for a
    # whole meeting: the gaps fast-fall the floor so speech never gets absorbed into it.
    one_cycle = _sec(SPEECH, 3) + [QUIET] * 4  # 3s speech, 0.4s gap
    snap, states = _run(one_cycle * 40)  # ~136 s of natural speech
    assert set(states) == {State.ACTIVE}, f"paused/stopped mid-speech: {set(s.value for s in states)}"
    assert not snap.auto_stop_requested

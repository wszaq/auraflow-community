"""Timing correctness of the Silence Guard state machine (docs/plans/silence-guard.md §4.2, §6).

Direct port of the Android JVM suite
(``android/app/src/test/java/com/auraflow/audio/SilenceGuardTest.kt``). Small round-number config
so transitions land on whole frame counts; frames are 100 ms.
"""
from auraflow.audio.silence_guard import Config, SilenceGuard, State

CFG = Config(
    pause_after_ms=1_000,
    stop_after_ms=3_000,
    veto_ms=500,
    stop_backoff_cap_ms=8_000,
    sustained_speech_reset_ms=1_000,
)
FRAME_MS = 100


def feed(g: SilenceGuard, voiced: bool, ms: int):
    """Feed ``ms`` of one classification in FRAME_MS steps (ms must be a positive multiple);
    return the last snapshot."""
    snap = None
    elapsed = 0
    while elapsed < ms:
        snap = g.on_frame(voiced, FRAME_MS)
        elapsed += FRAME_MS
    assert snap is not None, "feed() needs ms >= FRAME_MS"
    return snap


def test_speech_keeps_active_and_accumulates_voiced():
    g = SilenceGuard(CFG)
    snap = feed(g, voiced=True, ms=2_000)
    assert snap.state == State.ACTIVE
    assert snap.silence_ms == 0
    assert snap.voiced_ms == 2_000
    assert not snap.auto_stop_requested


def test_pauses_at_pause_threshold():
    g = SilenceGuard(CFG)
    assert feed(g, voiced=False, ms=900).state == State.ACTIVE
    assert feed(g, voiced=False, ms=200).state == State.PAUSED  # crosses 1000


def test_veto_at_stop_threshold_then_auto_stop_after_countdown():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=2_900)  # just under stop
    assert g.state == State.PAUSED
    at_veto = feed(g, voiced=False, ms=200)  # crosses 3000 → VETO
    assert at_veto.state == State.VETO
    assert not at_veto.auto_stop_requested
    assert at_veto.veto_seconds_remaining == 1  # 500ms veto → 1s remaining, counting down
    stopped = feed(g, voiced=False, ms=600)  # exhaust the 500ms veto
    assert stopped.auto_stop_requested


def test_returning_speech_resumes_from_paused():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=1_200)
    assert g.state == State.PAUSED
    resumed = feed(g, voiced=True, ms=100)
    assert resumed.state == State.ACTIVE
    assert resumed.silence_ms == 0


def test_returning_speech_cancels_veto():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=3_100)  # into VETO
    assert g.state == State.VETO
    resumed = feed(g, voiced=True, ms=100)
    assert resumed.state == State.ACTIVE
    assert not resumed.auto_stop_requested


def test_keep_recording_doubles_stop_threshold():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=3_100)  # → VETO at base 3000
    assert g.state == State.VETO
    g.keep_recording()
    assert g.state == State.ACTIVE
    # Threshold is now 6000: silence to 5900 must NOT re-veto...
    feed(g, voiced=False, ms=5_900)
    assert g.state == State.PAUSED
    # ...but crossing 6000 does.
    assert feed(g, voiced=False, ms=200).state == State.VETO


def test_keep_recording_backoff_doubles_then_caps():
    g = SilenceGuard(CFG)
    # base 3000 → 6000 → 12000(capped to 8000) → stays 8000
    feed(g, voiced=False, ms=3_100); g.keep_recording()  # 6000
    feed(g, voiced=False, ms=6_100); g.keep_recording()  # min(12000, 8000) = 8000
    feed(g, voiced=False, ms=8_100); g.keep_recording()  # min(16000, 8000) = 8000
    # Now at cap 8000: 7900 silence pauses, 8000 vetoes.
    feed(g, voiced=False, ms=7_900)
    assert g.state == State.PAUSED
    assert feed(g, voiced=False, ms=200).state == State.VETO


def test_sustained_speech_resets_backoff():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=3_100); g.keep_recording()  # threshold now 6000
    feed(g, voiced=True, ms=1_000)  # sustained speech ≥ reset_ms → threshold back to 3000
    # Prove it's back to base: 2900 silence pauses, 3000 vetoes.
    feed(g, voiced=False, ms=2_900)
    assert g.state == State.PAUSED
    assert feed(g, voiced=False, ms=200).state == State.VETO


def test_voiced_ms_counts_only_active_speech():
    g = SilenceGuard(CFG)
    feed(g, voiced=True, ms=500)    # 500 voiced
    feed(g, voiced=False, ms=2_000)  # silence, no voiced accrual
    snap = feed(g, voiced=True, ms=300)  # +300 voiced
    assert snap.voiced_ms == 800


def test_auto_stop_is_latched():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=4_000)  # through veto → auto-stop
    assert g.on_frame(True, 100).auto_stop_requested  # even speech can't un-latch it
    assert g.on_frame(False, 100).auto_stop_requested


def test_keep_recording_after_auto_stop_latch_clears_it():
    # The race the veto exists to prevent: a "Keep recording" tap that lands (via the caller's
    # grace window) after the veto already latched must cancel the auto-stop, not be ignored.
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=4_000)  # through the veto → auto-stop latched
    assert g.auto_stop_requested
    g.keep_recording()
    assert not g.auto_stop_requested
    assert g.state == State.ACTIVE
    # on_frame is un-frozen: the machine actually resumes and accrues voiced time again.
    snap = feed(g, voiced=True, ms=200)
    assert snap.state == State.ACTIVE
    assert snap.voiced_ms > 0


def test_reset_returns_to_active():
    g = SilenceGuard(CFG)
    feed(g, voiced=False, ms=4_000)
    g.reset()
    assert g.state == State.ACTIVE
    assert g.silence_ms == 0
    assert g.voiced_ms == 0
    assert not g.on_frame(False, 100).auto_stop_requested


def test_veto_seconds_remaining_zero_outside_veto():
    g = SilenceGuard(CFG)
    assert g.veto_seconds_remaining == 0  # ACTIVE
    feed(g, voiced=False, ms=1_200)
    assert g.state == State.PAUSED
    assert g.veto_seconds_remaining == 0  # PAUSED

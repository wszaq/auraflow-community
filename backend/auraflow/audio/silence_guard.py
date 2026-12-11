"""Pure state machine for Silence Guard (docs/plans/silence-guard.md §4.2).

Direct Python port of the shipped Android reference
(``android/app/src/main/java/com/auraflow/audio/SilenceGuard.kt``) — same transitions, same
thresholds, same tests. One continuous-silence timer drives **ACTIVE → PAUSED → VETO →
auto-stop**, with any speech collapsing straight back to ACTIVE. Deliberately free of audio /
VAD / websocket dependencies so the whole thing is unit-testable off a synthetic frame stream —
the sole place the feature's timing correctness is proven.

Fed one classified capture frame at a time via :meth:`on_frame`; the caller reacts to the returned
:class:`Snapshot`: skip feeding STT + the WAV tee while :attr:`State.PAUSED`/``VETO``, show the
countdown in ``VETO``, and finalize the recording once :attr:`Snapshot.auto_stop_requested`
latches. :attr:`voiced_ms` accumulates only ACTIVE speech and is the empty-content signal the
caller reads at stop time.

Desktop note: transcription is *live* here (unlike Android's post-stop STT), so the pause tier's
real payoff is skipping live STT compute, not just WAV bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Config:
    pause_after_ms: int = 60_000          # ~60s silence → pause writing/transcribing
    stop_after_ms: int = 180_000          # 3 min total continuous silence → veto countdown
    veto_ms: int = 15_000                 # countdown before auto-stop (fires at stop+veto)
    stop_backoff_cap_ms: int = 1_800_000  # 30 min cap on the doubled stop threshold
    sustained_speech_reset_ms: int = 60_000  # ACTIVE speech that resets the backoff multiplier


class State(Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    VETO = "veto"


@dataclass(frozen=True)
class Snapshot:
    state: State
    silence_ms: int
    voiced_ms: int
    veto_seconds_remaining: int
    auto_stop_requested: bool


class SilenceGuard:
    def __init__(self, cfg: Config | None = None) -> None:
        self._cfg = cfg or Config()
        self.state: State = State.ACTIVE
        self.silence_ms: int = 0
        self.voiced_ms: int = 0
        # Latches true when the veto countdown expires; the caller finalizes the recording.
        # Cleared by keep_recording() (so a keep during the caller's grace window cancels an
        # already-latched stop).
        self.auto_stop_requested: bool = False
        # The stop threshold in force right now — doubled by each keep_recording() tap, capped,
        # reset by sustained speech. Starts at Config.stop_after_ms.
        self._effective_stop_ms: int = self._cfg.stop_after_ms
        self._sustained_active_ms: int = 0
        self._veto_elapsed_ms: int = 0

    @property
    def veto_seconds_remaining(self) -> int:
        """Whole seconds left in the veto countdown, 0 outside VETO — drives the on-screen +
        notification countdown."""
        if self.state != State.VETO:
            return 0
        remaining = max(0, self._cfg.veto_ms - self._veto_elapsed_ms)
        return (remaining + 999) // 1000  # ceil to whole seconds

    def on_frame(self, voiced: bool, frame_ms: int) -> Snapshot:
        """Feed one capture frame; ``voiced`` = the detector said speech, ``frame_ms`` = its
        wall-clock length."""
        if self.auto_stop_requested:
            return self._snapshot()  # latched — the caller is already finalizing
        if voiced:
            self.silence_ms = 0
            self._veto_elapsed_ms = 0
            if self.state != State.ACTIVE:
                # Returning speech cancels a pause/veto. This is NOT a keep-tap: the backoff
                # multiplier is left untouched (only an explicit tap bumps it).
                self.state = State.ACTIVE
                self._sustained_active_ms = 0
            self.voiced_ms += frame_ms
            self._sustained_active_ms += frame_ms
            if self._sustained_active_ms >= self._cfg.sustained_speech_reset_ms:
                self._effective_stop_ms = self._cfg.stop_after_ms  # a present-but-quiet user isn't re-nagged
        else:
            self._sustained_active_ms = 0
            self.silence_ms += frame_ms
            if self.state == State.ACTIVE:
                if self.silence_ms >= self._cfg.pause_after_ms:
                    self.state = State.PAUSED
            elif self.state == State.PAUSED:
                if self.silence_ms >= self._effective_stop_ms:
                    self.state = State.VETO
                    self._veto_elapsed_ms = 0
            elif self.state == State.VETO:
                self._veto_elapsed_ms += frame_ms
                if self._veto_elapsed_ms >= self._cfg.veto_ms:
                    self.auto_stop_requested = True
        return self._snapshot()

    def keep_recording(self) -> Snapshot:
        """User tapped "Keep recording": double the effective stop threshold (capped at
        Config.stop_backoff_cap_ms) and return to ACTIVE. Only an explicit tap bumps the backoff —
        a returning-speech resume does not (see on_frame)."""
        self._effective_stop_ms = min(self._effective_stop_ms * 2, self._cfg.stop_backoff_cap_ms)
        self.state = State.ACTIVE
        self.silence_ms = 0
        self._veto_elapsed_ms = 0
        self._sustained_active_ms = 0
        # Clear a latched auto-stop: if the veto had just expired, this keep (applied within the
        # caller's grace window) cancels it and un-freezes on_frame. Also re-arms a later veto.
        self.auto_stop_requested = False
        return self._snapshot()

    def reset(self) -> None:
        self.state = State.ACTIVE
        self.silence_ms = 0
        self.voiced_ms = 0
        self._effective_stop_ms = self._cfg.stop_after_ms
        self._sustained_active_ms = 0
        self._veto_elapsed_ms = 0
        self.auto_stop_requested = False

    def _snapshot(self) -> Snapshot:
        return Snapshot(
            state=self.state,
            silence_ms=self.silence_ms,
            voiced_ms=self.voiced_ms,
            veto_seconds_remaining=self.veto_seconds_remaining,
            auto_stop_requested=self.auto_stop_requested,
        )

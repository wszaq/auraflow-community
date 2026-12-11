"""Adaptive-noise-floor speech/silence detector over 16 kHz mono int16 PCM.

The signal Silence Guard's state machine consumes: "is this frame louder than the room's
ambient by a margin?". This is deliberately *not* a phonetic VAD — the desktop v1 trades the
robustness of a real Silero VAD for zero new dependencies / no model download
(docs/plans/silence-guard-desktop-port.md §4.1, chosen 2026-07-18).

An adaptive floor (slow-rise / fast-fall EMA of frame RMS) learns steady background noise
(fan / AC / hum) so a *loud but empty* room still reads as silence — the failure a fixed
loudness threshold can't handle. A frame is voiced when its RMS clears ``max(floor, MIN_FLOOR)``
times ``MARGIN``. The floor rises slowly (so a speech burst barely moves it) and falls quickly
(so it returns to ambient the moment talking stops, settling around the inter-word noise level).

Known limitation vs a real VAD: fooled by speech-like background audio (a TV / music left on) —
that keeps RMS fluctuating above the floor. The veto countdown is the backstop.
"""
from __future__ import annotations

import math

import numpy as np


class EnergyVad:
    def __init__(
        self,
        *,
        margin: float = 2.0,          # ~6 dB over the adaptive floor
        min_floor: float = 0.003,     # absolute floor so digital silence can't be cleared by margin*~0
        rise_tau_ms: float = 30_000,  # slow: real speech (with word/breath gaps) never inflates the
        #                               floor into swallowing itself; only steady multi-minute noise does
        fall_tau_ms: float = 1_000,   # fast: drop back to ambient between utterances
    ) -> None:
        self._margin = margin
        self._min_floor = min_floor
        self._rise_tau_ms = rise_tau_ms
        self._fall_tau_ms = fall_tau_ms
        self._floor = min_floor

    @property
    def floor(self) -> float:
        """Current adaptive noise-floor estimate (normalized RMS) — exposed for logging/tuning."""
        return self._floor

    def is_voiced(self, pcm: bytes) -> bool:
        """Classify one PCM chunk (16 kHz mono int16). Empty chunk → silent."""
        n = len(pcm) // 2
        if n == 0:
            return False
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        voiced = rms > max(self._floor, self._min_floor) * self._margin
        # Adapt toward this frame's RMS: rise slowly, fall fast. Time-constant EMA so behavior is
        # independent of the (fixed 100 ms today, but not assumed) chunk size.
        frame_ms = n / 16.0  # 16 samples per ms at 16 kHz
        tau = self._rise_tau_ms if rms > self._floor else self._fall_tau_ms
        alpha = math.exp(-frame_ms / tau)
        self._floor = alpha * self._floor + (1.0 - alpha) * rms
        return voiced

    def reset(self) -> None:
        self._floor = self._min_floor

"""Behavioral checks for the RMS/adaptive-floor detector (auraflow.audio.energy_vad).

Synthetic sine chunks at a known amplitude → known RMS (= amp / sqrt(2)); frames are 100 ms
(1600 samples), the worklet's real chunk size.
"""
import numpy as np

from auraflow.audio.energy_vad import EnergyVad

FRAME = 1600  # 100 ms @ 16 kHz


def pcm(amp01: float, n: int = FRAME) -> bytes:
    """A sine at amplitude ``amp01`` (0..1 of full scale) as int16 mono PCM bytes."""
    t = np.arange(n, dtype=np.float32)
    sig = np.sin(2 * np.pi * 220.0 * t / 16000.0) * amp01
    return (sig * 32767.0).astype(np.int16).tobytes()


def test_loud_frame_is_voiced():
    v = EnergyVad()
    assert v.is_voiced(pcm(0.2)) is True  # clear speech-level amplitude


def test_digital_silence_is_not_voiced():
    v = EnergyVad()
    assert v.is_voiced(b"\x00\x00" * FRAME) is False


def test_empty_chunk_is_not_voiced():
    assert EnergyVad().is_voiced(b"") is False


def test_quiet_below_absolute_floor_is_not_voiced():
    v = EnergyVad()
    # amp 0.002 → RMS ~0.0014, below min_floor(0.003)*margin(2) = 0.006
    assert v.is_voiced(pcm(0.002)) is False


def test_adaptive_floor_learns_steady_loud_noise():
    # The whole point vs a fixed threshold: a loud but STEADY background (empty room with a fan)
    # is voiced at first, then the floor rises to absorb it and it reads as silence.
    v = EnergyVad()
    assert v.is_voiced(pcm(0.05)) is True  # warm-up: floor still low → reads as sound
    for _ in range(400):  # 40 s of the same steady level
        v.is_voiced(pcm(0.05))
    assert v.is_voiced(pcm(0.05)) is False  # learned → now silence relative to the floor


def test_speech_burst_over_learned_ambient_is_voiced():
    v = EnergyVad()
    for _ in range(400):  # learn a moderate ambient
        v.is_voiced(pcm(0.02))
    assert v.is_voiced(pcm(0.2)) is True  # speech well above the learned floor still fires


def test_floor_falls_back_after_speech_stops():
    # After speech, the fast-fall floor must return toward ambient so the next quiet frame reads
    # as silence (not stay inflated by the speech and swallow real silence).
    v = EnergyVad()
    for _ in range(50):  # 5 s of speech-level audio raises the floor somewhat
        v.is_voiced(pcm(0.2))
    for _ in range(60):  # 6 s of genuine quiet
        v.is_voiced(pcm(0.001))
    assert v.is_voiced(pcm(0.001)) is False


def test_reset_clears_floor():
    v = EnergyVad()
    for _ in range(400):
        v.is_voiced(pcm(0.05))
    v.reset()
    assert v.floor == v._min_floor  # noqa: SLF001 — asserting the reset invariant

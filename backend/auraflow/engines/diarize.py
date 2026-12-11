"""Post-hoc speaker diarization.

Re-transcribe a finished recording with word timestamps, diarize it with sherpa-onnx, then
align the two into speaker-labelled segments.

This runs off the live path (in a background thread), so transcription uses a thread-safe
engine regardless of the engine used live — it never touches parakeet/MLX, whose compute is
thread-bound. macOS uses openai-whisper (torch); Windows/Linux use faster-whisper (CTranslate2,
also thread-safe, and the only STT engine bundled there — see registry.py). Heavy deps are
imported lazily so importing this module stays cheap and the pure alignment logic is
unit-testable without them.
"""
from __future__ import annotations

import sys
import wave

import numpy as np


def _read_wav_mono16k(path: str) -> np.ndarray:
    with wave.open(path) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("diarization expects a 16 kHz mono int16 WAV")
        frames = f.readframes(f.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def _transcribe_words(wav_path: str, whisper_model: str) -> list[dict]:
    if sys.platform == "darwin":
        import whisper  # lazy: pulls torch

        result = whisper.load_model(whisper_model).transcribe(wav_path, word_timestamps=True, fp16=False)
        words: list[dict] = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                if (w.get("word") or "").strip():
                    words.append({"word": w["word"], "start": float(w["start"]), "end": float(w["end"])})
        return words

    from faster_whisper import WhisperModel  # lazy: pulls ctranslate2

    segments, _info = WhisperModel(whisper_model, device="cpu", compute_type="int8").transcribe(
        wav_path, word_timestamps=True
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            if (w.word or "").strip():
                words.append({"word": w.word, "start": float(w.start), "end": float(w.end)})
    return words


def _diarize_turns(
    wav_path: str, segmentation_model: str, embedding_model: str, num_speakers: int | None
) -> list[tuple[float, float, int]]:
    import sherpa_onnx

    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation_model),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedding_model),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=int(num_speakers) if num_speakers and num_speakers > 0 else -1,
            threshold=0.5,  # only used when num_clusters < 0 (auto-detect)
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not cfg.validate():
        raise RuntimeError("invalid sherpa-onnx diarization config — check model paths")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    result = sd.process(_read_wav_mono16k(wav_path)).sort_by_start_time()
    return [(float(s.start), float(s.end), int(s.speaker)) for s in result]


# A cluster holding less speech than this is clustering noise rather than a person: its turns are
# reattached to the nearest real speaker instead of minting an identity nobody can name. Measured on
# a real 40-min Polish meeting with 2-3 actual speakers, the auto-detected clusters had a long tail
# of sub-5-second entries at every threshold tried (0.5-0.9).
MIN_SPEAKER_SPEECH_S = 5.0

# Above this the clustering has plainly failed; no label at all beats a hundred wrong ones, and
# api/diarize.py's failure path already retains the plain transcript (replace_segments never runs)
# and the UI offers "Retry speaker ID" with an explicit "# speakers" count.
MAX_PLAUSIBLE_SPEAKERS = 12


def _label(speaker: int) -> str:
    return f"Speaker {speaker + 1}"


def _speech_by_speaker(turns: list[tuple[float, float, int]]) -> dict[int, float]:
    totals: dict[int, float] = {}
    for start, end, speaker in turns:
        totals[speaker] = totals.get(speaker, 0.0) + (end - start)
    return totals


def _merge_noise_speakers(
    turns: list[tuple[float, float, int]],
) -> list[tuple[float, float, int]]:
    """Reattach turns from negligible-speech clusters to the nearest surviving speaker.

    Pure. Turns are relabelled, never dropped, so timeline coverage stays identical and every word
    still lands on some speaker. Returns ``turns`` unchanged when no cluster survives the floor
    (an all-noise result is left for the caller's plausibility check to judge).
    """
    totals = _speech_by_speaker(turns)
    keep = {spk for spk, total in totals.items() if total >= MIN_SPEAKER_SPEECH_S}
    if not keep or len(keep) == len(totals):
        return turns
    survivors = [t for t in turns if t[2] in keep]

    def nearest(start: float, end: float) -> int:
        mid = (start + end) / 2
        return min(survivors, key=lambda t: abs((t[0] + t[1]) / 2 - mid))[2]

    return [(s, e, spk if spk in keep else nearest(s, e)) for s, e, spk in turns]


def _compact_speakers(
    turns: list[tuple[float, float, int]],
) -> list[tuple[float, float, int]]:
    """Renumber speakers to 0..N-1 in order of first appearance. Pure.

    sherpa hands back raw cluster indices, so an over-split recording produced labels like
    "Speaker 358" for a meeting with three people. Compacting keeps the legend readable and makes
    the label depend only on speaking order.
    """
    order: dict[int, int] = {}
    for _start, _end, speaker in turns:
        order.setdefault(speaker, len(order))
    return [(s, e, order[spk]) for s, e, spk in turns]


def _assign_speaker(start: float, end: float, turns: list[tuple[float, float, int]]) -> int:
    if not turns:
        return 0
    def overlap(t: tuple[float, float, int]) -> float:
        return min(end, t[1]) - max(start, t[0])

    best = max(turns, key=overlap)
    if overlap(best) > 0:
        return best[2]
    mid = (start + end) / 2  # word in a gap between turns → nearest turn by midpoint
    return min(turns, key=lambda t: abs((t[0] + t[1]) / 2 - mid))[2]


def _assign_and_group(words: list[dict], turns: list[tuple[float, float, int]]) -> list[dict]:
    """Pure: assign each word to the max-overlap speaker turn, then merge consecutive
    same-speaker words into segments. ``turns`` is (start_s, end_s, speaker_int)."""
    segments: list[dict] = []
    cur_spk: int | None = None
    cur: dict | None = None
    for w in words:
        spk = _assign_speaker(w["start"], w["end"], turns)
        if cur is not None and cur_spk == spk:
            cur["text"] += w["word"]
            cur["end_ms"] = round(w["end"] * 1000)
        else:
            if cur is not None:
                cur["text"] = cur["text"].strip()
                segments.append(cur)
            cur_spk = spk
            cur = {
                "speaker": _label(spk),
                "text": w["word"],
                "start_ms": round(w["start"] * 1000),
                "end_ms": round(w["end"] * 1000),
            }
    if cur is not None:
        cur["text"] = cur["text"].strip()
        segments.append(cur)
    return segments


def diarize_wav(
    wav_path: str,
    *,
    whisper_model: str,
    segmentation_model: str,
    embedding_model: str,
    num_speakers: int | None = None,
) -> list[dict]:
    """Diarize a recording into ``[{text, speaker, start_ms, end_ms}, ...]`` (idx-ordered).

    Raises ``RuntimeError`` when auto-detection produces an implausible number of speakers; the API
    layer turns that into ``diarization_status = "error"``, keeps the plain transcript, and offers a
    retry with an explicit count.
    """
    words = _transcribe_words(wav_path, whisper_model)
    if not words:
        return []
    turns = _diarize_turns(wav_path, segmentation_model, embedding_model, num_speakers)
    if not (num_speakers and num_speakers > 0):
        # Only auto-detected clusters get second-guessed — an explicit count is the user's call.
        turns = _merge_noise_speakers(turns)
        detected = len({speaker for _start, _end, speaker in turns})
        if detected > MAX_PLAUSIBLE_SPEAKERS:
            raise RuntimeError(
                f"diarization detected {detected} speakers (max plausible "
                f"{MAX_PLAUSIBLE_SPEAKERS}) — clustering failed"
            )
    return _assign_and_group(words, _compact_speakers(turns))

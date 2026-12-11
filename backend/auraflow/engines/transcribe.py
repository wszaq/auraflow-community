"""Post-hoc plain transcription of a saved recording (no diarization/speaker labels).

Used by ``POST /meetings/{id}/transcribe`` to fill in a transcript for a meeting whose
live transcription is missing or incomplete (e.g. the WS dropped mid-recording, or the
model wasn't downloaded yet). Runs a single whole-file decode — not the live tumbling-window
loop — so it gets the model's own natural segment boundaries in one pass.

Like diarize.py, this always uses a thread-safe engine: whisper on macOS, faster-whisper
elsewhere. Never parakeet/MLX, whose compute is thread-bound to wherever it was loaded.
"""
from __future__ import annotations

import sys


def transcribe_wav(wav_path: str, model_name: str) -> list[dict]:
    """Transcribe a WAV file into ``[{text, start_ms, end_ms}, ...]`` (idx-ordered)."""
    if sys.platform == "darwin":
        import whisper  # lazy: pulls torch

        result = whisper.load_model(model_name).transcribe(wav_path, fp16=False)
        segments = []
        for seg in result.get("segments", []):
            text = (seg.get("text") or "").strip()
            if text:
                segments.append(
                    {"text": text, "start_ms": round(seg["start"] * 1000), "end_ms": round(seg["end"] * 1000)}
                )
        return segments

    from faster_whisper import WhisperModel  # lazy: pulls ctranslate2

    raw_segments, _info = WhisperModel(model_name, device="cpu", compute_type="int8").transcribe(wav_path)
    segments = []
    for seg in raw_segments:
        text = (seg.text or "").strip()
        if text:
            segments.append({"text": text, "start_ms": round(seg.start * 1000), "end_ms": round(seg.end * 1000)})
    return segments

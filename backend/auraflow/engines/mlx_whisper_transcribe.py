"""Post-stop high-quality re-transcription with Whisper large-v3-turbo (MLX / Metal).

macOS only. This is the *batch* counterpart to the live streaming engines: it re-decodes a
finished recording full-file (RTF ~0.10 on Apple Silicon), producing a far cleaner transcript
than the live ``small`` model — the transcript the summary actually builds on.

MLX compute is thread-local and a full-meeting decode runs for tens of seconds to minutes, so
(unlike diarize.py's thread-safe torch pass) this does **not** run in a thread and must not
block the event loop. It runs in a **subprocess**: the parent (a background thread in
``api/retranscribe.py``) only spawns and waits on the child; all MLX work is isolated there,
sidestepping the thread-bound-MLX constraint entirely.

The WAV is read with stdlib ``wave`` (it is always the 16 kHz mono int16 PCM the WS handler
wrote) rather than handed to mlx-whisper as a path, so we don't inherit its ffmpeg dependency.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import wave

import numpy as np

# Catalog coordinates for these weights (engines/models.py mirrors these literals; keep in sync).
ENGINE = "mlx-whisper"
REPO = "mlx-community/whisper-large-v3-turbo"
# backend/auraflow/engines/mlx_whisper_transcribe.py -> backend/ (so `python -m auraflow...` resolves)
_BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read_wav_mono16k(path: str) -> np.ndarray:
    with contextlib.closing(wave.open(path)) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("re-transcription expects a 16 kHz mono int16 WAV")
        raw = f.readframes(f.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_wav(wav_path: str, language: str | None = None) -> list[dict]:
    """Re-transcribe a 16 kHz mono WAV with large-v3-turbo in an isolated subprocess.

    Returns segments shaped for ``db.replace_segments``: ``[{text, start_ms, end_ms}]``.
    Raises ``subprocess.CalledProcessError`` (with the child's stderr) if the child fails.
    """
    cmd = [sys.executable, "-m", "auraflow.engines.mlx_whisper_transcribe", wav_path]
    if language:
        cmd.append(language)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=_BACKEND_ROOT)
    return json.loads(proc.stdout)


def _main() -> None:
    """Child entry point: decode with MLX and print JSON segments to stdout (only)."""
    wav_path = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) > 2 else None
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep stdout pure JSON

    import mlx_whisper  # deferred: imports mlx / Metal

    audio = _read_wav_mono16k(wav_path)
    # mlx-whisper writes to stdout — its progress bar, and (on the auto-detect path, i.e.
    # language=None) a "Detected language: …" line. Our stdout must stay pure JSON because the
    # parent does json.loads on it, so divert the library's stdout to stderr for the decode.
    with contextlib.redirect_stdout(sys.stderr):
        result = mlx_whisper.transcribe(audio, path_or_hf_repo=REPO, language=language, verbose=False)
    segments = [
        {
            "text": (s.get("text") or "").strip(),
            "start_ms": round(float(s["start"]) * 1000),
            "end_ms": round(float(s["end"]) * 1000),
        }
        for s in result.get("segments", [])
        if (s.get("text") or "").strip()
    ]
    print(json.dumps(segments, ensure_ascii=False))


if __name__ == "__main__":
    _main()

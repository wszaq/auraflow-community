"""The re-transcription child must keep its stdout pure JSON.

mlx-whisper prints ``Detected language: …`` to stdout on the auto-detect path (when no
language is pinned) plus a progress bar; ``transcribe_wav`` does ``json.loads`` on the child's
stdout, so any such noise corrupts the parse. This regression fakes ``mlx_whisper`` via
PYTHONPATH — no MLX/Metal needed — and runs the real subprocess to prove stdout stays clean.
"""
import wave
from pathlib import Path

from auraflow.engines import mlx_whisper_transcribe as mlx

# Stand-in for mlx_whisper: reproduces the real library's stdout print on auto-detect.
_FAKE_MLX = '''
def transcribe(audio, path_or_hf_repo=None, language=None, verbose=False):
    if language is None:                       # mlx-whisper prints this to STDOUT here
        print("Detected language: Polish")
    return {"segments": [
        {"text": " Dzien dobry.", "start": 0.0, "end": 1.0},
        {"text": "   ", "start": 1.0, "end": 1.2},   # blank → dropped
        {"text": " Test.", "start": 1.2, "end": 2.0},
    ]}
'''


def _write_wav(p: Path) -> None:
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)  # 1s of 16 kHz mono int16 silence


def test_transcribe_wav_stdout_stays_pure_json_on_auto_detect(tmp_path, monkeypatch) -> None:
    (tmp_path / "mlx_whisper.py").write_text(_FAKE_MLX, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))  # child imports the fake ahead of site-packages
    wav = tmp_path / "clip.wav"
    _write_wav(wav)

    segs = mlx.transcribe_wav(str(wav))  # language=None → auto-detect → library prints to stdout

    assert [s["text"] for s in segs] == ["Dzien dobry.", "Test."]  # detection line + blank dropped
    assert (segs[0]["start_ms"], segs[0]["end_ms"]) == (0, 1000)

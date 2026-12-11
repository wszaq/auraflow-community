"""Smoke test: transcribe an audio file through an STT engine (in-process, no server).

Usage:
    python smoke_test.py path/to/audio.{wav,m4a,mp3,...} --engine whisper|faster-whisper|parakeet [--model base]

Uses ffmpeg to convert the input to 16 kHz mono int16 PCM, then streams it through the
engine in ~50 ms chunks (mimicking the live path) and prints partials + the final transcript.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CHUNK_BYTES = 1600 * 2  # ~50 ms at 16 kHz int16 (1600 samples * 2 bytes)


def load_pcm(path: str) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-i", path, "-ar", "16000", "-ac", "1", "-f", "s16le", "-loglevel", "error", "-"],
        capture_output=True,
        check=True,
    )
    return proc.stdout


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--engine", default="whisper")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    if args.engine == "whisper":
        from auraflow.engines.whisper_engine import WhisperEngine

        engine = WhisperEngine(model_name=args.model or "base")
    elif args.engine == "faster-whisper":
        from auraflow.engines.faster_whisper_engine import FasterWhisperEngine

        engine = FasterWhisperEngine(model_name=args.model or "base")
    elif args.engine == "parakeet":
        from auraflow.engines.parakeet_engine import ParakeetEngine

        engine = ParakeetEngine(model_name=args.model) if args.model else ParakeetEngine()
    else:
        print(f"unknown engine: {args.engine}", file=sys.stderr)
        sys.exit(2)

    pcm = load_pcm(args.audio)
    print(f"loaded {len(pcm)} PCM bytes (~{len(pcm) / 2 / 16000:.1f}s) | engine={args.engine}")

    finals: list[str] = []

    async def on_result(result: dict) -> None:
        text = (result["data"].get("text") or "").strip()
        tag = "FINAL" if not result["is_partial"] else "part "
        print(f"[{tag}] {text}")
        if not result["is_partial"] and text:
            finals.append(text)

    print("loading model...")
    engine.load()
    session = engine.create_session(on_result)
    for i in range(0, len(pcm), CHUNK_BYTES):
        session.add_chunk(pcm[i : i + CHUNK_BYTES])
        await asyncio.sleep(0.01)
    await asyncio.sleep(2.0)  # let the loop drain + stabilize the last segment
    await session.close()

    print("\n=== FINAL TRANSCRIPT ===")
    print(" ".join(finals))


if __name__ == "__main__":
    asyncio.run(main())

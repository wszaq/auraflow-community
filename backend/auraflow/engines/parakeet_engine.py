"""NVIDIA Parakeet streaming STT engine via parakeet-mlx (Apple Silicon / MLX).

Unlike the Whisper engine (which re-transcribes a growing window), parakeet-mlx keeps
incremental state: `add_audio()` appends new samples and `result` exposes the running
transcription as finalized + draft tokens. We map completed sentences to final segments
and the in-progress sentence to a partial, matching the engine-agnostic WS protocol:
    {"is_partial": bool, "data": {"text": str}, "time": float_ms}

Input is 16 kHz mono int16 PCM (same as the Whisper path).
"""
from __future__ import annotations

import asyncio
import logging
import queue
import time

import numpy as np

from .base import ResultCallback, SttEngine, SttSession

logger = logging.getLogger(__name__)

_LOOP_INTERVAL_S = 0.3  # feed ~300 ms of new audio per step


class ParakeetSession(SttSession):
    def __init__(self, model, on_result: ResultCallback) -> None:
        self._model = model
        self._on_result = on_result
        self._queue: "queue.Queue[bytes]" = queue.Queue()
        self._stop = False
        self._stream = None
        self._emitted = 0  # count of sentences already emitted as final
        self._task = asyncio.create_task(self._run())

    def add_chunk(self, pcm: bytes) -> None:
        self._queue.put_nowait(pcm)

    async def close(self) -> None:
        self._stop = True
        await self._task

    def _drain(self) -> list[bytes]:
        out: list[bytes] = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except queue.Empty:
                return out

    def _feed(self, pcm: bytes):
        import mlx.core as mx

        audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
        self._stream.add_audio(mx.array(audio))
        return self._stream.result

    async def _emit(self, result, ms: float, final_all: bool) -> None:
        sentences = [s.text.strip() for s in (getattr(result, "sentences", None) or []) if s.text.strip()]
        if not sentences:
            text = (getattr(result, "text", "") or "").strip()
            if text:
                await self._on_result({"is_partial": not final_all, "data": {"text": text}, "time": ms})
            return
        # Sentences before the last are finalized; the last is still forming (draft).
        cutoff = len(sentences) if final_all else len(sentences) - 1
        for i in range(self._emitted, cutoff):
            await self._on_result({"is_partial": False, "data": {"text": sentences[i]}, "time": ms})
        self._emitted = max(self._emitted, cutoff)
        if not final_all and cutoff < len(sentences):
            await self._on_result({"is_partial": True, "data": {"text": sentences[cutoff]}, "time": ms})

    async def _run(self) -> None:
        # MLX compute streams are thread-local, so all MLX work runs inline on the
        # event-loop thread (where the model was loaded), not in a worker executor.
        # Incremental Parakeet steps run faster than real time, so the brief inline
        # block per ~300 ms cycle is acceptable for a single-user local app.
        try:
            self._stream = self._model.transcribe_stream(context_size=(256, 256))
            self._stream.__enter__()
            try:
                while not self._stop:
                    await asyncio.sleep(_LOOP_INTERVAL_S)
                    chunks = self._drain()
                    if not chunks:
                        continue
                    start = time.monotonic()
                    result = self._feed(b"".join(chunks))
                    await self._emit(result, (time.monotonic() - start) * 1000, final_all=False)

                # flush trailing audio and finalize the last sentence
                chunks = self._drain()
                result = self._feed(b"".join(chunks)) if chunks else self._stream.result
                await self._emit(result, 0.0, final_all=True)
            finally:
                if self._stream is not None:
                    self._stream.__exit__(None, None, None)
        except Exception:  # surface the failure instead of letting the task die silently
            logger.exception("parakeet streaming session failed")
            try:
                await self._on_result(
                    {"is_partial": False, "data": {"text": ""}, "time": 0.0, "error": "transcription engine error"}
                )
            except Exception:
                pass


class ParakeetEngine(SttEngine):
    name = "parakeet"

    def __init__(self, model_name: str = "mlx-community/parakeet-tdt-0.6b-v3") -> None:
        self.model_name = model_name
        self._model = None

    def load(self) -> None:
        if self._model is None:
            from parakeet_mlx import from_pretrained  # deferred: imports mlx

            self._model = from_pretrained(self.model_name)

    def unload(self) -> None:
        self._model = None

    def create_session(self, on_result: ResultCallback) -> ParakeetSession:
        self.load()
        return ParakeetSession(self._model, on_result)

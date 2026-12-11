"""Whisper streaming STT engine.

Adapted from dimastatz/whisper-flow (MIT, (c) Dima Statz): the tumbling-window streaming
loop (``whisperflow/streaming.py``) and the PCM transcriber (``whisperflow/transcriber.py``).

Input is 16 kHz mono int16 PCM. Each cycle re-transcribes the accumulated window and emits a
partial; when the text stops changing for a cycle the segment is finalized and the window resets.
"""
from __future__ import annotations

import asyncio
import logging
import queue
import time

import numpy as np

from .base import ResultCallback, SttEngine, SttSession

logger = logging.getLogger(__name__)

_MAX_STABLE_CYCLES = 1
_LOOP_INTERVAL_S = 0.05
_MAX_WINDOW_S = 30.0  # force-finalize after this much un-stabilized audio (caps re-transcribe cost)


def _transcribe(model, chunks: list[bytes], language: str | None) -> dict:
    """Decode concatenated int16 PCM to float32 [-1, 1) and run Whisper. (whisper-flow)"""
    audio = np.frombuffer(b"".join(chunks), np.int16).astype(np.float32) / 32768.0
    return model.transcribe(
        audio,
        fp16=False,
        language=language,
        temperature=0.1,
        logprob_threshold=-0.5,
    )


def _should_close(curr_text: str, prev_text: str, cycles: int) -> bool:
    return cycles >= _MAX_STABLE_CYCLES and curr_text != "" and curr_text == prev_text


class WhisperSession(SttSession):
    def __init__(self, model, language: str | None, on_result: ResultCallback) -> None:
        self._model = model
        self._language = language
        self._on_result = on_result
        self._queue: "queue.Queue[bytes]" = queue.Queue()
        self._stop = False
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

    async def _emit(self, data: dict, is_partial: bool, ms: float) -> None:
        if (data.get("text") or "").strip():
            await self._on_result({"is_partial": is_partial, "data": data, "time": ms})

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        window: list[bytes] = []
        prev_text = ""
        cycles = 0
        try:
            while not self._stop:
                await asyncio.sleep(_LOOP_INTERVAL_S)
                window.extend(self._drain())
                if not window:
                    continue
                start = time.monotonic()
                data = await loop.run_in_executor(None, _transcribe, self._model, window, self._language)
                ms = (time.monotonic() - start) * 1000
                text = (data.get("text") or "").strip()
                window_s = sum(len(b) for b in window) / 2 / 16000
                if _should_close(text, prev_text, cycles) or window_s >= _MAX_WINDOW_S:
                    await self._emit(data, False, ms)
                    window, prev_text, cycles = [], "", 0
                else:
                    if text == prev_text:
                        cycles += 1
                    else:
                        cycles, prev_text = 0, text
                    await self._emit(data, True, ms)

            # Flush any audio that never stabilized before close as a final segment.
            window.extend(self._drain())
            if window:
                data = await loop.run_in_executor(None, _transcribe, self._model, window, self._language)
                await self._emit(data, False, 0.0)
        except Exception:  # surface the failure instead of letting the task die silently
            logger.exception("whisper streaming session failed")
            try:
                await self._on_result(
                    {"is_partial": False, "data": {"text": ""}, "time": 0.0, "error": "transcription engine error"}
                )
            except Exception:
                pass


class WhisperEngine(SttEngine):
    name = "whisper"
    model_load_is_thread_safe = True  # torch load is thread-safe; large-v3-turbo takes ~80 s

    def __init__(self, model_name: str = "base", language: str | None = None, device: str = "cpu") -> None:
        # language=None lets Whisper auto-detect (multilingual models handle PL/EN/etc.).
        self.model_name = model_name
        self.language = language
        self.device = device
        self._model = None

    def load(self) -> None:
        if self._model is None:
            import whisper  # deferred: importing torch is slow

            self._model = whisper.load_model(self.model_name, device=self.device)

    def unload(self) -> None:
        self._model = None

    def create_session(self, on_result: ResultCallback) -> WhisperSession:
        self.load()
        return WhisperSession(self._model, self.language, on_result)

"""STT engine seam.

An engine produces *sessions*. A session is fed raw **16 kHz mono int16 PCM** chunks and
emits result dicts shaped like whisper-flow's protocol:

    {"is_partial": bool, "data": {"text": str, ...}, "time": float_ms}

This shape is engine-agnostic and is relayed to WS clients verbatim, so Whisper and
Parakeet are interchangeable behind it.
"""
from __future__ import annotations

import abc
from typing import Awaitable, Callable

ResultCallback = Callable[[dict], Awaitable[None]]


class SttSession(abc.ABC):
    """A live transcription session for one stream of audio."""

    @abc.abstractmethod
    def add_chunk(self, pcm: bytes) -> None:
        """Enqueue a chunk of 16 kHz mono int16 PCM (non-blocking)."""

    @abc.abstractmethod
    async def close(self) -> None:
        """Stop the session, flush any trailing audio as a final segment, and await teardown."""


class SttEngine(abc.ABC):
    """A loadable STT engine that mints sessions."""

    name: str

    #: Whether ``load()`` may run in a worker thread. Default False: MLX/parakeet keeps its
    #: model and ops thread-local, so loading it anywhere but the event-loop thread crashes at
    #: compute time (see CLAUDE.md). Torch / CTranslate2 engines set this True, because loading
    #: a multi-GB model on the loop starves every other request — including the WebSocket
    #: handshake a recording client is waiting on.
    model_load_is_thread_safe: bool = False

    def load(self) -> None:
        """Eagerly load the model (idempotent). Default: no-op."""

    def unload(self) -> None:
        """Release the model to free memory. Default: no-op."""

    @abc.abstractmethod
    def create_session(self, on_result: ResultCallback) -> SttSession:
        """Create a new session; results are delivered via the async callback."""

"""Lazy STT engine registry — keeps only the active engine loaded.

Selecting an engine unloads any other previously-loaded engine so two large models are
never resident at once.
"""
from __future__ import annotations

import sys

from ..config import load_settings
from .base import SttEngine
from .faster_whisper_engine import FasterWhisperEngine
from .parakeet_engine import ParakeetEngine
from .whisper_engine import WhisperEngine

_AVAILABLE = ("whisper", "faster-whisper", "parakeet")
_engines: dict[str, SttEngine] = {}


def available() -> list[str]:
    """Engines available on this platform (whisper/torch and parakeet/MLX are macOS-only;
    Windows defaults to faster-whisper instead of bundling torch for no benefit there)."""
    if sys.platform == "darwin":
        return list(_AVAILABLE)
    return [name for name in _AVAILABLE if name not in ("whisper", "parakeet")]


def get_engine(name: str | None) -> SttEngine | None:
    settings = load_settings()
    name = name or settings.default_engine

    if name == "whisper":
        if sys.platform != "darwin":
            return None  # torch isn't bundled on non-macOS; fail cleanly instead of import-erroring
        engine = _engines.get("whisper")
        if engine is None or getattr(engine, "model_name", None) != settings.whisper_model:
            engine = WhisperEngine(model_name=settings.whisper_model)
            _engines["whisper"] = engine
    elif name == "faster-whisper":
        engine = _engines.get("faster-whisper")
        if engine is None or getattr(engine, "model_name", None) != settings.faster_whisper_model:
            engine = FasterWhisperEngine(model_name=settings.faster_whisper_model)
            _engines["faster-whisper"] = engine
    elif name == "parakeet":
        if sys.platform != "darwin":
            return None  # MLX is Apple-only; fail cleanly instead of import-erroring
        engine = _engines.get("parakeet")
        if engine is None or getattr(engine, "model_name", None) != settings.parakeet_model:
            engine = ParakeetEngine(model_name=settings.parakeet_model)
            _engines["parakeet"] = engine
    else:
        return None

    for other_name, other in list(_engines.items()):
        if other_name != name:
            other.unload()
    return engine

"""LLM backend facade — dispatches to Ollama (macOS) or llama-server (Windows) by
``settings.llm_backend``. ``enhance.py``, ``chat.py``, and ``speaker_id.py`` call through this
instead of importing ``ollama_client``/``llamacpp_client`` directly, so macOS and Windows
behavior is selected by one setting without call-site branching.
"""
from __future__ import annotations

from typing import Any

from ..config import Settings, load_settings
from . import llamacpp_client, ollama_client
from .errors import ContextTooLongError, LlmError  # noqa: F401  (re-exported for call sites)


async def _resolve(explicit_host: str | None):
    """Which backend module to call, and which host to call it at.

    For llamacpp, lazily starts the backend-owned llama-server (T2.2) and prefers its actual
    running address over the static ``llamacpp_host`` default.
    """
    settings = load_settings()
    if settings.llm_backend == "llamacpp":
        from . import llama_server  # local import: keeps this out of the macOS/Ollama import path

        await llama_server.ensure_started()
        return llamacpp_client, explicit_host or llama_server.get_host() or settings.llamacpp_host
    return ollama_client, explicit_host


def default_model(settings: Settings) -> str:
    """The model identifier to send with a chat request for the active backend."""
    return settings.llm_model_id if settings.llm_backend == "llamacpp" else settings.ollama_model


async def is_available(host: str | None = None) -> bool:
    backend, resolved_host = await _resolve(host)
    return await backend.is_available(resolved_host)


async def chat(
    messages: list[dict],
    *,
    fmt: Any | None = None,
    model: str | None = None,
    host: str | None = None,
    options: dict | None = None,
    # None = let each backend keep its OWN default (llamacpp derives one from the context
    # window, 300 s at 8192; ollama a fixed 180 s). The facade must not flatten the two: raising
    # the Windows wait for Gemma 4 E4B (105-158 s/call on CPU) must not change macOS/Ollama
    # behaviour, which CLAUDE.md requires to stay identical.
    timeout: float | None = None,
) -> str:
    backend, resolved_host = await _resolve(host)
    extra = {} if timeout is None else {"timeout": timeout}
    try:
        return await backend.chat(messages, fmt=fmt, model=model, host=resolved_host, options=options, **extra)
    except ContextTooLongError:
        # The one failure a user can act on. Keep the type and its token counts so api/agent.py
        # can put the sentence on screen; flattening it to LlmError would lose both.
        raise
    except (ollama_client.OllamaError, llamacpp_client.LlamaCppError) as e:
        raise LlmError(str(e)) from e

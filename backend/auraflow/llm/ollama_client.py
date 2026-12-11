"""Minimal async client for a local Ollama server (Gemma).

Ollama is an external prerequisite (the user runs `ollama serve` + `ollama pull qwen2.5:1.5b`).
All inference stays on-device.
"""
from __future__ import annotations

from typing import Any

import httpx

from ..config import load_settings


class OllamaError(Exception):
    pass


async def is_available(host: str | None = None) -> bool:
    host = host or load_settings().ollama_host
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{host}/api/version")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


async def chat(
    messages: list[dict],
    *,
    fmt: Any | None = None,
    model: str | None = None,
    host: str | None = None,
    options: dict | None = None,
    timeout: float = 180.0,
) -> str:
    settings = load_settings()
    host = host or settings.ollama_host
    model = model or settings.ollama_model
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if fmt is not None:
        payload["format"] = fmt  # JSON schema → structured output
    if options:
        payload["options"] = options
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{host}/api/chat", json=payload)
    except httpx.HTTPError as e:
        raise OllamaError(f"cannot reach Ollama at {host}: {e}") from e
    if r.status_code != 200:
        raise OllamaError(f"ollama returned {r.status_code}: {r.text[:200]}")
    return r.json()["message"]["content"]

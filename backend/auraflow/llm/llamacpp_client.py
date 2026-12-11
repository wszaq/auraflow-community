"""Minimal async client for a local llama-server (llama.cpp), the Windows LLM runtime.

Mirrors ollama_client.py's interface (``chat`` / ``is_available``) so ``llm/client.py`` can
dispatch to either backend transparently. Targets llama-server's OpenAI-compatible
``/v1/chat/completions`` instead of Ollama's ``/api/chat``; ``fmt`` (a raw JSON schema, e.g. from
``prompts.build_summary_schema``) maps to ``response_format={"type": "json_schema", ...}``.
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ..config import MAX_CTX_SIZE, MIN_CTX_SIZE, load_settings
from .errors import ContextTooLongError, LlmError


class LlamaCppError(LlmError):
    pass


# ContextTooLongError lives in llm/errors.py so api/agent.py can recognise it without importing a
# concrete client (CLAUDE.md: call sites go through the facade). Re-exported for this module's
# own callers and tests.
__all__ = ["ContextTooLongError", "LlamaCppError", "chat", "is_available"]


# Fallback only: the body carries n_prompt_tokens / n_ctx as numbers, but two different wordings
# exist ("input (%d tokens) is larger than the max context size (%d tokens)" on the non-splittable
# path, "request (%d tokens) exceeds the available context size (%d tokens)" on the splittable one),
# and AuraFlow ships a pinned llama.cpp that may predate the structured fields.
_EXCEED_RE = re.compile(r"\((\d+) tokens\).{0,40}?\((\d+) tokens\)")

_ADVICE = "Raise the context window in Preferences, or shorten the meeting."
_ADVICE_AT_MAX = "The context window is already at its largest, so shorten the meeting."


def _advice(n_ctx: int | None) -> str:
    return _ADVICE_AT_MAX if n_ctx is not None and n_ctx >= MAX_CTX_SIZE else _ADVICE


def _context_error(body: str) -> ContextTooLongError | None:
    """Build a readable ContextTooLongError from a llama-server 400 body, or None if it is not one."""
    try:
        err = json.loads(body).get("error") or {}
    except (ValueError, AttributeError, TypeError):
        return None
    if not isinstance(err, dict) or err.get("type") != "exceed_context_size_error":
        return None
    n_prompt, n_ctx = err.get("n_prompt_tokens"), err.get("n_ctx")
    if not isinstance(n_prompt, int) or not isinstance(n_ctx, int):
        m = _EXCEED_RE.search(str(err.get("message", "")))
        n_prompt, n_ctx = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    if n_prompt and n_ctx:
        text = (
            f"This meeting is too long for the context window: the prompt needs {n_prompt} tokens "
            f"and the window holds {n_ctx}. {_advice(n_ctx)}"
        )
    else:
        text = f"This meeting is too long for the context window. {_ADVICE}"
    return ContextTooLongError(text, n_prompt=n_prompt, n_ctx=n_ctx)


# Base wait at the 8192 default. The kill-test (docs/plans/features-desktop.md v3) measured
# 25-38 s/call on Qwen and 105-158 s on Gemma at ~1.2K prompt tokens, but never split prompt-eval
# from generation, so the cost of a full window is NOT measured. Scaling linearly with the window
# is the conservative reading: a legitimately slow long-transcript call should not come back as
# "cannot reach llama-server". The server is local, so a long wait costs nothing but patience.
_BASE_TIMEOUT = 300.0
_BASE_CTX = 8192


def _default_timeout(ctx_size: int) -> float:
    return _BASE_TIMEOUT * max(1.0, float(ctx_size) / _BASE_CTX)


def _ctx_size(settings) -> int:
    """The window llama_server actually launched with, clamped the same way."""
    return min(MAX_CTX_SIZE, max(MIN_CTX_SIZE, int(settings.llm_ctx_size)))


# A few tokens of slack: the reported totals need not land exactly on the window.
_LENGTH_SLACK = 16


def _cut_by_the_window(body: dict, ctx: int) -> bool:
    """Did the window cut this answer, or did a caller's own output cap stop it?

    Nothing in AuraFlow sets ``max_tokens``/``n_predict`` today and llama-server generates until
    the context is full, so a "length" finish can only be the window. ``options`` is a passthrough
    dict, though, so a later call site could cap output and would otherwise get a false "raise the
    context window" on screen. When the response reports usage, trust that instead.
    """
    usage = body.get("usage")
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    if not isinstance(total, int):
        return True
    return total >= ctx - _LENGTH_SLACK


async def is_available(host: str | None = None) -> bool:
    host = host or load_settings().llamacpp_host
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{host}/health")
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
    # None: derive from the context window (see _default_timeout). An explicit value wins —
    # classify.meeting_topic passes 60 s for a deliberately windowed prompt.
    timeout: float | None = None,
) -> str:
    settings = load_settings()
    ctx = _ctx_size(settings)
    if timeout is None:
        timeout = _default_timeout(ctx)
    host = host or settings.llamacpp_host
    model = model or settings.llm_model_id
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if fmt is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    if options:
        payload.update(options)  # e.g. {"temperature": 0.3} — OpenAI-style params are top-level
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{host}/v1/chat/completions", json=payload)
    except httpx.HTTPError as e:
        raise LlamaCppError(f"cannot reach llama-server at {host}: {e}") from e
    if r.status_code != 200:
        too_long = _context_error(r.text)
        if too_long is not None:
            raise too_long
        raise LlamaCppError(f"llama-server returned {r.status_code}: {r.text[:200]}")
    body = r.json()
    choice = body["choices"][0]
    if choice.get("finish_reason") == "length" and _cut_by_the_window(body, ctx):
        # The prompt fit but the answer did not: generation stopped at the window, so the JSON is
        # cut. llama.cpp only sends "stop"/"tool_calls" for a real end-of-generation; every other
        # stop reason, context exhaustion included, arrives as "length". Raising here stops a
        # truncated structured answer from reaching enhance.py, where a parse failure degrades to
        # a raw-text summary without telling anyone why.
        raise ContextTooLongError(
            "The summary was cut off: the transcript left no room for the answer inside the "
            f"context window. {_advice(ctx)}",
            n_ctx=ctx,
        )
    return choice["message"]["content"]

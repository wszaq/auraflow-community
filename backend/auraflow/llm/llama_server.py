"""Backend-owned llama-server lifecycle: lazily spawn + supervise the bundled llama-server
binary so Windows summary/chat work without a manually-started external process.

Only relevant when ``settings.llm_backend == "llamacpp"``. Best-effort cleanup — Electron's
process-tree kill (T3.2) is the backstop on Windows if this process doesn't exit cleanly.
"""
from __future__ import annotations

import asyncio
import logging
import os
import socket
import subprocess
import sys

import httpx

from ..config import MAX_CTX_SIZE, MIN_CTX_SIZE, load_settings
from ..engines import models

logger = logging.getLogger(__name__)

_proc: subprocess.Popen | None = None
_host: str | None = None
_model_id: str | None = None  # the llm_model_id the running server was launched with
_ctx_size: int | None = None  # the --ctx-size the running server was launched with


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _binary_path() -> str | None:
    env_path = os.environ.get("AURAFLOW_LLAMA_SERVER")
    if env_path and os.path.isfile(env_path):
        return env_path
    # Dev fallback: the vendored binary under the monorepo's app/resources/llama (T4.2 ships
    # it as an extraResource and sets AURAFLOW_LLAMA_SERVER instead; this only resolves when
    # running from a source checkout, not the packaged exe).
    name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    dev_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "app", "resources", "llama", name))
    return dev_path if os.path.isfile(dev_path) else None


def get_host() -> str | None:
    """Base URL of the currently-running supervised llama-server, or None if not started."""
    return _host


async def ensure_started() -> str | None:
    """Start llama-server if not already running. Returns its base URL, or None if it can't be
    started (binary missing, model not downloaded yet, or a different backend is configured)."""
    global _proc, _host, _model_id, _ctx_size
    settings = load_settings()
    if settings.llm_backend != "llamacpp":
        return None
    ctx_size = min(MAX_CTX_SIZE, max(MIN_CTX_SIZE, int(settings.llm_ctx_size)))
    if _proc is not None and _proc.poll() is None:
        if _model_id == settings.llm_model_id and _ctx_size == ctx_size:
            return _host  # already running the requested model at the requested window
        stop()  # the model or the context window changed — relaunch llama-server

    binary = _binary_path()
    if not binary:
        logger.warning("llama-server binary not found (set AURAFLOW_LLAMA_SERVER)")
        return None
    if not models.is_downloaded("llm", settings.llm_model_id):
        return None  # the summary/chat endpoint surfaces the existing "not ready" signal

    model_path = models.llm_model_path(settings.llm_model_id)
    port = _free_port()
    host = f"http://127.0.0.1:{port}"
    _proc = subprocess.Popen(
        # --parallel 1 is not redundant: the server defaults n_parallel to -1 (auto), and when
        # the KV cache is not unified llama.cpp gives each sequence n_ctx / n_seq_max, so the
        # window a single request may use can be a fraction of --ctx-size. The cost is real and
        # deliberate: api/chat.py calls the LLM directly, outside the jobs.py FIFO, so a question
        # asked during a running summary now waits in llama-server instead of running beside it.
        # A full window for the work that needs one beats two half windows.
        [binary, "--model", model_path, "--port", str(port), "--host", "127.0.0.1",
         "--ctx-size", str(ctx_size), "--parallel", "1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _host = host
    _model_id = settings.llm_model_id
    _ctx_size = ctx_size

    async with httpx.AsyncClient(timeout=2) as client:
        # ~150s at 0.2s/poll. Was ~30s, which was tuned when the only catalog entry was the
        # ~2 GB qwen GGUF; Gemma 4 E4B is 5.15 GB and a cold first load off a slow disk does
        # not finish in 30s. The loop still exits immediately if the process dies, so a real
        # failure is not slowed down by the longer ceiling — only a slow success is allowed.
        for _ in range(750):
            if _proc.poll() is not None:
                logger.error("llama-server exited early (code %s)", _proc.returncode)
                _proc, _host, _model_id, _ctx_size = None, None, None, None
                return None
            try:
                r = await client.get(f"{host}/health")
                if r.status_code == 200:
                    return host
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.2)

    logger.error("llama-server did not become healthy in time")
    stop()
    return None


def stop() -> None:
    """Best-effort terminate. Electron's tree-kill (T3.2) is the backstop on Windows."""
    global _proc, _host, _model_id, _ctx_size
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _proc.kill()
    _proc, _host, _model_id, _ctx_size = None, None, None, None

"""Ollama model management: list installed, pull (with progress), delete.

Ollama is an external daemon (``ollama_host``); models are pulled *through* it, so — unlike
the on-disk STT models in ``engines/models.py`` — this proxies the daemon and degrades
gracefully when it is unreachable (``list_installed`` returns ``None``). At most one pull
runs at a time, mirroring how ``ollama pull`` behaves on the CLI.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass

import httpx

from ..config import DEFAULT_OLLAMA_MODEL, load_settings

logger = logging.getLogger(__name__)

_MiB = 1 << 20

# Curated small chat models that suit summary/chat. Sizes are approximate (the daemon
# reports the exact size once a model is installed).
SUGGESTIONS: tuple[dict, ...] = (
    {"name": DEFAULT_OLLAMA_MODEL, "size_bytes": 941 * _MiB, "note": "Default — Apache-2.0"},
)


@dataclass
class _PullJob:
    name: str
    total: int = 0
    completed: int = 0
    status: str = "pulling"  # pulling | done | error | cancelled
    detail: str = ""
    error: str = ""
    cancel: bool = False


_pull: _PullJob | None = None  # at most one active pull


def _state(job: _PullJob) -> dict:
    progress = min(1.0, job.completed / job.total) if job.total > 0 else 0.0
    return {
        "name": job.name,
        "status": job.status,
        "detail": job.detail,
        "total": job.total,
        "completed": job.completed,
        "progress": progress,
        "error": job.error,
    }


def current_pull() -> dict | None:
    return _state(_pull) if _pull else None


async def list_installed(host: str) -> list[dict] | None:
    """Models installed in the daemon, or ``None`` if Ollama is unreachable."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{host}/api/tags")
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    return [{"name": m["name"], "size_bytes": m.get("size", 0)} for m in r.json().get("models", [])]


def start_pull(name: str) -> dict:
    """Start a pull (rejoins the in-flight one if a pull is already running)."""
    global _pull
    if _pull and _pull.status == "pulling":
        return _state(_pull)
    _pull = _PullJob(name=name)
    asyncio.create_task(_pull_worker(_pull, load_settings().ollama_host))
    return _state(_pull)


def cancel_pull() -> dict:
    if _pull and _pull.status == "pulling":
        _pull.cancel = True
    return current_pull() or {"status": "idle", "name": "", "progress": 0.0}


async def _pull_worker(job: _PullJob, host: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{host}/api/pull", json={"model": job.name, "stream": True}) as r:
                if r.status_code != 200:
                    body = await r.aread()
                    raise RuntimeError(f"ollama {r.status_code}: {body[:200].decode('utf-8', 'replace')}")
                async for line in r.aiter_lines():
                    if job.cancel:
                        job.status = "cancelled"
                        return
                    line = line.strip()
                    if not line:
                        continue
                    msg = json.loads(line)
                    if msg.get("error"):
                        raise RuntimeError(msg["error"])
                    job.detail = msg.get("status", "")
                    # total/completed are per-layer and reset between layers; the detail
                    # text ("pulling <digest>", "verifying", "success") gives the context.
                    if "total" in msg:
                        job.total = msg["total"]
                    if "completed" in msg:
                        job.completed = msg["completed"]
        job.status = "done"
    except Exception as exc:  # surface to the UI instead of dying silently
        logger.exception("ollama pull failed: %s", job.name)
        job.status, job.error = "error", str(exc)


async def delete(name: str, host: str) -> None:
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.request("DELETE", f"{host}/api/delete", json={"model": name})
    if r.status_code not in (200, 404):
        raise RuntimeError(f"ollama delete {r.status_code}: {r.text[:200]}")

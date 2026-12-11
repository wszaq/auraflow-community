"""Ollama model management endpoints: list installed, pull (with progress), delete.

Proxies the external Ollama daemon so the client can manage the summary/chat model the same
way it manages STT models. Degrades gracefully (``reachable: false``) when Ollama is down.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import load_settings
from ..llm import ollama_models

router = APIRouter(tags=["ollama"])


class ModelRequest(BaseModel):
    name: str


@router.get("/ollama/models")
async def list_models() -> dict:
    settings = load_settings()
    installed = await ollama_models.list_installed(settings.ollama_host)
    return {
        "reachable": installed is not None,
        "host": settings.ollama_host,
        "active": settings.ollama_model,
        "installed": installed or [],
        "suggestions": list(ollama_models.SUGGESTIONS),
        "pull": ollama_models.current_pull(),
    }


@router.post("/ollama/pull")
async def pull_model(body: ModelRequest) -> dict:
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="model name required")
    return ollama_models.start_pull(name)


@router.post("/ollama/pull/cancel")
def cancel_pull() -> dict:
    return ollama_models.cancel_pull()


@router.post("/ollama/delete")
async def delete_model(body: ModelRequest) -> dict:
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="model name required")
    try:
        await ollama_models.delete(name, load_settings().ollama_host)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {"deleted": name}

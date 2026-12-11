"""STT model management: catalog, download state, and background downloads.

Lets the client show which models exist, which are on disk, and download a model with a
progress bar before recording — instead of the silent multi-GB load that used to happen
inline on the first Record.
"""
from __future__ import annotations

import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import load_settings
from ..engines import models
from ..engines import registry

router = APIRouter(tags=["models"])


class DownloadRequest(BaseModel):
    engine: str
    model_id: str


def _entry(engine: str, m) -> dict:
    job = models.get_job_state(engine, m.id)
    return {
        "id": m.id,
        "label": m.label,
        "size_bytes": m.size_bytes,
        "note": m.note,
        "downloaded": models.is_downloaded(engine, m.id),
        "downloading": bool(job and job["status"] == "downloading"),
        "progress": job["progress"] if job else 0.0,
        "error": job["error"] if job and job["status"] == "error" else "",
    }


@router.get("/models")
def list_models() -> dict:
    settings = load_settings()
    selected = {
        "whisper": settings.whisper_model,
        "faster-whisper": settings.faster_whisper_model,
        "parakeet": settings.parakeet_model,
    }
    engines = []
    for engine in registry.available():
        rows = [_entry(engine, m) for m in models.list_catalog() if m.engine == engine]
        engines.append({"engine": engine, "selected": selected.get(engine), "models": rows})
    diarization = [_entry("diarization", m) for m in models.list_catalog() if m.engine == "diarization"]
    llm = [_entry("llm", m) for m in models.list_catalog() if m.engine == "llm"]
    # Post-stop re-transcription weights aren't a live registry engine, so surface them as their
    # own group (like diarization/llm) rather than via registry.available(). MLX/Metal-only, so
    # only offer them on macOS — the endpoint is darwin-gated too.
    retranscribe = (
        [_entry("mlx-whisper", m) for m in models.list_catalog() if m.engine == "mlx-whisper"]
        if sys.platform == "darwin"
        else []
    )
    return {
        "engines": engines,
        "default_engine": settings.default_engine,
        "diarization": diarization,
        "llm": llm,
        "retranscribe": retranscribe,
    }


def _required_models(settings) -> list[dict]:
    """The STT + LLM models the active settings need on disk to run fully offline.

    The LLM is only "required" when llm_backend == "llamacpp" (the bundled GGUF served by
    llama-server). On "ollama" the model lives in an external Ollama registry that
    models.is_downloaded() has no visibility into, so it's excluded rather than reported
    as missing.
    """
    engine = settings.default_engine
    stt_model_id = {
        "whisper": settings.whisper_model,
        "faster-whisper": settings.faster_whisper_model,
        "parakeet": settings.parakeet_model,
    }[engine]
    ids = [(engine, stt_model_id)]
    if settings.llm_backend == "llamacpp":
        ids.append(("llm", settings.llm_model_id))
    required = []
    for eng, model_id in ids:
        info = models.get_model(eng, model_id)
        required.append({"engine": eng, "id": model_id, "label": info.label if info else model_id})
    return required


@router.get("/models/offline-ready")
def offline_ready() -> dict:
    settings = load_settings()
    required = _required_models(settings)
    missing = [r for r in required if not models.is_downloaded(r["engine"], r["id"])]
    return {
        "offline_ready": len(missing) == 0,
        "required": required,
        "missing": missing,
    }


@router.post("/models/download")
def download_model(body: DownloadRequest) -> dict:
    try:
        return models.start_download(body.engine, body.model_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown model {body.engine}:{body.model_id}")


@router.post("/models/cancel")
def cancel_model(body: DownloadRequest) -> dict:
    return models.cancel_download(body.engine, body.model_id)


@router.post("/models/delete")
def delete_model(body: DownloadRequest) -> dict:
    try:
        removed = models.delete_model(body.engine, body.model_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown model {body.engine}:{body.model_id}")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"deleted": f"{body.engine}:{body.model_id}", "removed": removed}

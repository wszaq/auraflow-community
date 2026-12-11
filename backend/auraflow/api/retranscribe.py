"""Post-stop macOS re-transcription coordinated with other heavy meeting work."""
from __future__ import annotations

import logging
import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import db
from ..config import load_settings, meeting_audio_path
from ..engines import mlx_whisper_transcribe as mlx
from ..engines import models as model_catalog
from ..jobs import JobConflictError, JobContext, coordinator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/meetings", tags=["retranscribe"])


class RetranscribeRequest(BaseModel):
    language: str | None = None  # None -> auto-detect; "pl"/"en" pins the language


def autostart_ready(meeting_id: int) -> bool:
    """Whether post-stop re-transcription is enabled and all local inputs are ready."""
    if sys.platform != "darwin":
        return False
    if not load_settings().auto_transcribe:
        return False
    if not meeting_audio_path(meeting_id).exists():
        return False
    return model_catalog.is_downloaded(mlx.ENGINE, mlx.REPO)


def _run_retranscription(meeting_id: int, language: str | None, ctx: JobContext) -> None:
    """Run the non-interruptible native pass and commit only a usable, uncancelled result."""
    ctx.check_cancelled()
    segments = mlx.transcribe_wav(str(meeting_audio_path(meeting_id)), language=language)
    ctx.check_cancelled()
    usable = [segment for segment in segments if (segment.get("text") or "").strip()]
    if not usable:
        raise RuntimeError("re-transcription produced no usable transcript")
    ctx.check_cancelled()
    db.replace_segments(meeting_id, usable)


def _retranscribe_error(meeting_id: int, error: BaseException) -> None:
    logger.error(
        "re-transcription failed for meeting %s",
        meeting_id,
        exc_info=(type(error), error, error.__traceback__),
    )
    db.set_retranscribe_status(meeting_id, "error")


def start_retranscribe_job(
    meeting_id: int,
    language: str | None = None,
):
    """Submit a re-transcription and apply the summary setting when it succeeds."""
    resolved_language = language or load_settings().summary_language

    def work(ctx: JobContext) -> None:
        _run_retranscription(meeting_id, resolved_language, ctx)
        from .agent import defer_after_transcription

        defer_after_transcription(ctx)

    return coordinator.submit(
        meeting_id,
        "retranscribe",
        work,
        on_start=lambda: db.set_retranscribe_status(meeting_id, "running"),
        on_complete=lambda: db.set_retranscribe_status(meeting_id, "done"),
        on_cancel=lambda: db.set_retranscribe_status(meeting_id, "none"),
        on_error=lambda error: _retranscribe_error(meeting_id, error),
    )


def autostart_if_enabled(meeting_id: int) -> bool:
    """Quiet post-stop hook; returns true for newly submitted or existing same-kind work."""
    if not autostart_ready(meeting_id):
        return False
    current = coordinator.get(meeting_id)
    if current is not None:
        return current["kind"] == "retranscribe"
    try:
        start_retranscribe_job(meeting_id)
    except JobConflictError:
        return False
    return True


def _raise_busy(error: JobConflictError) -> None:
    raise HTTPException(
        status_code=409,
        detail={
            "error": "meeting processing is already active",
            "code": "meeting_busy",
            "job": error.current,
        },
    ) from None


@router.post("/{meeting_id}/retranscribe")
def retranscribe(meeting_id: int, body: RetranscribeRequest) -> dict:
    if db.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")

    current = coordinator.get(meeting_id)
    if current is not None:
        if current["kind"] == "retranscribe":
            return {"meeting_id": meeting_id, "retranscribe_status": "running"}
        _raise_busy(JobConflictError(current))

    if sys.platform != "darwin":
        raise HTTPException(status_code=409, detail="re-transcription (MLX large-v3-turbo) is macOS-only")
    if not meeting_audio_path(meeting_id).exists():
        raise HTTPException(status_code=409, detail="no recording for this meeting")
    if not model_catalog.is_downloaded(mlx.ENGINE, mlx.REPO):
        raise HTTPException(
            status_code=409,
            detail={
                "error": "the re-transcription model is not downloaded - download it in Settings",
                "code": "model_missing",
            },
        )

    try:
        start_retranscribe_job(meeting_id, body.language)
    except JobConflictError as error:
        _raise_busy(error)
    return {"meeting_id": meeting_id, "retranscribe_status": "running"}

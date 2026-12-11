"""On-demand plain transcription of a saved recording.

The synchronous ``transcribe_saved_wav`` core is shared by the REST endpoint and the Windows
auto-agent. Decoder work is event-deduplicated per meeting, and the live transcript is retained
unless the saved-file pass succeeds with non-empty text.
"""
from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException

from .. import db
from ..config import load_settings, meeting_audio_path
from ..engines import models as model_catalog
from ..engines.transcribe import transcribe_wav
from ..jobs import JobCancelled, JobConflictError, JobContext, coordinator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/meetings", tags=["transcription"])

_jobs: dict[int, threading.Event] = {}
_lock = threading.Lock()


def _transcription_inputs(meeting_id: int) -> tuple[Path, str]:
    """Validate a saved-file pass and return its WAV/model inputs."""
    if db.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    wav = meeting_audio_path(meeting_id)
    if not wav.exists():
        raise HTTPException(status_code=409, detail="no recording for this meeting")

    # Always use a thread-safe engine, independent of the live engine used by the meeting.
    settings = load_settings()
    engine_name = "whisper" if sys.platform == "darwin" else "faster-whisper"
    model_name = settings.whisper_model if sys.platform == "darwin" else settings.faster_whisper_model
    if not model_catalog.is_downloaded(engine_name, model_name):
        raise HTTPException(
            status_code=409,
            detail={
                "error": f"model '{model_name}' is not downloaded - download it in Preferences",
                "code": "model_missing",
            },
        )
    return wav, model_name


def _wait_for_decode(event: threading.Event, job_ctx: JobContext | None) -> None:
    while not event.wait(0.1):
        if job_ctx is not None:
            job_ctx.check_cancelled()


def transcribe_saved_wav(meeting_id: int, job_ctx: JobContext | None = None) -> bool:
    """Synchronously decode a saved WAV, joining any active pass for the same meeting.

    Reservation happens before validation so every owner path - including missing files, missing
    models, decoder failures, and cancellation - releases waiters and permits a clean retry.
    """
    with _lock:
        event = _jobs.get(meeting_id)
        if event is None:
            event = threading.Event()
            _jobs[meeting_id] = event
            owner = True
        else:
            owner = False

    if not owner:
        _wait_for_decode(event, job_ctx)
        if job_ctx is not None:
            job_ctx.check_cancelled()
        meeting = db.get_meeting(meeting_id)
        return meeting is not None and meeting.get("transcribe_status") == "done"

    try:
        db.set_transcribe_status(meeting_id, "running")
        if job_ctx is not None:
            job_ctx.check_cancelled()
        wav, model_name = _transcription_inputs(meeting_id)
        if job_ctx is not None:
            job_ctx.check_cancelled()
        decoded = transcribe_wav(str(wav), model_name)
        if job_ctx is not None:
            job_ctx.check_cancelled()
        usable = [segment for segment in decoded if (segment.get("text") or "").strip()]
        if not usable:
            logger.warning("saved-WAV transcription returned no text for meeting %s", meeting_id)
            db.set_transcribe_status(meeting_id, "error")
            return False
        if job_ctx is not None:
            job_ctx.check_cancelled()
        db.replace_segments(meeting_id, usable)
        db.set_transcribe_status(meeting_id, "done")
        return True
    except JobCancelled:
        db.set_transcribe_status(meeting_id, "none")
        raise
    except HTTPException:
        db.set_transcribe_status(meeting_id, "error")
        raise
    except Exception:
        logger.exception("transcription failed for meeting %s", meeting_id)
        db.set_transcribe_status(meeting_id, "error")
        return False
    finally:
        with _lock:
            event.set()
            if _jobs.get(meeting_id) is event:
                _jobs.pop(meeting_id, None)


def _transcribe_error(meeting_id: int, error: BaseException) -> None:
    logger.error(
        "transcription job failed for meeting %s",
        meeting_id,
        exc_info=(type(error), error, error.__traceback__),
    )
    db.set_transcribe_status(meeting_id, "error")


def _manual_work(meeting_id: int, ctx: JobContext) -> None:
    if not transcribe_saved_wav(meeting_id, ctx):
        raise RuntimeError("saved-WAV transcription produced no usable transcript")
    from .agent import defer_after_transcription

    defer_after_transcription(ctx)


def _raise_busy(error: JobConflictError) -> None:
    raise HTTPException(
        status_code=409,
        detail={
            "error": "meeting processing is already active",
            "code": "meeting_busy",
            "job": error.current,
        },
    ) from None


@router.post("/{meeting_id}/transcribe")
def transcribe(meeting_id: int) -> dict:
    # Existing same-kind work is idempotent even if mutable preflight state has since changed.
    current = coordinator.get(meeting_id)
    if current is not None:
        if current["kind"] == "transcribe":
            return {"meeting_id": meeting_id, "transcribe_status": "running"}
        _raise_busy(JobConflictError(current))

    # Preserve immediate 404/409 download gating and the existing response shape.
    _transcription_inputs(meeting_id)
    try:
        coordinator.submit(
            meeting_id,
            "transcribe",
            lambda ctx: _manual_work(meeting_id, ctx),
            on_start=lambda: db.set_transcribe_status(meeting_id, "running"),
            on_cancel=lambda: db.set_transcribe_status(meeting_id, "none"),
            on_error=lambda error: _transcribe_error(meeting_id, error),
        )
    except JobConflictError as error:
        _raise_busy(error)
    return {"meeting_id": meeting_id, "transcribe_status": "running"}

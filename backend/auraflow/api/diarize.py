"""Speaker diarization endpoints coordinated with other heavy meeting processing."""
from __future__ import annotations

import logging
import sys

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import db
from ..config import load_settings, meeting_audio_path
from ..engines import models as model_catalog
from ..engines.diarize import diarize_wav
from ..jobs import JobConflictError, JobContext, coordinator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/meetings", tags=["diarization"])


class DiarizeRequest(BaseModel):
    num_speakers: int | None = None  # None/0 -> auto-detect


class SpeakerRename(BaseModel):
    old: str
    new: str


def _diarize_error(meeting_id: int, error: BaseException) -> None:
    logger.error(
        "diarization failed for meeting %s",
        meeting_id,
        exc_info=(type(error), error, error.__traceback__),
    )
    db.set_diarization_status(meeting_id, "error")


def _raise_busy(error: JobConflictError) -> None:
    raise HTTPException(
        status_code=409,
        detail={
            "error": "meeting processing is already active",
            "code": "meeting_busy",
            "job": error.current,
        },
    ) from None


@router.post("/{meeting_id}/diarize")
def diarize(meeting_id: int, body: DiarizeRequest) -> dict:
    if db.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")

    current = coordinator.get(meeting_id)
    if current is not None:
        if current["kind"] == "diarize":
            return {"meeting_id": meeting_id, "diarization_status": "running"}
        _raise_busy(JobConflictError(current))

    wav = meeting_audio_path(meeting_id)
    if not wav.exists():
        raise HTTPException(status_code=409, detail="no recording for this meeting")

    # The word-timestamp pass always uses thread-safe Whisper, independent of the live engine.
    settings = load_settings()
    transcribe_engine = "whisper" if sys.platform == "darwin" else "faster-whisper"
    whisper_model = settings.whisper_model if sys.platform == "darwin" else settings.faster_whisper_model
    if not model_catalog.diarization_ready() or not model_catalog.is_downloaded(transcribe_engine, whisper_model):
        raise HTTPException(
            status_code=409,
            detail={
                "error": "diarization models are not downloaded - download them in Settings",
                "code": "model_missing",
            },
        )

    # Remove a present-but-corrupt model before submitting native work.
    corrupt = [mid for mid in ("segmentation", "embedding") if not model_catalog.diarization_model_intact(mid)]
    if corrupt:
        for model_id in corrupt:
            model_catalog.delete_model("diarization", model_id)
        raise HTTPException(
            status_code=409,
            detail={
                "error": "a diarization model was corrupt and has been removed - re-download it in Settings",
                "code": "model_corrupt",
            },
        )

    def work(ctx: JobContext) -> None:
        ctx.check_cancelled()
        segments = diarize_wav(
            str(wav),
            whisper_model=whisper_model,
            segmentation_model=model_catalog.diarization_model_path("segmentation"),
            embedding_model=model_catalog.diarization_model_path("embedding"),
            num_speakers=body.num_speakers,
        )
        ctx.check_cancelled()
        usable = [segment for segment in segments if (segment.get("text") or "").strip()]
        if not usable:
            raise RuntimeError("diarization produced no usable transcript")
        ctx.check_cancelled()
        db.replace_segments(meeting_id, usable)

    try:
        coordinator.submit(
            meeting_id,
            "diarize",
            work,
            on_start=lambda: db.set_diarization_status(meeting_id, "running"),
            on_complete=lambda: db.set_diarization_status(meeting_id, "done"),
            on_cancel=lambda: db.set_diarization_status(meeting_id, "none"),
            on_error=lambda error: _diarize_error(meeting_id, error),
        )
    except JobConflictError as error:
        _raise_busy(error)
    return {"meeting_id": meeting_id, "diarization_status": "running"}


@router.patch("/{meeting_id}/speakers")
def rename_speaker(meeting_id: int, body: SpeakerRename) -> dict:
    if db.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    return {"changed": db.rename_speaker(meeting_id, body.old, body.new)}

"""Meeting + segment CRUD over REST."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import db
from ..config import meeting_audio_path

router = APIRouter(prefix="/meetings", tags=["meetings"])


class MeetingCreate(BaseModel):
    title: str | None = None
    engine: str | None = None


class MeetingUpdate(BaseModel):
    title: str | None = None
    status: str | None = None
    ended_at: str | None = None
    archived: bool | None = None


class SegmentUpdate(BaseModel):
    text: str


@router.post("")
def create_meeting(body: MeetingCreate) -> dict:
    return db.create_meeting(body.title, body.engine)


@router.get("")
def list_meetings() -> list[dict]:
    return db.list_meetings()


@router.get("/{meeting_id}")
def get_meeting(meeting_id: int) -> dict:
    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    meeting["has_audio"] = meeting_audio_path(meeting_id).exists()
    return meeting


@router.get("/{meeting_id}/audio")
def get_meeting_audio(meeting_id: int) -> FileResponse:
    # Serves the saved recording for playback. FileResponse honours the Range header
    # (206 Partial Content), so the <audio> element can seek.
    path = meeting_audio_path(meeting_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="no recording for this meeting")
    return FileResponse(str(path), media_type="audio/wav", filename=f"meeting-{meeting_id}.wav")


@router.patch("/{meeting_id}")
def update_meeting(meeting_id: int, body: MeetingUpdate) -> dict:
    meeting = db.update_meeting(meeting_id, **body.model_dump(exclude_none=True))
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    return meeting


@router.patch("/{meeting_id}/segments/{segment_id}")
def update_segment(meeting_id: int, segment_id: int, body: SegmentUpdate) -> dict:
    # Manual transcript correction (fix a misspelling). Edits one finalized segment's text;
    # a later re-run of diarization replaces all segments and would discard these edits.
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="segment text cannot be empty")
    seg = db.update_segment(meeting_id, segment_id, text)
    if seg is None:
        raise HTTPException(status_code=404, detail="segment not found")
    return seg


@router.delete("/{meeting_id}")
def delete_meeting(meeting_id: int) -> dict:
    if not db.delete_meeting(meeting_id):
        raise HTTPException(status_code=404, detail="meeting not found")
    meeting_audio_path(meeting_id).unlink(missing_ok=True)  # cascade-delete the recording
    return {"deleted": meeting_id}

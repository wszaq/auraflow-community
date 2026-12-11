"""Obsidian export endpoint."""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import db, obsidian
from ..config import load_settings, meeting_audio_path

router = APIRouter(prefix="/meetings", tags=["export"])


class ExportRequest(BaseModel):
    # Which attachment to save. None → the full meeting (transcript + summary, the legacy behavior).
    part: str | None = None  # "transcript" | "summary" | "audio"


def _summary_for(meeting_id: int) -> dict | None:
    row = db.get_summary(meeting_id)
    if not row:
        return None
    return {
        "summary": row["summary"],
        "action_items": json.loads(row["action_items"] or "[]"),
        "speakers": json.loads(row["speakers"] or "[]"),
    }


@router.post("/{meeting_id}/export/obsidian")
def export_obsidian(meeting_id: int, body: ExportRequest | None = None) -> dict:
    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    settings = load_settings()
    if not settings.obsidian_vault_path:
        raise HTTPException(status_code=400, detail="no Obsidian vault path configured (set it in Settings)")

    vault, sub = settings.obsidian_vault_path, settings.obsidian_subfolder
    part = body.part if body else None
    try:
        if part == "transcript":
            paths = [obsidian.export_transcript(meeting, meeting["segments"], vault, sub)]
        elif part == "summary":
            paths = [obsidian.export_summary(meeting, _summary_for(meeting_id), vault, sub)]
        elif part == "audio":
            paths = [obsidian.export_audio(meeting, str(meeting_audio_path(meeting_id)), vault, sub)]
        elif part is None:
            paths = obsidian.export_meeting(meeting, _summary_for(meeting_id), meeting["segments"], vault, sub)
        else:
            raise HTTPException(status_code=400, detail=f"unknown export part: {part}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    exported_at = db.set_obsidian_exported(meeting_id)
    return {"paths": paths, "exported_at": exported_at}

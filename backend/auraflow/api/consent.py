"""Per-meeting RODO consent log endpoints (see ../consent.py for the storage format)."""
from __future__ import annotations

import json

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .. import consent

router = APIRouter(tags=["consent"])


class ConsentRequest(BaseModel):
    meeting_id: int
    acknowledged: bool


@router.post("/consent")
def post_consent(body: ConsentRequest) -> dict:
    return consent.append_consent(body.meeting_id, body.acknowledged)


@router.get("/consent")
def get_consent() -> dict:
    return {"entries": consent.list_consent()}


@router.get("/consent/export")
def export_consent() -> PlainTextResponse:
    entries = consent.list_consent()
    body = "\n".join(json.dumps(e) for e in entries)
    return PlainTextResponse(
        body,
        headers={"Content-Disposition": 'attachment; filename="auraflow-consent-log.jsonl"'},
    )

"""REST surface for process-local meeting processing jobs."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..jobs import JobNotFoundError, coordinator

router = APIRouter(tags=["jobs"])


@router.get("/jobs")
def list_jobs() -> dict:
    return {"jobs": coordinator.list_jobs()}


@router.post("/meetings/{meeting_id}/job/cancel")
def cancel_job(meeting_id: int) -> dict:
    try:
        state = coordinator.cancel(meeting_id)
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail="job not found") from None
    return {"meeting_id": meeting_id, "state": state}

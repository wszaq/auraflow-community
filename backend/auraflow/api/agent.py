"""Platform-aware post-stop auto-agent orchestration.

Both platforms select a template and create the report in one job.
"""
from __future__ import annotations

import asyncio
import logging
import sys

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from . import retranscribe as retranscribe_api
from . import summaries
from . import transcribe as transcribe_api
from .. import db, transcript
from ..config import load_settings
from ..jobs import JobCancelled, JobConflictError, JobContext, PHASES, coordinator
from ..llm import classify
from ..llm import errors as llm_errors

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/meetings", tags=["agent"])


def _select_template_and_title(meeting_id: int, meeting: dict, ctx: JobContext) -> dict:
    """Apply the template setting and name a default meeting when a topic is available."""
    ctx.check_cancelled()
    detection = asyncio.run(classify.resolve_template(
        meeting["segments"], load_settings().meeting_template, include_topic=True,
    ))
    ctx.check_cancelled()
    db.set_agent_detection(meeting_id, detection["template"], detection["confidence"])
    if detection.get("topic"):
        title = classify.build_meeting_title(
            meeting.get("started_at") or "",
            detection.get("topic"),
            detection["template"],
        )
        db.rename_meeting_if_default(meeting_id, title)
    return detection


def _run_windows_pipeline(meeting_id: int, ctx: JobContext) -> None:
    """Run the full Windows pipeline synchronously inside the coordinator worker."""
    ctx.check_cancelled()
    try:
        transcribe_api.transcribe_saved_wav(meeting_id, ctx)
    except JobCancelled:
        raise
    except Exception as error:
        # Missing audio/model is not fatal if live STT already persisted usable text.
        logger.warning("saved-WAV transcription unavailable for meeting %s: %s", meeting_id, error)
    ctx.check_cancelled()

    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None or not transcript.to_text(meeting["segments"]):
        raise RuntimeError("meeting has no usable transcript after saved-WAV transcription")

    _finish_report(meeting_id, meeting, ctx, force_actions=True)


def _finish_report(meeting_id: int, meeting: dict, ctx: JobContext, *, force_actions: bool) -> None:
    ctx.set_phase(PHASES["agent"][1])
    db.set_agent_status(meeting_id, "classifying")
    detection = _select_template_and_title(meeting_id, meeting, ctx)

    ctx.set_phase(PHASES["agent"][2])
    db.set_agent_status(meeting_id, "running")
    ctx.check_cancelled()
    asyncio.run(
        summaries.generate_and_store_summary(
            meeting_id,
            selection=detection,
            force_recommend_actions=force_actions,
            job_ctx=ctx,
        )
    )


def _run_macos_pipeline(meeting_id: int, ctx: JobContext, include_retranscription: bool) -> None:
    if include_retranscription:
        db.set_retranscribe_status(meeting_id, "running")
        try:
            retranscribe_api._run_retranscription(
                meeting_id,
                load_settings().summary_language,
                ctx,
            )
            db.set_retranscribe_status(meeting_id, "done")
        except JobCancelled:
            db.set_retranscribe_status(meeting_id, "none")
            raise
        except Exception as error:
            logger.warning("agent re-transcription failed for meeting %s: %s", meeting_id, error)
            db.set_retranscribe_status(meeting_id, "error")

    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None or not transcript.to_text(meeting["segments"]):
        db.set_agent_status(meeting_id, "none")
        return
    _finish_report(meeting_id, meeting, ctx, force_actions=False)
    db.set_agent_status(meeting_id, "done")


def _agent_error(meeting_id: int, error: BaseException) -> None:
    logger.error(
        "agent pipeline failed for meeting %s",
        meeting_id,
        exc_info=(type(error), error, error.__traceback__),
    )
    # Written before the status, so a client polling for 'error' never sees it without the
    # reason. Only a failure the user can act on gets a sentence on screen; everything else stays
    # generic and lives in the log above, which GET /diagnostics already serves.
    db.set_last_error(meeting_id, llm_errors.user_facing(error))
    db.set_agent_status(meeting_id, "error")


def defer_after_transcription(ctx: JobContext) -> None:
    """Run the same report on fresh text, without decoding the recording again."""
    if not load_settings().auto_summarize:
        return
    mid = ctx.meeting_id

    def work(report_ctx: JobContext) -> None:
        meeting = db.get_meeting_with_segments(mid)
        if meeting is None or not transcript.to_text(meeting["segments"]):
            raise RuntimeError("meeting has no usable transcript")
        _finish_report(mid, meeting, report_ctx, force_actions=sys.platform == "win32")

    ctx.defer(
        "agent", work, phase=PHASES["agent"][1],
        on_complete=lambda: db.set_agent_status(mid, "done"),
        on_cancel=lambda: db.set_agent_status(mid, "none"),
        on_error=lambda error: _agent_error(mid, error),
    )


def autostart_if_enabled(meeting_id: int) -> bool:
    """Submit the platform-specific post-stop agent once when enabled.

    The coordinator owns ordering: macOS folds an eligible re-transcription into this same job
    instead of launching and waiting on a separate same-meeting job.
    """
    if not load_settings().auto_summarize:
        return False
    return _submit_agent(meeting_id)


def _submit_agent(meeting_id: int) -> bool:
    """Submit the platform-specific agent job. Shared by autostart and the explicit retry.

    Deliberately does not consult ``auto_summarize``: the caller decides whether running is wanted.
    Autostart checks the setting, a retry is the user asking directly.
    """
    current = coordinator.get(meeting_id)
    if current is not None:
        return current["kind"] == "agent"

    # Retry re-enters this path, so "ready" is not enough: a re-transcription that already
    # finished must not run again — it would burn minutes of MLX compute and replace_segments
    # would drop every speaker label diarization has written since.
    include_retranscription = (
        sys.platform == "darwin"
        and retranscribe_api.autostart_ready(meeting_id)
        and (db.get_meeting(meeting_id) or {}).get("retranscribe_status") != "done"
    )

    def on_start() -> None:
        if sys.platform == "win32" or include_retranscription:
            db.set_agent_status(meeting_id, "transcribing")
        else:
            db.set_agent_status(meeting_id, "classifying")

    def on_cancel() -> None:
        db.set_agent_status(meeting_id, "none")
        if include_retranscription:
            db.set_retranscribe_status(meeting_id, "none")

    try:
        coordinator.submit(
            meeting_id,
            "agent",
            (
                (lambda ctx: _run_windows_pipeline(meeting_id, ctx))
                if sys.platform == "win32"
                else (lambda ctx: _run_macos_pipeline(meeting_id, ctx, include_retranscription))
            ),
            phase=PHASES["agent"][0] if sys.platform == "win32" or include_retranscription else PHASES["agent"][1],
            on_start=on_start,
            on_complete=(lambda: db.set_agent_status(meeting_id, "done")) if sys.platform == "win32" else None,
            on_cancel=on_cancel,
            on_error=lambda error: _agent_error(meeting_id, error),
        )
    except JobConflictError:
        return False
    return True


def _run_summary(meeting_id: int, template: str):
    """Queue the macOS confirmation-gated report stage as an agent job."""
    def claim() -> None:
        if not db.claim_agent_confirm(meeting_id):
            raise RuntimeError("no meeting-type confirmation pending")

    return coordinator.submit(
        meeting_id,
        "agent",
        lambda ctx: asyncio.run(
            summaries.generate_and_store_summary(
                meeting_id,
                template_override=template,
                job_ctx=ctx,
            )
        ),
        phase=PHASES["agent"][2],
        on_start=claim,
        on_complete=lambda: db.set_agent_status(meeting_id, "done"),
        on_cancel=lambda: db.set_agent_status(meeting_id, "none"),
        on_error=lambda error: _agent_error(meeting_id, error),
    )


class AgentConfirm(BaseModel):
    template: str | None = None


@router.post("/{meeting_id}/agent/confirm")
async def confirm(meeting_id: int, body: AgentConfirm | None = Body(default=None)) -> dict:
    """Confirm or override a pending macOS meeting-type suggestion."""
    meeting = db.get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    if coordinator.get(meeting_id) is not None:
        raise HTTPException(status_code=409, detail="meeting processing is already active")
    if meeting.get("agent_status") != "awaiting_confirm":
        raise HTTPException(status_code=409, detail="no meeting-type confirmation pending")
    chosen = (body.template if body else None) or meeting.get("agent_template") or "general"
    try:
        _run_summary(meeting_id, chosen)
    except JobConflictError:
        raise HTTPException(status_code=409, detail="meeting processing is already active") from None
    return {"meeting_id": meeting_id, "agent_status": "running", "template": chosen}


@router.post("/{meeting_id}/agent/retry")
def retry(meeting_id: int) -> dict:
    """Re-run a failed agent from the top.

    Classification is the step that usually fails (a cold or busy model), and the only recovery
    the UI previously offered was the plain Summarize button — which skips classification, so the
    user silently lost the detected type and the generated title. This re-runs the real pipeline.

    Not gated on ``auto_summarize``: reaching ``error`` means the agent already ran, and the click is
    an explicit request regardless of what the setting says now.
    """
    if db.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    if coordinator.get(meeting_id) is not None:
        raise HTTPException(status_code=409, detail="meeting processing is already active")
    # Clear first: the pipeline's own on_start sets the real phase, and leaving 'error' in place
    # would make a successful retry look like it had failed until the job progressed. The CAS
    # picks one winner — a second retry cannot stamp 'none' over a run the first already started.
    if not db.transition_agent_status(meeting_id, "error", "none"):
        raise HTTPException(status_code=409, detail="no failed agent run to retry")
    if not _submit_agent(meeting_id):
        # Undo only our own clear; if a job moved the status on meanwhile, leave it alone.
        db.transition_agent_status(meeting_id, "none", "error")
        raise HTTPException(status_code=409, detail="meeting processing is already active")
    return {"meeting_id": meeting_id, "agent_status": "none"}


@router.post("/{meeting_id}/agent/cancel")
def cancel(meeting_id: int) -> dict:
    """Dismiss a pending macOS confirmation gate without summarizing."""
    meeting = db.get_meeting(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    if coordinator.get(meeting_id) is not None:
        raise HTTPException(status_code=409, detail="meeting processing is already active")
    db.cancel_agent_confirm(meeting_id)
    return {"meeting_id": meeting_id, "agent_status": db.get_meeting(meeting_id)["agent_status"]}

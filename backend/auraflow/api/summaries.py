"""Meeting summary (enhancement) endpoints."""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from .. import db, obsidian, transcript, webhook
from ..config import load_settings
from ..jobs import JobConflictError, JobContext, coordinator
from ..llm import classify
from ..llm import client as llm_client
from ..llm import enhance
from ..llm import errors as llm_errors

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/meetings", tags=["summary"])


def _llm_unavailable_detail(settings) -> str:
    return (
        "Ollama not reachable - run `ollama serve` and `ollama pull qwen2.5:1.5b`"
        if settings.llm_backend == "ollama"
        else "LLM backend not reachable - the bundled model may still be downloading or loading"
    )


async def _ensure_summarizable(meeting_id: int, job_ctx: JobContext | None = None) -> dict:
    """Validate that a meeting can be summarized, retaining synchronous API preflight errors."""
    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    if not transcript.to_text(meeting["segments"]):
        raise HTTPException(status_code=400, detail="meeting has no transcript yet")
    if job_ctx is not None:
        job_ctx.check_cancelled()
    available = await llm_client.is_available()
    if job_ctx is not None:
        job_ctx.check_cancelled()
    if not available:
        raise HTTPException(status_code=503, detail=_llm_unavailable_detail(load_settings()))
    return meeting


def _shape(row: dict) -> dict:
    return {
        "meeting_id": row["meeting_id"],
        "summary": row["summary"],
        "action_items": json.loads(row["action_items"] or "[]"),
        "speakers": json.loads(row["speakers"] or "[]"),
        "sections": json.loads(row["sections"] or "{}") if row["sections"] else {},
        "model": row["model"],
        "created_at": row["created_at"],
        "template": row.get("template"),
        "template_confidence": row.get("template_confidence"),
        "recommended_actions": json.loads(row["recommended_actions"]) if row.get("recommended_actions") else None,
    }


async def generate_and_store_summary(
    meeting_id: int,
    *,
    template_override: str | None = None,
    selection: dict | None = None,
    force_recommend_actions: bool = False,
    job_ctx: JobContext | None = None,
) -> dict:
    """Generate, validate, persist, and optionally export one grounded summary.

    ``job_ctx`` is supplied by coordinated background work. Native/model calls remain
    non-interruptible, so checkpoints discard the current stage result after each call and before
    every durable or external side effect.
    """
    meeting = await _ensure_summarizable(meeting_id, job_ctx)
    settings = load_settings()
    model = llm_client.default_model(settings)
    if selection is None:
        requested = template_override or settings.meeting_template
        selection = await classify.resolve_template(meeting["segments"], requested, model=model)
    effective_template = selection["template"]
    template_confidence = selection["confidence"]

    if job_ctx is not None:
        job_ctx.check_cancelled()
    result = await enhance.summarize(
        meeting["segments"],
        model=model,
        language=settings.summary_language,
        template=effective_template,
        report_sections=settings.report_sections,
        length=settings.summary_length,
    )
    if job_ctx is not None:
        job_ctx.check_cancelled()

    if settings.recommend_actions or force_recommend_actions:
        if job_ctx is not None:
            job_ctx.check_cancelled()
        actions = await enhance.recommend_actions(
            meeting["segments"], model=model, language=settings.summary_language
        )
        if job_ctx is not None:
            job_ctx.check_cancelled()
    else:
        actions = None

    if job_ctx is not None:
        job_ctx.check_cancelled()
    saved = db.save_summary(
        meeting_id,
        result["summary"],
        json.dumps(result["action_items"]),
        model,
        json.dumps(result["speakers"]),
        json.dumps(result["sections"]),
        template=effective_template,
        template_confidence=template_confidence,
        recommended_actions_json=json.dumps(actions) if actions is not None else None,
    )
    shaped = _shape(saved)

    # Automation hooks are best effort. Cancellation is checked immediately before invoking each
    # one; once a filesystem write or webhook request begins it is intentionally non-interruptible.
    if settings.auto_export and settings.obsidian_vault_path:
        if job_ctx is not None:
            job_ctx.check_cancelled()
        try:
            obsidian.export_meeting(
                meeting,
                {
                    "summary": shaped["summary"],
                    "action_items": shaped["action_items"],
                    "speakers": shaped["speakers"],
                    "recommended_actions": shaped["recommended_actions"],
                },
                meeting["segments"],
                settings.obsidian_vault_path,
                settings.obsidian_subfolder,
            )
            db.set_obsidian_exported(meeting_id)
        except (OSError, ValueError):
            pass
    if settings.webhook_url:
        if job_ctx is not None:
            job_ctx.check_cancelled()
        await webhook.post(
            settings.webhook_url,
            {
                "type": "summary",
                "meeting_id": meeting_id,
                "title": meeting.get("title"),
                "summary": shaped["summary"],
                "action_items": shaped["action_items"],
                "recommended_actions": shaped["recommended_actions"],
            },
        )
    return shaped


def _summary_error(meeting_id: int, error: BaseException) -> None:
    logger.error(
        "summary failed for meeting %s",
        meeting_id,
        exc_info=(type(error), error, error.__traceback__),
    )
    # Same order and allow-list as the agent path: the reason lands before the status, and only
    # a user-actionable one reaches the screen.
    db.set_last_error(meeting_id, llm_errors.user_facing(error))
    db.set_summary_status(meeting_id, "error")


def _launch_summary(meeting_id: int, template: str | None):
    """Submit one detached manual-summary job to the global FIFO coordinator."""
    return coordinator.submit(
        meeting_id,
        "summary",
        lambda ctx: asyncio.run(
            generate_and_store_summary(meeting_id, template_override=template, job_ctx=ctx)
        ),
        on_start=lambda: db.set_summary_status(meeting_id, "running"),
        on_complete=lambda: db.set_summary_status(meeting_id, "done"),
        on_cancel=lambda: db.set_summary_status(meeting_id, "none"),
        on_error=lambda error: _summary_error(meeting_id, error),
    )


def _raise_busy(error: JobConflictError) -> None:
    raise HTTPException(
        status_code=409,
        detail={
            "error": "meeting processing is already active",
            "code": "meeting_busy",
            "job": error.current,
        },
    ) from None


class SummarizeRequest(BaseModel):
    template: str | None = None


@router.post("/{meeting_id}/summary")
async def create_summary(meeting_id: int, body: SummarizeRequest | None = Body(default=None)) -> dict:
    """Validate synchronously, then enqueue summarization and return the compatible response."""
    current = coordinator.get(meeting_id)
    if current is not None:
        if current["kind"] == "summary":
            return {"meeting_id": meeting_id, "summary_status": "running"}
        _raise_busy(JobConflictError(current))
    await _ensure_summarizable(meeting_id)
    try:
        _launch_summary(meeting_id, body.template if body else None)
    except JobConflictError as error:
        _raise_busy(error)
    return {"meeting_id": meeting_id, "summary_status": "running"}


@router.get("/{meeting_id}/summary")
def get_summary(meeting_id: int) -> dict:
    row = db.get_summary(meeting_id)
    if row is None:
        raise HTTPException(status_code=404, detail="no summary yet")
    return _shape(row)


@router.post("/{meeting_id}/classify")
async def classify_meeting_type(meeting_id: int) -> dict:
    """Detect the meeting type for the UI's Auto template preview."""
    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None or not transcript.to_text(meeting["segments"]):
        raise HTTPException(status_code=404, detail="meeting not found")
    return await classify.classify_meeting(meeting["segments"])


class SummaryUpdate(BaseModel):
    summary: str
    action_items: list[str]


@router.patch("/{meeting_id}/summary")
def update_summary(meeting_id: int, body: SummaryUpdate) -> dict:
    # Manual correction deliberately does not re-export or fire the generation webhook.
    items = [s.strip() for s in body.action_items if s.strip()]
    row = db.update_summary(meeting_id, body.summary.strip(), json.dumps(items))
    if row is None:
        raise HTTPException(status_code=404, detail="no summary to edit")
    return _shape(row)

"""Chat-over-transcript endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import db, transcript
from ..config import load_settings
from ..llm import chat as llm_chat
from ..llm import client as llm_client
from ..llm import errors as llm_errors

router = APIRouter(prefix="/meetings", tags=["chat"])


class ChatRequest(BaseModel):
    question: str


@router.get("/{meeting_id}/chat")
def get_chat(meeting_id: int) -> list[dict]:
    if db.get_meeting(meeting_id) is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    return db.list_chat_messages(meeting_id)


@router.post("/{meeting_id}/chat")
async def post_chat(meeting_id: int, body: ChatRequest) -> dict:
    meeting = db.get_meeting_with_segments(meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="meeting not found")
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="empty question")
    settings = load_settings()
    if not await llm_client.is_available():
        detail = (
            "Ollama not reachable — run `ollama serve` and `ollama pull qwen2.5:1.5b`"
            if settings.llm_backend == "ollama"
            else "LLM backend not reachable — the bundled model may still be downloading or loading"
        )
        raise HTTPException(status_code=503, detail=detail)
    transcript_text = transcript.to_text(meeting["segments"])
    history = db.list_chat_messages(meeting_id)
    db.add_chat_message(meeting_id, "user", question)
    # Chat always answers in the language of the question — never pinned to
    # settings.summary_language (that knob is for summaries). Leaving language=None
    # keeps chat_system's "reply in the same language as the question" behaviour.
    try:
        answer = await llm_chat.ask(
            transcript_text, history, question, model=llm_client.default_model(settings)
        )
    except llm_errors.ContextTooLongError as error:
        # Chat sends the whole transcript, so it hits the same wall as the summary. Without this
        # the question is already in the history and FastAPI answers a bare 500.
        raise HTTPException(status_code=413, detail=str(error)) from error
    saved = db.add_chat_message(meeting_id, "assistant", answer)
    return {"question": question, "answer": answer, "created_at": saved["created_at"]}

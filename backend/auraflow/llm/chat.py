"""Chat over a meeting transcript (grounded Q&A)."""
from __future__ import annotations

from . import client, prompts


async def ask(transcript: str, history: list[dict], question: str, *, model: str | None = None, language: str | None = None) -> str:
    messages = [{"role": "system", "content": prompts.chat_system(transcript, language=language)}]
    # include recent turns for continuity (cap to keep the prompt bounded)
    messages.extend({"role": m["role"], "content": m["content"]} for m in history[-20:])
    messages.append({"role": "user", "content": question})
    return (await client.chat(messages, model=model, options={"temperature": 0.3})).strip()

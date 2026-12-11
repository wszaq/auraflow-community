"""Identify speakers from spoken self-introductions and build a grounded roster.

Two stages, mirroring the Android app: ``speaker_cues.find_speaker_cues`` detects candidate
introductions (recall-favouring); each candidate is then resolved by a grammar-constrained LLM call
that returns the nominative name or null. The result is a de-duplicated roster of people who
actually introduced themselves — the authoritative ``speakers`` list, never the model's own guess —
used to ground the summary so action items aren't attributed to invented people.
"""
from __future__ import annotations

import json

from . import client, prompts
from .speaker_cues import find_speaker_cues


async def _resolve_name(sentence: str, candidate: str, *, model: str | None) -> str | None:
    """Ask the LLM for the nominative form of ``candidate``; None if it isn't a real name."""
    try:
        content = await client.chat(
            [
                {"role": "system", "content": prompts.SPEAKER_NAME_SYSTEM},
                {"role": "user", "content": prompts.speaker_name_user(sentence, candidate)},
            ],
            fmt=prompts.SPEAKER_NAME_SCHEMA,
            model=model,
            options={"temperature": 0.0},
        )
        name = json.loads(content).get("name")
    except (client.LlmError, json.JSONDecodeError, AttributeError):
        return None
    name = (name or "").strip() if isinstance(name, str) else None
    return name or None


async def build_roster(segments: list[dict], *, model: str | None = None) -> list[str]:
    """Distinct names of people who introduced themselves, in first-introduced order.

    Fast path: if no segment contains a self-introduction cue, returns ``[]`` without any LLM call.
    """
    roster: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        for cue in find_speaker_cues(text):
            name = await _resolve_name(text, cue.name, model=model)
            if name and name not in roster:
                roster.append(name)
    return roster

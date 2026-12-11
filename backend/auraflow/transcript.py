"""Assemble a meeting transcript as plain text for the LLM / export layers.

When a meeting has been diarized each segment carries a ``speaker``; prefix the line with it
("Adam: …") so summaries can attribute action items and chat can answer "what did X say".
Falls back to bare text for segments without a speaker (a meeting that wasn't diarized).
"""
from __future__ import annotations


def format_line(segment: dict) -> str:
    text = (segment.get("text") or "").strip()
    speaker = segment.get("speaker")
    return f"{speaker}: {text}" if speaker and text else text


def to_text(segments: list[dict]) -> str:
    return "\n".join(format_line(s) for s in segments if (s.get("text") or "").strip()).strip()

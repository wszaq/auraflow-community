"""Roster building + roster-grounded summary (LLM mocked).

No pytest-asyncio in this project, so each coroutine is driven with ``asyncio.run``.
"""
import asyncio
import json

from auraflow.llm import client, enhance, prompts, speaker_id


def _fake_chat(name_for):
    """Return a chat() stub: resolves a candidate name via name_for(); echoes a summary that records
    the grounded system prompt so a test can assert on it."""
    captured = {}

    async def chat(messages, *, fmt=None, model=None, host=None, options=None, timeout=180.0):
        if fmt is prompts.SPEAKER_NAME_SCHEMA:
            candidate = messages[1]["content"].split('Candidate name: "')[1].rstrip('"\n')
            return json.dumps({"name": name_for(candidate)})
        captured["system"] = messages[0]["content"]
        return json.dumps({"key_points": "ok", "action_items": []})

    chat.captured = captured
    return chat


def test_build_roster_resolves_and_dedupes(monkeypatch):
    monkeypatch.setattr(client, "chat", _fake_chat(lambda c: c.split()[0]))
    segments = [
        {"text": "Hi, I'm Adam here."},
        {"text": "Nazywam się Jan Kowalski."},
        {"text": "I'm Adam again."},   # dupe -> dropped
        {"text": "no intro here"},      # no cue -> no LLM call
    ]
    roster = asyncio.run(speaker_id.build_roster(segments, model="x"))
    assert roster == ["Adam", "Jan"]


def test_no_cues_means_no_llm_call(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("should not call the LLM when there are no self-intro cues")

    monkeypatch.setattr(client, "chat", boom)
    assert asyncio.run(speaker_id.build_roster([{"text": "just plain talk"}], model="x")) == []


def test_summarize_grounds_prompt_with_roster(monkeypatch):
    chat = _fake_chat(lambda c: "Adam")
    monkeypatch.setattr(client, "chat", chat)
    result = asyncio.run(enhance.summarize([{"text": "I'm Adam, let's start."}], model="x"))
    assert result["speakers"] == ["Adam"]
    assert "Adam" in chat.captured["system"]
    assert "introduced themselves" in chat.captured["system"]


def test_summarize_empty_roster_forbids_attribution(monkeypatch):
    chat = _fake_chat(lambda c: "Adam")
    monkeypatch.setattr(client, "chat", chat)
    result = asyncio.run(enhance.summarize([{"text": "plain discussion, no intros"}], model="x"))
    assert result["speakers"] == []
    assert "Nobody introduced themselves" in chat.captured["system"]

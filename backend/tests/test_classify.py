"""Verify the offline meeting-type selector and optional model-generated titles."""
import asyncio
from datetime import timedelta, timezone
from itertools import combinations

import pytest

from auraflow.llm import classify, prompts
from tests.meeting_fixtures import LABELED


@pytest.mark.parametrize(("expected", "text"), LABELED)
def test_offline_selector(expected, text, monkeypatch):
    def fail_chat(*args, **kwargs):
        pytest.fail("Template selection called a model")

    monkeypatch.setattr(classify.client, "chat", fail_chat)
    fallback = expected == "universal"
    assert asyncio.run(classify.classify_meeting(text)) == {
        "template": expected, "confidence": 0.0 if fallback else 1.0, "low_confidence": fallback,
    }


def test_every_signal_pair_and_every_mixed_category_uses_one_template():
    cues = []
    specialist_examples = {}
    for category, template in prompts.VAULT_TEMPLATES.items():
        groups = template["signals"]
        if groups:
            specialist_examples[category] = [group[0] for group in groups[:2]]
        for index, group in enumerate(groups):
            for phrase in group:
                assert classify.select_template(phrase) == "universal", phrase
                cues.append((category, index, phrase))
    assert len({phrase for _, _, phrase in cues}) == len(cues)
    for (left, group, phrase), (right, other_group, other_phrase) in combinations(cues, 2):
        text = f"{phrase}. {other_phrase}."
        expected = left if left == right and group != other_group else "universal"
        assert classify.select_template(text) == expected, text
    for first, second in combinations(specialist_examples.values(), 2):
        for mixed in (first + second, first + second[:1], second + first[:1]):
            text = ". ".join(mixed)
            assert classify.select_template(text) == "universal", text


def test_topic_model_only_receives_window_and_cannot_override_template(monkeypatch):
    async def fake_chat(messages, **kwargs):
        assert "architecture" not in messages[1]["content"]
        assert kwargs["fmt"]["required"] == ["topic"]
        return '{"topic":"Payment retry design", "template":"follow-up-email"}'

    monkeypatch.setattr(classify.client, "chat", fake_chat)
    segments = [{"text": "Hello. " * 300}, {"text": "architecture and database schema."}, {"text": "Bye. " * 120}]
    result = asyncio.run(classify.classify_meeting(segments, include_topic=True))
    assert result == {"template": "technical", "confidence": 1.0, "low_confidence": False, "topic": "Payment retry design"}


@pytest.mark.parametrize("reply", ["not json", "[]", '{"topic":"?!"}', classify.client.LlmError("offline")])
def test_topic_failure_preserves_selection(reply, monkeypatch):
    async def fake_chat(*args, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(classify.client, "chat", fake_chat)
    result = asyncio.run(classify.classify_meeting("architecture and database schema", include_topic=True))
    assert result == {"template": "technical", "confidence": 1.0, "low_confidence": False, "topic": None}


def test_topic_normalization_preserves_language_and_removes_unsafe_characters() -> None:
    polish = "Plan wdro\u017cenia nowej platformy"
    assert classify.normalize_topic(polish, "general") == "Plan-wdro\u017cenia-nowej-platformy"
    assert classify.normalize_topic("Q3: Roadmap / Launch? *Now*", "general") == "Q3-Roadmap-Launch-Now"
    assert classify.normalize_topic("one two three four five six seven", "general") == "one-two-three-four-five-six"


def test_topic_normalization_caps_length_and_falls_back_to_type() -> None:
    assert len(classify.normalize_topic("a" * 100, "sales")) == 60
    assert classify.normalize_topic("<>:/\\|?*", "sales") == "Sales"
    assert classify.normalize_topic(None, "standup") == "Standup"


def test_title_date_uses_local_timezone_and_rolls_over() -> None:
    title = classify.build_meeting_title(
        "2026-07-20T23:30:00Z",
        "Q3 Roadmap",
        "general",
        local_tz=timezone(timedelta(hours=2)),
    )
    assert title == "07-21-2026-Q3-Roadmap"

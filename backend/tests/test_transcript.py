"""Speaker-prefixed transcript assembly for summary/chat/export."""
from auraflow.transcript import to_text


def test_prefixes_speaker_when_diarized() -> None:
    segs = [
        {"text": "Hello", "speaker": "Adam"},
        {"text": "Hi there", "speaker": "Speaker 2"},
        {"text": "   ", "speaker": "X"},  # blank dropped
    ]
    assert to_text(segs) == "Adam: Hello\nSpeaker 2: Hi there"


def test_plain_text_when_not_diarized() -> None:
    assert to_text([{"text": "one"}, {"text": "two", "speaker": None}]) == "one\ntwo"

"""Self-introduction cue detection (EN + PL), ported from the Android SpeakerCueTest."""
import pytest

from auraflow.llm.speaker_cues import find_speaker_cues


def _names(text):
    return [c.name for c in find_speaker_cues(text)]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hi, my name is John.", ["John"]),
        ("I'm Adam and I'll lead.", ["Adam"]),
        ("I am Sarah Connor here.", ["Sarah Connor"]),
        ("This is Anne-Marie speaking.", ["Anne-Marie"]),
        # Polish — incl. an inflected (instrumental) form the regex still captures for the LLM.
        ("Nazywam się Jan Kowalski.", ["Jan Kowalski"]),
        ("Mam na imię Anna.", ["Anna"]),
        ("Jestem Łukasz, miło mi.", ["Łukasz"]),
        ("Z tej strony Marek.", ["Marek"]),
    ],
)
def test_detects_intros(text, expected):
    assert _names(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I'm sure we can do it.",   # lowercase follow-on -> not an intro
        "I'm done for today.",
        "Jestem zmęczony dzisiaj.",  # PL "I'm tired"
        "This is great, thanks.",    # no "speaking"
        "my name is not important",  # lowercase -> rejected
    ],
)
def test_ignores_non_intros(text):
    assert _names(text) == []


def test_drops_lowercase_overcapture():
    # The regex greedily grabs trailing words; only the leading capitalized run is kept.
    assert _names("I'm Adam and then we begin") == ["Adam"]


def test_multiple_intros_in_order_deduped_by_overlap():
    assert _names("My name is Alice. I'm Bob.") == ["Alice", "Bob"]

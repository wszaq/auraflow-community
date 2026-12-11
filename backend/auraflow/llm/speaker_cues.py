"""Detect spoken self-introductions ("my name is …", "nazywam się …") in a transcript.

Ported from the Android app's ``SpeakerCues.kt``. The regexes deliberately favour recall — they
capture any name-shaped span after a cue — and leave rejecting non-names (over-captured trailing
words, inflected forms) to the grounded LLM pass in ``speaker_id.py``.

Python's ``re`` has no ``\\p{Lu}`` Unicode-property class (unlike Kotlin), so the "each name word
starts with an uppercase letter" rule the Android regex bakes in is enforced here in code via
``str.isupper`` (which is Unicode-aware: ``"Ł".isupper()`` is true). That same check rejects
"I'm sure" / "jestem zmęczony" — a cue followed only by a lowercase word is not an introduction.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# A name word: a letter, then more letters / apostrophes / hyphens — so "Kowalski", "Anne-Marie",
# "O'Brien" all match. The required-uppercase-initial filtering happens in code (see module docstring).
_NAME_WORD = r"[^\W\d_][\w'’-]*"
# 1–3 consecutive name words (first + optional middle/last).
_NAME = rf"({_NAME_WORD}(?:\s+{_NAME_WORD}){{0,2}})"

# Cue phrase matched case-insensitively via the scoped (?i:…) group; the name group sits outside it.
_CUES: list[tuple[str, re.Pattern]] = [
    # English
    ("my name is", re.compile(rf"(?i:\bmy name is)\s+{_NAME}")),
    ("I'm", re.compile(rf"(?i:\bi(?:['’]m| am))\s+{_NAME}")),
    ("this is … speaking", re.compile(rf"(?i:\bthis is)\s+{_NAME}\s+(?i:speaking)")),
    # Polish
    ("nazywam się", re.compile(rf"(?i:\bnazywam się)\s+{_NAME}")),
    ("mam na imię", re.compile(rf"(?i:\bmam na imię)\s+{_NAME}")),
    ("jestem", re.compile(rf"(?i:\bjestem)\s+{_NAME}")),
    ("tu mówi", re.compile(rf"(?i:\btu mówi)\s+{_NAME}")),
    ("z tej strony", re.compile(rf"(?i:\bz tej strony)\s+{_NAME}")),
]


@dataclass(frozen=True)
class SpeakerCue:
    """One self-introduction hit: the canonical cue phrase, the captured (possibly inflected) name
    span, and where it matched in the text."""

    cue: str
    name: str
    start: int
    end: int


def _leading_capitalized(name: str) -> str:
    """Keep the leading run of capitalized words (≤3), dropping lowercase over-capture.

    Replicates the Android ``\\p{Lu}``-per-word requirement: "Łukasz Nowak and then" → "Łukasz
    Nowak", "sure" → "" (rejected). Returns "" when the first word isn't capitalized."""
    kept: list[str] = []
    for word in name.split():
        if word[:1].isupper():
            kept.append(word)
        else:
            break
    return " ".join(kept[:3])


def find_speaker_cues(text: str) -> list[SpeakerCue]:
    """Return one :class:`SpeakerCue` per self-introduction in ``text``, in order of appearance.
    Overlapping hits keep the first; cues followed only by lowercase words are dropped."""
    hits: list[SpeakerCue] = []
    for label, rx in _CUES:
        for m in rx.finditer(text):
            name = _leading_capitalized(m.group(1).strip())
            if name:
                hits.append(SpeakerCue(label, name, m.start(), m.end()))
    hits.sort(key=lambda h: h.start)

    result: list[SpeakerCue] = []
    last_end = -1
    for hit in hits:
        if hit.start <= last_end:
            continue
        result.append(hit)
        last_end = hit.end
    return result

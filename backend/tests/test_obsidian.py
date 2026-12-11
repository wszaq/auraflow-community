"""Obsidian export: slug cap, name-guard, and the transcript/summary note split."""
from pathlib import Path

import pytest

from auraflow import obsidian


def _meeting(title="Team sync", mid=7):
    return {"id": mid, "title": title, "engine": "whisper", "started_at": "2026-06-23T10:00:00"}


_SEGMENTS = [{"text": "hello", "speaker": "Adam"}, {"text": "world"}, {"text": "  "}]


# --- slug ----------------------------------------------------------------

def test_slug_caps_at_80_chars_and_trims_trailing_dash():
    assert obsidian._slug("a" * 300) == "a" * 80
    capped = obsidian._slug("word " * 40)  # collapses to word-word-...; must not end in a dash
    assert len(capped) <= 80 and not capped.endswith("-")


def test_slug_keeps_unicode_and_falls_back_when_empty():
    assert obsidian._slug("Spotkanie zespołu") == "spotkanie-zespołu"
    assert obsidian._slug("!!!") == "meeting"
    assert obsidian._slug("   ") == "meeting"


# --- name-guard ----------------------------------------------------------

@pytest.mark.parametrize("title", ["Untitled meeting", "", "   ", None])
def test_export_rejects_unnamed_meeting(tmp_path, title):
    with pytest.raises(ValueError, match="Name this meeting"):
        obsidian.export_meeting(_meeting(title=title), None, _SEGMENTS, str(tmp_path))


def test_has_default_title():
    assert obsidian.has_default_title({"title": "Untitled meeting"})
    assert obsidian.has_default_title({"title": "  "})
    assert obsidian.has_default_title({})
    assert not obsidian.has_default_title({"title": "Real name"})


# --- split notes ---------------------------------------------------------

def test_transcript_only_when_no_summary(tmp_path):
    paths = obsidian.export_meeting(_meeting(), None, _SEGMENTS, str(tmp_path), subfolder="")
    assert len(paths) == 1
    body = open(paths[0], encoding="utf-8").read()
    assert paths[0].endswith("2026-06-23-team-sync-7.md")
    assert "## Transcript" in body and "Adam: hello" in body and "world" in body
    assert "## Summary" not in body


def test_summary_written_as_separate_note(tmp_path):
    summary = {"summary": "We shipped.", "action_items": ["Adam ships v2"], "speakers": ["Adam"]}
    paths = obsidian.export_meeting(_meeting(), summary, _SEGMENTS, str(tmp_path), subfolder="")
    assert [Path(p).name for p in paths] == [
        "2026-06-23-team-sync-7.md",
        "2026-06-23-team-sync-7-summary.md",
    ]
    transcript_body = open(paths[0], encoding="utf-8").read()
    summary_body = open(paths[1], encoding="utf-8").read()
    assert "## Transcript" in transcript_body and "## Summary" not in transcript_body
    assert "## Summary" in summary_body and "We shipped." in summary_body
    assert "- [ ] Adam ships v2" in summary_body
    assert "## Speakers" in summary_body and "Adam" in summary_body
    assert "## Transcript" not in summary_body


def test_summary_note_includes_recommended_actions():
    summary = {
        "summary": "We shipped.",
        "action_items": [],
        "speakers": ["Adam"],
        "recommended_actions": {
            "followup_email": "Hi team, great call. Next steps below.",
            "tasks": [
                {"owner": "Adam", "task": "ship v2", "due": "Friday"},
                {"owner": None, "task": "book venue", "due": None},
            ],
            "decisions_to_confirm": ["Adopt the new pricing"],
        },
    }
    body = obsidian.render_summary_note(_meeting(), summary)
    assert "## Recommended actions" in body
    assert "### Follow-up email" in body and "great call" in body
    assert "- [ ] Adam — ship v2 (Friday)" in body
    assert "- [ ] book venue" in body  # owner None → no attribution prefix, no due suffix
    assert "### Decisions to confirm" in body and "- Adopt the new pricing" in body


def test_summary_note_omits_recommended_actions_when_empty():
    summary = {
        "summary": "x",
        "action_items": [],
        "speakers": [],
        "recommended_actions": {"followup_email": "", "tasks": [], "decisions_to_confirm": []},
    }
    assert "## Recommended actions" not in obsidian.render_summary_note(_meeting(), summary)


def test_export_rejects_path_escape(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        obsidian.export_meeting(_meeting(), None, _SEGMENTS, str(tmp_path), subfolder="../evil")


# --- granular per-attachment exports -------------------------------------

def test_export_transcript_writes_only_transcript(tmp_path):
    path = obsidian.export_transcript(_meeting(), _SEGMENTS, str(tmp_path), subfolder="")
    assert path.endswith("2026-06-23-team-sync-7.md")
    body = open(path, encoding="utf-8").read()
    assert "## Transcript" in body and "## Summary" not in body


def test_export_summary_writes_separate_note(tmp_path):
    summary = {"summary": "We shipped.", "action_items": ["Adam ships v2"], "speakers": ["Adam"]}
    path = obsidian.export_summary(_meeting(), summary, str(tmp_path), subfolder="")
    assert path.endswith("2026-06-23-team-sync-7-summary.md")
    body = open(path, encoding="utf-8").read()
    assert "## Summary" in body and "We shipped." in body


def test_export_summary_rejects_empty_summary(tmp_path):
    with pytest.raises(ValueError, match="No summary"):
        obsidian.export_summary(_meeting(), None, str(tmp_path), subfolder="")


def test_export_audio_copies_recording(tmp_path):
    src = tmp_path / "rec.wav"
    src.write_bytes(b"RIFFfake-wav-bytes")
    out = obsidian.export_audio(_meeting(), str(src), str(tmp_path / "vault"), subfolder="")
    assert out.endswith("2026-06-23-team-sync-7.wav")
    assert open(out, "rb").read() == b"RIFFfake-wav-bytes"


def test_export_audio_rejects_missing_recording(tmp_path):
    with pytest.raises(ValueError, match="No recording"):
        obsidian.export_audio(_meeting(), str(tmp_path / "nope.wav"), str(tmp_path), subfolder="")


def test_generated_title_date_is_not_duplicated_across_exports(tmp_path):
    meeting = _meeting(title="06-23-2026-Q3-Roadmap")
    summary = {"summary": "Roadmap agreed.", "action_items": [], "speakers": []}
    audio = tmp_path / "recording.wav"
    audio.write_bytes(b"RIFFfake")

    transcript_path = obsidian.export_transcript(meeting, _SEGMENTS, str(tmp_path), subfolder="")
    summary_path = obsidian.export_summary(meeting, summary, str(tmp_path), subfolder="")
    audio_path = obsidian.export_audio(meeting, str(audio), str(tmp_path), subfolder="")

    assert Path(transcript_path).name == "2026-06-23-q3-roadmap-7.md"
    assert Path(summary_path).name == "2026-06-23-q3-roadmap-7-summary.md"
    assert Path(audio_path).name == "2026-06-23-q3-roadmap-7.wav"


def test_manual_title_that_does_not_match_date_is_unchanged():
    meeting = _meeting(title="07-01-2026 Customer supplied title")
    assert obsidian._stem(meeting) == "2026-06-23-07-01-2026-customer-supplied-title-7"


@pytest.mark.parametrize("export", [
    lambda m, p: obsidian.export_transcript(m, _SEGMENTS, p, subfolder=""),
    lambda m, p: obsidian.export_summary(m, {"summary": "x"}, p, subfolder=""),
])
def test_granular_exports_reject_unnamed_meeting(tmp_path, export):
    with pytest.raises(ValueError, match="Name this meeting"):
        export(_meeting(title="Untitled meeting"), str(tmp_path))

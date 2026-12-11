"""Render a meeting as Obsidian-friendly Markdown notes and write them to a vault folder.

A meeting exports as two linked notes — a transcript note and (when summarized) a summary
note — so each lands cleanly in a vault and the summary can be revised without rewriting the
transcript. Both share the same frontmatter and base filename; the summary note adds a
``-summary`` suffix.
"""
from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import transcript

DEFAULT_TITLE = "Untitled meeting"

# Cap the slug so the longest filename (date + slug + id + "-summary.md") stays well under the
# 255-char limit common filesystems impose; an uncapped title would fail the summary note while
# the transcript note succeeded, leaving a half-exported meeting.
MAX_SLUG_CHARS = 80


def _slug(text: str) -> str:
    s = re.sub(r"[^\w\s-]", "", (text or "").lower()).strip()
    s = re.sub(r"[\s_-]+", "-", s)
    s = s[:MAX_SLUG_CHARS].rstrip("-")
    return s or "meeting"


def has_default_title(meeting: dict) -> bool:
    """A meeting still carrying the placeholder (or a blank) title — not safe to export by name."""
    title = (meeting.get("title") or "").strip()
    return not title or title == DEFAULT_TITLE


def _frontmatter(meeting: dict) -> list[str]:
    title = meeting.get("title") or DEFAULT_TITLE
    date = (meeting.get("started_at") or "")[:10]
    return [
        "---",
        f"title: {title}",
        f"date: {date}",
        f"engine: {meeting.get('engine') or ''}",
        "tags:",
        "  - auraflow",
        "  - meeting",
        "---",
        "",
        f"# {title}",
        "",
    ]


def render_transcript_note(meeting: dict, segments: list[dict]) -> str:
    lines = _frontmatter(meeting)
    lines += ["## Transcript", ""]
    lines += [transcript.format_line(s) for s in segments if (s.get("text") or "").strip()]
    return "\n".join(lines) + "\n"


def render_summary_note(meeting: dict, summary: dict) -> str:
    lines = _frontmatter(meeting)
    speakers = summary.get("speakers") or []
    if speakers:
        lines += ["## Speakers", "", ", ".join(speakers), ""]
    if summary.get("summary"):
        lines += ["## Summary", "", summary["summary"].strip(), ""]
    items = summary.get("action_items") or []
    if items:
        lines += ["## Action items", ""]
        lines += [f"- [ ] {a}" for a in items]
        lines += [""]
    actions = summary.get("recommended_actions") or None
    if actions and (actions.get("followup_email") or actions.get("tasks") or actions.get("decisions_to_confirm")):
        lines += ["## Recommended actions", ""]
        if actions.get("followup_email"):
            lines += ["### Follow-up email", "", actions["followup_email"].strip(), ""]
        tasks = actions.get("tasks") or []
        if tasks:
            lines += ["### Tasks", ""]
            for t in tasks:
                owner = f"{t['owner']} — " if t.get("owner") else ""
                due = f" ({t['due']})" if t.get("due") else ""
                lines.append(f"- [ ] {owner}{(t.get('task') or '').strip()}{due}")
            lines += [""]
        decisions = actions.get("decisions_to_confirm") or []
        if decisions:
            lines += ["### Decisions to confirm", ""]
            lines += [f"- {d}" for d in decisions]
            lines += [""]
    return "\n".join(lines) + "\n"


def _has_summary_content(summary: dict | None) -> bool:
    return bool(summary and (summary.get("summary") or summary.get("action_items") or summary.get("speakers")))


def _resolve_base(vault_path: str, subfolder: str) -> Path:
    """The vault subfolder to write into, created if needed. Rejects a subfolder that escapes the root."""
    root = Path(vault_path).expanduser().resolve()
    base = (root / subfolder).resolve() if subfolder else root
    if not (base == root or base.is_relative_to(root)):
        raise ValueError("Obsidian export path escapes the configured vault folder")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _stem(meeting: dict) -> str:
    """Shared filename stem ``YYYY-MM-DD-<slug>-<id>``. Refuses an unnamed meeting up front so the
    three attachments (``.md``, ``-summary.md``, ``.wav``) never land under "Untitled meeting"."""
    if has_default_title(meeting):
        raise ValueError("Name this meeting before saving to Obsidian.")
    date = (meeting.get("started_at") or "")[:10]
    title = meeting.get("title") or ""
    # AI-generated Windows titles already start MM-DD-YYYY-. The vault stem owns its existing
    # ISO date prefix, so remove only the matching alternate-format prefix to avoid two dates.
    prefixes = set()
    parts = date.split("-")
    if len(parts) == 3:
        prefixes.add(f"{parts[1]}-{parts[2]}-{parts[0]}-")
    try:
        started = datetime.fromisoformat((meeting.get("started_at") or "").replace("Z", "+00:00"))
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        prefixes.add(f"{started.astimezone():%m-%d-%Y}-")
    except ValueError:
        pass
    generated_prefix = next((prefix for prefix in prefixes if title.startswith(prefix)), "")
    if generated_prefix:
        title = title[len(generated_prefix):]
    return f"{date}-{_slug(title)}-{meeting['id']}"


def export_transcript(meeting: dict, segments: list[dict], vault_path: str, subfolder: str = "AuraFlow") -> str:
    """Write just the transcript note. Returns its path."""
    path = _resolve_base(vault_path, subfolder) / f"{_stem(meeting)}.md"
    path.write_text(render_transcript_note(meeting, segments), encoding="utf-8")
    return str(path)


def export_summary(meeting: dict, summary: dict | None, vault_path: str, subfolder: str = "AuraFlow") -> str:
    """Write just the summary note (a separate file). Returns its path."""
    if not _has_summary_content(summary):
        raise ValueError("No summary to save yet — summarize the meeting first.")
    path = _resolve_base(vault_path, subfolder) / f"{_stem(meeting)}-summary.md"
    path.write_text(render_summary_note(meeting, summary), encoding="utf-8")
    return str(path)


def export_audio(meeting: dict, audio_src: str, vault_path: str, subfolder: str = "AuraFlow") -> str:
    """Copy the meeting's recording into the vault as ``<stem>.wav``. Returns its path."""
    src = Path(audio_src)
    if not src.exists():
        raise ValueError("No recording saved for this meeting.")
    path = _resolve_base(vault_path, subfolder) / f"{_stem(meeting)}.wav"
    shutil.copyfile(src, path)
    return str(path)


def export_meeting(
    meeting: dict,
    summary: dict | None,
    segments: list[dict],
    vault_path: str,
    subfolder: str = "AuraFlow",
) -> list[str]:
    """Write the transcript note (and the summary note, if a summary exists) to the vault.

    Returns the paths written. Raises ``ValueError`` if the meeting is still unnamed (so it can't
    pollute the vault with "Untitled meeting" notes) or if the subfolder escapes the vault root.
    """
    written = [export_transcript(meeting, segments, vault_path, subfolder)]
    if _has_summary_content(summary):
        written.append(export_summary(meeting, summary, vault_path, subfolder))
    return written

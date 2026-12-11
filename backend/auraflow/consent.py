"""Per-meeting RODO/GDPR consent log: an append-only JSONL audit trail.

Each recording start writes one line acknowledging that the meeting's audio will be
recorded and processed locally. Existing lines are never rewritten — this is an audit
log, not application state.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import get_data_dir


def log_path() -> Path:
    return get_data_dir() / "consent_log.jsonl"


def append_consent(meeting_id: int, acknowledged: bool) -> dict:
    entry = {
        "meeting_id": meeting_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "acknowledged": acknowledged,
    }
    with log_path().open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def list_consent() -> list[dict]:
    path = log_path()
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # skip corrupt lines defensively — this is an audit log, not app state
    return entries

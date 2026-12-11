"""SQLite storage for AuraFlow.

Stdlib ``sqlite3`` in WAL mode, one short-lived connection per operation. WAL allows
concurrent readers alongside a single writer, which is plenty for a single-user local
app where the only concurrent writer is the live-transcription stream appending segments.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from .config import db_path

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS meetings (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  title       TEXT    NOT NULL DEFAULT 'Untitled meeting',
  engine      TEXT,
  status      TEXT    NOT NULL DEFAULT 'recording',   -- recording | done
  started_at  TEXT    NOT NULL DEFAULT (datetime('now')),
  ended_at    TEXT
);

CREATE TABLE IF NOT EXISTS segments (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  idx         INTEGER NOT NULL,
  text        TEXT    NOT NULL,
  t_ms        INTEGER,
  created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_segments_meeting ON segments(meeting_id, idx);

CREATE TABLE IF NOT EXISTS summaries (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  meeting_id    INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  summary       TEXT,
  action_items  TEXT,                                  -- JSON array
  model         TEXT,
  created_at    TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chat_messages (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  meeting_id  INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  role        TEXT    NOT NULL,                         -- user | assistant
  content     TEXT    NOT NULL,
  created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""


@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Bump when adding a migration step below. The SCHEMA above stays the v0 baseline; new columns
# are added incrementally in _migrate so existing user DBs upgrade in place (CREATE TABLE IF NOT
# EXISTS never alters an existing table). user_version is bumped at the end as a marker, but
# correctness no longer depends on it matching the schema — each add reconciles against the live
# table (see _add_column), so a DB whose columns and user_version have drifted apart still heals.
_SCHEMA_VERSION = 12


def _add_column(c: sqlite3.Connection, table: str, column: str, decl: str) -> None:
    """Add a column only if it is missing.

    ``ALTER TABLE ... ADD COLUMN`` has no ``IF NOT EXISTS`` in SQLite, and under Python
    sqlite3's default isolation DDL commits outside the surrounding transaction — so a
    migration interrupted mid-run (the app quit during startup) can leave a column present
    while ``user_version`` still lags. A later bare re-add then raises ``duplicate column
    name`` and wedges every subsequent boot. Guarding on table_info makes the migration
    reconcile any such divergent state instead of crashing.
    """
    cols = {r[1] for r in c.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        c.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def _migrate(c: sqlite3.Connection) -> None:
    # Applied idempotently on every startup, in historical order.
    # Speaker diarization: per-segment speaker + audio-timeline offsets, and a per-meeting state.
    _add_column(c, "segments", "speaker", "TEXT")
    _add_column(c, "segments", "start_ms", "INTEGER")
    _add_column(c, "segments", "end_ms", "INTEGER")
    _add_column(c, "meetings", "diarization_status", "TEXT NOT NULL DEFAULT 'none'")
    # Roster of people who introduced themselves by name (JSON array), grounding the summary.
    _add_column(c, "summaries", "speakers", "TEXT")
    # Timestamp of the last Obsidian export (UTC); null = never exported.
    _add_column(c, "meetings", "obsidian_exported_at", "TEXT")
    # Archive flag: 0 = active, 1 = archived. Mirrors the Android archive/restore feature.
    _add_column(c, "meetings", "archived", "INTEGER NOT NULL DEFAULT 0")
    # Post-hoc plain transcription (no speakers), polled like diarization_status.
    _add_column(c, "meetings", "transcribe_status", "TEXT NOT NULL DEFAULT 'none'")
    # Post-stop high-quality re-transcription (large-v3-turbo/MLX) state. none|running|done|error.
    _add_column(c, "meetings", "retranscribe_status", "TEXT NOT NULL DEFAULT 'none'")
    # Phase B structured extraction: optional sections beyond summary/action_items, JSON object.
    _add_column(c, "summaries", "sections", "TEXT")
    # Phase A slice 2: the concrete template used, and (only when auto-detected) classifier confidence.
    _add_column(c, "summaries", "template", "TEXT")
    _add_column(c, "summaries", "template_confidence", "REAL")
    # Phase B — grounded recommended_actions (draft email + owner/due tasks + decisions). JSON object.
    _add_column(c, "summaries", "recommended_actions", "TEXT")
    # Phase C — confirm-gated orchestration state + the classifier's held detection.
    # agent_status: none|transcribing|classifying|awaiting_confirm|running|done|error.
    _add_column(c, "meetings", "agent_status", "TEXT NOT NULL DEFAULT 'none'")
    _add_column(c, "meetings", "agent_template", "TEXT")
    _add_column(c, "meetings", "agent_confidence", "REAL")
    # Manual "Summarize" as a background job, polled like transcribe_status. none|running|done|error.
    _add_column(c, "meetings", "summary_status", "TEXT NOT NULL DEFAULT 'none'")
    # The sentence to show when agent_status/summary_status is 'error' — set only for a failure
    # the user can act on (llm/errors.user_facing); null means the screen keeps its generic
    # wording and the detail stays in the log / GET /diagnostics.
    _add_column(c, "meetings", "last_error", "TEXT")
    # AuraFlow no longer uses the historical confirmation gate. Clear stale gates without
    # launching work: old meetings must not be processed merely because the app upgraded.
    c.execute("UPDATE meetings SET agent_status='none' WHERE agent_status='awaiting_confirm'")
    c.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def init_db() -> None:
    with _conn() as c:
        c.executescript(SCHEMA)
        _migrate(c)


def reconcile_interrupted_jobs() -> dict[str, int]:
    """Mark persisted work orphaned by a previous backend process as failed.

    The queue belongs to one process. Startup does not resume old jobs.
    """
    updates = {
        "diarization_status": ("running",),
        "transcribe_status": ("running",),
        "retranscribe_status": ("running",),
        "summary_status": ("running",),
        "agent_status": ("transcribing", "classifying", "running"),
    }
    reconciled: dict[str, int] = {}
    with _conn() as c:
        for column, statuses in updates.items():
            placeholders = ", ".join("?" for _ in statuses)
            cur = c.execute(
                f"UPDATE meetings SET {column}='error' WHERE {column} IN ({placeholders})",
                statuses,
            )
            reconciled[column] = cur.rowcount
    return reconciled


# --- meetings -------------------------------------------------------------

def create_meeting(title: str | None, engine: str | None) -> dict:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO meetings (title, engine) VALUES (?, ?)",
            (title or "Untitled meeting", engine),
        )
        row = c.execute("SELECT * FROM meetings WHERE id=?", (cur.lastrowid,)).fetchone()
        return dict(row)


def list_meetings() -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT m.*, "
            "(SELECT COUNT(*) FROM segments s WHERE s.meeting_id=m.id) AS segment_count, "
            "EXISTS(SELECT 1 FROM summaries su WHERE su.meeting_id=m.id) AS has_summary "
            "FROM meetings m ORDER BY m.started_at DESC"
        ).fetchall()
        meetings = [dict(r) for r in rows]
        for meeting in meetings:
            meeting["has_summary"] = bool(meeting["has_summary"])
        return meetings


def get_meeting(meeting_id: int) -> dict | None:
    with _conn() as c:
        row = c.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        return dict(row) if row else None


def get_meeting_with_segments(meeting_id: int) -> dict | None:
    with _conn() as c:
        m = c.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        if not m:
            return None
        segs = c.execute(
            "SELECT * FROM segments WHERE meeting_id=? ORDER BY idx", (meeting_id,)
        ).fetchall()
        out = dict(m)
        out["segments"] = [dict(s) for s in segs]
        return out


def update_meeting(meeting_id: int, **fields_in) -> dict | None:
    allowed = {"title", "status", "ended_at", "engine", "archived"}
    sets = {k: v for k, v in fields_in.items() if k in allowed and v is not None}
    with _conn() as c:
        if sets:
            cols = ", ".join(f"{k}=?" for k in sets)
            c.execute(
                f"UPDATE meetings SET {cols} WHERE id=?", (*sets.values(), meeting_id)
            )
        row = c.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        return dict(row) if row else None


def rename_meeting_if_default(meeting_id: int, title: str) -> bool:
    """Atomically replace only an unnamed/default title.

    The classifier runs in the background, so a user may rename the meeting while it is working.
    Keeping the placeholder predicate in the UPDATE prevents that concurrent manual edit from
    being overwritten. Returns whether this call performed the rename.
    """
    with _conn() as c:
        cur = c.execute(
            "UPDATE meetings SET title=? WHERE id=? "
            "AND (title IS NULL OR trim(title)='' OR title='Untitled meeting')",
            (title, meeting_id),
        )
        return cur.rowcount == 1


def delete_meeting(meeting_id: int) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
        return cur.rowcount > 0


def set_obsidian_exported(meeting_id: int) -> str:
    """Stamp a meeting as exported to Obsidian now (UTC); returns the stored timestamp."""
    with _conn() as c:
        c.execute(
            "UPDATE meetings SET obsidian_exported_at=datetime('now') WHERE id=?", (meeting_id,)
        )
        row = c.execute(
            "SELECT obsidian_exported_at FROM meetings WHERE id=?", (meeting_id,)
        ).fetchone()
        return row["obsidian_exported_at"] if row else ""


# --- segments -------------------------------------------------------------

def add_segment(
    meeting_id: int,
    idx: int,
    text: str,
    t_ms: int | None = None,
    speaker: str | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> dict:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO segments (meeting_id, idx, text, t_ms, speaker, start_ms, end_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (meeting_id, idx, text, t_ms, speaker, start_ms, end_ms),
        )
        row = c.execute("SELECT * FROM segments WHERE id=?", (cur.lastrowid,)).fetchone()
        return dict(row)


def list_segments(meeting_id: int) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM segments WHERE meeting_id=? ORDER BY idx", (meeting_id,)
        ).fetchall()
        return [dict(r) for r in rows]


def replace_segments(meeting_id: int, segments: list[dict]) -> None:
    """Swap a meeting's segments for a diarized set (re-indexed from 0). Each dict carries
    ``text`` and optionally ``speaker``/``start_ms``/``end_ms``/``t_ms``."""
    with _conn() as c:
        c.execute("DELETE FROM segments WHERE meeting_id=?", (meeting_id,))
        c.executemany(
            "INSERT INTO segments (meeting_id, idx, text, t_ms, speaker, start_ms, end_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (meeting_id, i, s["text"], s.get("t_ms"), s.get("speaker"), s.get("start_ms"), s.get("end_ms"))
                for i, s in enumerate(segments)
            ],
        )


def set_diarization_status(meeting_id: int, status: str) -> None:
    with _conn() as c:
        c.execute("UPDATE meetings SET diarization_status=? WHERE id=?", (status, meeting_id))


def set_transcribe_status(meeting_id: int, status: str) -> None:
    with _conn() as c:
        c.execute("UPDATE meetings SET transcribe_status=? WHERE id=?", (status, meeting_id))


def set_retranscribe_status(meeting_id: int, status: str) -> None:
    with _conn() as c:
        c.execute("UPDATE meetings SET retranscribe_status=? WHERE id=?", (status, meeting_id))


# last_error only means anything while a status is 'error'. Clearing it on every other status
# write is one rule in one place, so no start/complete/cancel path can forget and leave a meeting
# showing why some earlier attempt failed.
def set_summary_status(meeting_id: int, status: str) -> None:
    with _conn() as c:
        if status == "error":
            c.execute("UPDATE meetings SET summary_status=? WHERE id=?", (status, meeting_id))
        else:
            c.execute(
                "UPDATE meetings SET summary_status=?, last_error=NULL WHERE id=?",
                (status, meeting_id),
            )


def set_agent_status(meeting_id: int, status: str) -> None:
    with _conn() as c:
        if status == "error":
            c.execute("UPDATE meetings SET agent_status=? WHERE id=?", (status, meeting_id))
        else:
            c.execute(
                "UPDATE meetings SET agent_status=?, last_error=NULL WHERE id=?",
                (status, meeting_id),
            )


def set_last_error(meeting_id: int, message: str | None) -> None:
    """Store the sentence to show for a failed run, or None to clear it.

    Cleared whenever a run starts, so a meeting never shows the reason an earlier attempt failed.
    """
    with _conn() as c:
        c.execute("UPDATE meetings SET last_error=? WHERE id=?", (message, meeting_id))


def set_agent_detection(meeting_id: int, template: str, confidence: float | None) -> None:
    with _conn() as c:
        c.execute(
            "UPDATE meetings SET agent_template=?, agent_confidence=? WHERE id=?",
            (template, confidence, meeting_id),
        )


def transition_agent_status(meeting_id: int, expected: str, new: str) -> bool:
    """Atomically move agent_status ``expected`` -> ``new``. Returns True for the single caller
    that wins the transition; False if the status was anything else. Every user-driven agent
    transition (confirm, dismiss, retry) goes through this CAS so a racing duplicate — a
    double-click, a second window, a direct POST — cannot stamp a stale status over live work.
    No separate in-memory lock needed."""
    with _conn() as c:
        cur = c.execute(
            "UPDATE meetings SET agent_status=? WHERE id=? AND agent_status=?",
            (new, meeting_id, expected),
        )
        return cur.rowcount == 1


def claim_agent_confirm(meeting_id: int) -> bool:
    """awaiting_confirm -> running: the confirm dedupe (see transition_agent_status)."""
    return transition_agent_status(meeting_id, "awaiting_confirm", "running")


def cancel_agent_confirm(meeting_id: int) -> bool:
    """awaiting_confirm -> none: the confirm-gate dismiss. False when no gate was pending, so a
    cancel racing a winning confirm can't reset a running/done meeting back to none."""
    return transition_agent_status(meeting_id, "awaiting_confirm", "none")


def rename_speaker(meeting_id: int, old_label: str, new_label: str) -> int:
    """Rename a speaker across one meeting's segments. Returns the number of rows changed."""
    with _conn() as c:
        cur = c.execute(
            "UPDATE segments SET speaker=? WHERE meeting_id=? AND speaker=?",
            (new_label, meeting_id, old_label),
        )
        return cur.rowcount


def update_segment(meeting_id: int, segment_id: int, text: str) -> dict | None:
    """Edit one segment's text in place (manual transcript correction). Scoped to the
    meeting so a segment id from another meeting can't be reached. Returns the updated row,
    or None if no such segment exists for this meeting."""
    with _conn() as c:
        cur = c.execute(
            "UPDATE segments SET text=? WHERE id=? AND meeting_id=?",
            (text, segment_id, meeting_id),
        )
        if cur.rowcount == 0:
            return None
        row = c.execute("SELECT * FROM segments WHERE id=?", (segment_id,)).fetchone()
        return dict(row)


# --- summaries (one current summary per meeting) -------------------------

def save_summary(
    meeting_id: int,
    summary: str,
    action_items_json: str,
    model: str,
    speakers_json: str = "[]",
    sections_json: str = "{}",
    template: str | None = None,
    template_confidence: float | None = None,
    recommended_actions_json: str | None = None,
) -> dict:
    with _conn() as c:
        c.execute("DELETE FROM summaries WHERE meeting_id=?", (meeting_id,))
        cur = c.execute(
            "INSERT INTO summaries (meeting_id, summary, action_items, model, speakers, sections, "
            "template, template_confidence, recommended_actions) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (meeting_id, summary, action_items_json, model, speakers_json, sections_json,
             template, template_confidence, recommended_actions_json),
        )
        row = c.execute("SELECT * FROM summaries WHERE id=?", (cur.lastrowid,)).fetchone()
        return dict(row)


def get_summary(meeting_id: int) -> dict | None:
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM summaries WHERE meeting_id=? ORDER BY id DESC LIMIT 1", (meeting_id,)
        ).fetchone()
        return dict(row) if row else None


def update_summary(meeting_id: int, summary: str, action_items_json: str) -> dict | None:
    """Edit an existing summary's text + action items in place (manual correction), leaving
    model/speakers/created_at untouched. Returns the updated row, or None if the meeting has
    no summary yet."""
    with _conn() as c:
        cur = c.execute(
            "UPDATE summaries SET summary=?, action_items=? WHERE meeting_id=?",
            (summary, action_items_json, meeting_id),
        )
        if cur.rowcount == 0:
            return None
        row = c.execute(
            "SELECT * FROM summaries WHERE meeting_id=? ORDER BY id DESC LIMIT 1", (meeting_id,)
        ).fetchone()
        return dict(row)


# --- chat messages -------------------------------------------------------

def add_chat_message(meeting_id: int, role: str, content: str) -> dict:
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO chat_messages (meeting_id, role, content) VALUES (?, ?, ?)",
            (meeting_id, role, content),
        )
        row = c.execute("SELECT * FROM chat_messages WHERE id=?", (cur.lastrowid,)).fetchone()
        return dict(row)


def list_chat_messages(meeting_id: int) -> list[dict]:
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM chat_messages WHERE meeting_id=? ORDER BY id", (meeting_id,)
        ).fetchall()
        return [dict(r) for r in rows]

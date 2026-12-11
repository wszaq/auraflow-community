import sqlite3

from auraflow import db


def setup_module() -> None:
    db.init_db()


def test_meeting_crud() -> None:
    m = db.create_meeting("Test", "whisper")
    assert m["id"] and m["status"] == "recording" and m["engine"] == "whisper"

    got = db.get_meeting_with_segments(m["id"])
    assert got is not None and got["segments"] == []

    upd = db.update_meeting(m["id"], title="Renamed", status="done")
    assert upd["title"] == "Renamed" and upd["status"] == "done"

    assert any(x["id"] == m["id"] for x in db.list_meetings())
    assert db.delete_meeting(m["id"]) is True
    assert db.get_meeting(m["id"]) is None


def test_obsidian_export_timestamp() -> None:
    m = db.create_meeting("Export me", "whisper")
    assert db.get_meeting(m["id"])["obsidian_exported_at"] is None  # never exported
    ts = db.set_obsidian_exported(m["id"])
    assert ts and db.get_meeting(m["id"])["obsidian_exported_at"] == ts
    db.delete_meeting(m["id"])


def test_rename_meeting_if_default_preserves_concurrent_manual_title() -> None:
    unnamed = db.create_meeting(None, "whisper")
    assert db.rename_meeting_if_default(unnamed["id"], "07-20-2026-Q3-Roadmap") is True
    assert db.get_meeting(unnamed["id"])["title"] == "07-20-2026-Q3-Roadmap"

    manual = db.create_meeting("My hand-written title", "whisper")
    assert db.rename_meeting_if_default(manual["id"], "07-20-2026-Sales-Review") is False
    assert db.get_meeting(manual["id"])["title"] == "My hand-written title"
    db.delete_meeting(unnamed["id"])
    db.delete_meeting(manual["id"])


def test_archive_flag() -> None:
    m = db.create_meeting("Archive test", "whisper")
    assert db.get_meeting(m["id"])["archived"] == 0  # default: not archived

    upd = db.update_meeting(m["id"], archived=True)
    assert upd["archived"] == 1

    upd = db.update_meeting(m["id"], archived=False)
    assert upd["archived"] == 0

    db.delete_meeting(m["id"])


def test_segments_summary_chat() -> None:
    m = db.create_meeting("S", "parakeet")
    db.add_segment(m["id"], 0, "hello", 10)
    db.add_segment(m["id"], 1, "world", 20)
    assert [s["text"] for s in db.list_segments(m["id"])] == ["hello", "world"]

    db.save_summary(m["id"], "the summary", '["do x"]', "gemma3:4b")
    row = db.get_summary(m["id"])
    assert row["summary"] == "the summary" and row["model"] == "gemma3:4b"

    db.add_chat_message(m["id"], "user", "q?")
    db.add_chat_message(m["id"], "assistant", "a.")
    msgs = db.list_chat_messages(m["id"])
    assert [x["role"] for x in msgs] == ["user", "assistant"]

    # cascade delete clears children
    db.delete_meeting(m["id"])
    assert db.list_segments(m["id"]) == [] and db.get_summary(m["id"]) is None


def test_migrate_reconciles_divergent_db() -> None:
    # Repro of a real wedge: a DB whose user_version lags the columns actually present
    # (a startup migration was interrupted after DDL had already committed). Here the v10
    # agent_* columns exist, but user_version is 9 and transcribe_status (v5) /
    # summary_status (v11) are missing. The old version-guarded ladder skipped the <10
    # blocks, jumped to the v10 block and crashed re-adding agent_status. _migrate must now
    # reconcile the schema instead of raising "duplicate column name".
    c = sqlite3.connect(":memory:")
    c.executescript(db.SCHEMA)
    c.execute("ALTER TABLE meetings ADD COLUMN agent_status TEXT NOT NULL DEFAULT 'none'")
    c.execute("ALTER TABLE meetings ADD COLUMN agent_template TEXT")
    c.execute("ALTER TABLE meetings ADD COLUMN agent_confidence REAL")
    c.execute("PRAGMA user_version = 9")

    db._migrate(c)  # must not raise

    mcols = {r[1] for r in c.execute("PRAGMA table_info(meetings)").fetchall()}
    assert {"transcribe_status", "summary_status", "agent_status"} <= mcols
    scols = {r[1] for r in c.execute("PRAGMA table_info(summaries)").fetchall()}
    assert {"speakers", "sections", "template", "recommended_actions"} <= scols
    assert c.execute("PRAGMA user_version").fetchone()[0] == db._SCHEMA_VERSION
    c.close()


def test_migrate_is_idempotent() -> None:
    # Running the migration twice on an already-current DB is a no-op, not a crash.
    c = sqlite3.connect(":memory:")
    c.executescript(db.SCHEMA)
    db._migrate(c)
    db._migrate(c)
    assert c.execute("PRAGMA user_version").fetchone()[0] == db._SCHEMA_VERSION
    c.close()

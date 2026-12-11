"""Schema/config migrations + diarization DB helpers."""
import json
import sqlite3

import pytest

from auraflow import db
from auraflow.config import Settings, db_path, load_settings, save_settings

# The original v0 schema, before diarization columns existed.
_OLD_SCHEMA = """
CREATE TABLE meetings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, engine TEXT,
  status TEXT, started_at TEXT, ended_at TEXT
);
CREATE TABLE segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT, meeting_id INTEGER, idx INTEGER,
  text TEXT, t_ms INTEGER, created_at TEXT
);
"""


def test_migration_upgrades_old_db_in_place(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    p = db_path()
    conn = sqlite3.connect(p)
    conn.executescript(_OLD_SCHEMA)
    conn.execute("INSERT INTO meetings (id,title,engine,status,started_at) VALUES (1,'Old','whisper','done','2026-01-01')")
    conn.execute("INSERT INTO segments (meeting_id,idx,text,t_ms) VALUES (1,0,'hello',5)")
    conn.commit()
    conn.close()
    assert sqlite3.connect(p).execute("PRAGMA user_version").fetchone()[0] == 0

    db.init_db()  # must migrate v0 -> latest in place

    conn = sqlite3.connect(p)
    conn.row_factory = sqlite3.Row
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 12
    seg_cols = {r[1] for r in conn.execute("PRAGMA table_info(segments)")}
    assert {"speaker", "start_ms", "end_ms"} <= seg_cols
    m_cols = {r[1] for r in conn.execute("PRAGMA table_info(meetings)")}
    assert {
        "diarization_status", "obsidian_exported_at", "archived", "transcribe_status",
        "retranscribe_status", "agent_status", "agent_template", "agent_confidence",
        "summary_status", "last_error",
    } <= m_cols
    sum_cols = {r[1] for r in conn.execute("PRAGMA table_info(summaries)")}
    assert {"speakers", "sections", "template", "template_confidence", "recommended_actions"} <= sum_cols
    # existing rows preserved; new columns take their defaults
    seg = conn.execute("SELECT * FROM segments WHERE meeting_id=1").fetchone()
    assert seg["text"] == "hello" and seg["speaker"] is None
    m = conn.execute("SELECT * FROM meetings WHERE id=1").fetchone()
    assert m["diarization_status"] == "none" and m["archived"] == 0 and m["transcribe_status"] == "none"
    assert m["retranscribe_status"] == "none" and m["agent_status"] == "none"
    assert m["summary_status"] == "none"
    assert m["last_error"] is None  # no run has failed yet
    conn.close()

    db.init_db()  # idempotent — re-running must not fail
    assert sqlite3.connect(p).execute("PRAGMA user_version").fetchone()[0] == 12


def test_summary_language_config(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    cfg = load_settings()
    assert cfg.summary_language is None  # default: auto

    cfg.summary_language = "pl"
    save_settings(cfg)
    assert load_settings().summary_language == "pl"

    cfg.summary_language = "en"
    save_settings(cfg)
    assert load_settings().summary_language == "en"

    cfg.summary_language = None
    save_settings(cfg)
    assert load_settings().summary_language is None


def test_windows_new_install_defaults_auto_summarize_on(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("auraflow.config.sys.platform", "win32")

    assert load_settings().auto_summarize is True
    assert not (tmp_path / "config.json").exists()


def test_windows_old_enabled_setting_migrates_then_opt_out_persists(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("auraflow.config.sys.platform", "win32")
    (tmp_path / "config.json").write_text(json.dumps({"auto_agent": True}))

    migrated = load_settings()
    assert migrated.auto_summarize is True

    migrated.auto_summarize = False
    save_settings(migrated)
    assert load_settings().auto_summarize is False


def test_macos_defaults_off_and_preserves_old_disabled_switch(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("auraflow.config.sys.platform", "darwin")
    assert load_settings().auto_summarize is False

    (tmp_path / "config.json").write_text(json.dumps({"auto_agent": False}))
    assert load_settings().auto_summarize is False
    assert "_config_version" not in json.loads((tmp_path / "config.json").read_text())


@pytest.mark.parametrize("raw", ["not json", "[]"])
def test_windows_invalid_config_returns_defaults_without_rewriting(monkeypatch, tmp_path, raw) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("auraflow.config.sys.platform", "win32")
    path = tmp_path / "config.json"
    path.write_text(raw)

    assert load_settings().auto_summarize is True
    assert path.read_text() == raw


def test_windows_unreadable_config_returns_defaults_without_writing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("auraflow.config.sys.platform", "win32")
    path = tmp_path / "config.json"
    path.write_text("{}")

    def fail_read(*_args, **_kwargs):
        raise OSError("unreadable")

    def reject_write(*_args, **_kwargs):
        raise AssertionError("load_settings must not rewrite an unreadable config")

    monkeypatch.setattr("auraflow.config.Path.read_text", fail_read)
    monkeypatch.setattr("auraflow.config.Path.write_text", reject_write)

    assert load_settings().auto_summarize is True


def test_migration_reads_old_settings_on_read_only_storage(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("auraflow.config.sys.platform", "win32")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"auto_agent": False, "summary_language": "pl"}))

    def fail_write(*_args, **_kwargs):
        raise OSError("read-only")

    monkeypatch.setattr("auraflow.config.Path.write_text", fail_write)

    loaded = load_settings()
    assert loaded.auto_summarize is False
    assert loaded.summary_language == "pl"


def test_load_settings_keeps_restored_gemma_llm_model(monkeypatch, tmp_path) -> None:
    # gemma-4-e4b-it-qat-q4_0 is back in the catalog (restored 2026-12-09), so the migration that
    # used to rewrite it to qwen is gone: a config naming it must be preserved, on load and on save.
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"llm_model_id": "gemma-4-e4b-it-qat-q4_0"}))

    settings = load_settings()
    assert settings.llm_model_id == "gemma-4-e4b-it-qat-q4_0"

    save_settings(settings)
    assert json.loads(path.read_text())["llm_model_id"] == "gemma-4-e4b-it-qat-q4_0"


def test_load_settings_leaves_other_llm_model_ids_unchanged(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"llm_model_id": "qwen2.5-1.5b-instruct-q4_k_m"}))
    assert load_settings().llm_model_id == "qwen2.5-1.5b-instruct-q4_k_m"


def test_explicit_save_failure_propagates(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))

    def fail_write(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("auraflow.config.Path.write_text", fail_write)

    with pytest.raises(OSError, match="disk full"):
        save_settings(Settings())


def test_migration_clears_legacy_confirm_gate_without_processing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    db.init_db()
    mid = db.create_meeting("Old gated meeting", "faster-whisper")["id"]
    db.set_agent_status(mid, "awaiting_confirm")

    db.init_db()

    assert db.get_meeting(mid)["agent_status"] == "none"


def test_diarization_segment_helpers() -> None:
    db.init_db()  # ensure the shared test DB is migrated
    mid = db.create_meeting("Diarize test", "whisper")["id"]
    assert db.get_meeting(mid)["diarization_status"] == "none"

    db.add_segment(mid, 0, "raw live text", 10)  # live segment, no speaker
    db.replace_segments(
        mid,
        [
            {"text": "Hello there", "speaker": "speaker_00", "start_ms": 0, "end_ms": 1500},
            {"text": "Hi", "speaker": "speaker_01", "start_ms": 1600, "end_ms": 2000},
        ],
    )
    segs = db.list_segments(mid)
    assert [s["speaker"] for s in segs] == ["speaker_00", "speaker_01"]
    assert (segs[0]["start_ms"], segs[0]["end_ms"], segs[0]["idx"]) == (0, 1500, 0)

    db.set_diarization_status(mid, "done")
    assert db.get_meeting(mid)["diarization_status"] == "done"

    assert db.rename_speaker(mid, "speaker_00", "Adam") == 1
    assert db.list_segments(mid)[0]["speaker"] == "Adam"


def test_missing_template_defaults_to_auto_and_explicit_settings_survive(monkeypatch, tmp_path):
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"_config_version": 1}))
    assert load_settings().meeting_template == "auto"
    path.write_text(json.dumps({"_config_version": 1, "meeting_template": "general"}))
    assert load_settings().meeting_template == "general"
    path.write_text(json.dumps({"_config_version": 1, "meeting_template": "board"}))
    assert load_settings().meeting_template == "board"
    save_settings(Settings(meeting_template="general"))
    assert load_settings().meeting_template == "general"


@pytest.mark.parametrize("summary,report", [(False, False), (False, True), (True, False), (True, True)])
def test_old_switches_merge_and_fixed_template_survives(tmp_path, monkeypatch, summary, report):
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "_config_version": 2, "auto_summarize": summary, "auto_agent": report, "meeting_template": "sales",
    }))
    settings = load_settings()
    assert settings.auto_summarize == (summary or report)
    assert settings.meeting_template == "sales"
    settings.auto_summarize = False
    save_settings(settings)
    assert "auto_agent" not in json.loads(path.read_text())
    assert not load_settings().auto_summarize

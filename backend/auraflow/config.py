"""AuraFlow backend configuration: a small JSON-backed settings store.

Settings and the SQLite database live under the per-user macOS Application Support
directory so the backend has a stable home independent of where it is launched from.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_NAME = "AuraFlow Community"
DEFAULT_OLLAMA_MODEL = "qwen2.5:1.5b"

# Internal JSON-store revision; omitted from the public Settings/API shape.
_CONFIG_VERSION_KEY = "_config_version"
_CONFIG_VERSION = 3

# llama-server context windows offered to the user. The renderer's Settings.tsx offers the same
# three; keep them in step. A Polish transcript measures ~2.81 chars/token on the qwen2.5
# tokenizer, so after the longest vault system prompt (~970 tokens) and room for the JSON answer
# these cover roughly 20 / 45 / 70 minutes of meeting.
CTX_SIZE_CHOICES = (8192, 16384, 24576)
MIN_CTX_SIZE = 512
MAX_CTX_SIZE = CTX_SIZE_CHOICES[-1]


def _default_data_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    return Path.home() / ".local" / "share" / APP_NAME


def get_data_dir() -> Path:
    """Per-user data dir for the DB + config (created on first use).

    Overridable via ``AURAFLOW_DATA_DIR`` (used by tests, and by Electron for packaging).
    """
    override = os.environ.get("AURAFLOW_DATA_DIR")
    base = Path(override) if override else _default_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base


def db_path() -> Path:
    return get_data_dir() / "auraflow.db"


def audio_dir() -> Path:
    """Per-meeting recordings live here (created on first use). Used for post-hoc diarization."""
    d = get_data_dir() / "audio"
    d.mkdir(parents=True, exist_ok=True)
    return d


def meeting_audio_path(meeting_id: int) -> Path:
    return audio_dir() / f"{meeting_id}.wav"


def _config_path() -> Path:
    return get_data_dir() / "config.json"


def _default_engine() -> str:
    # faster-whisper (CTranslate2) is cross-platform; parakeet (MLX) is macOS-only.
    return "whisper" if sys.platform == "darwin" else "faster-whisper"


def _default_llm_backend() -> str:
    # Ollama is the macOS runtime; Windows serves the bundled GGUF via llama-server.
    return "ollama" if sys.platform == "darwin" else "llamacpp"


def _default_auto_summarize() -> bool:
    return sys.platform == "win32"


@dataclass
class Settings:
    """User-tunable backend settings (persisted to config.json)."""

    default_engine: str = field(default_factory=_default_engine)  # "whisper" | "faster-whisper" | "parakeet"
    whisper_model: str = "base"
    faster_whisper_model: str = "base"
    parakeet_model: str = "mlx-community/parakeet-tdt-0.6b-v3"
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    llm_backend: str = field(default_factory=_default_llm_backend)  # "ollama" | "llamacpp"
    llamacpp_host: str = "http://127.0.0.1:8811"
    llm_model_id: str = "qwen2.5-1.5b-instruct-q4_k_m"  # catalog id in engines/models.py ("llm" engine)
    # llama-server --ctx-size (llamacpp backend only; Ollama ignores it). A Polish meeting
    # transcript measures ~2.81 chars/token on the qwen2.5 tokenizer, so the old hard-coded
    # 4096 left roughly 2300 tokens for the transcript once the longest vault system prompt
    # (~970 tokens) and the JSON output had their share — about 7 minutes of meeting, after
    # which llama-server answers 400 exceed_context_size_error and the report job fails.
    # 8192 roughly doubles that. Larger windows cost KV cache
    # and, on CPU, prompt-eval time that grows with the transcript. Neither is measured.
    llm_ctx_size: int = 8192
    summary_language: str | None = None  # None = auto (match transcript), "pl" = Polish, "en" = English
    auto_transcribe: bool = False  # macOS: on recording stop, auto re-transcribe with large-v3-turbo (needs weights)
    auto_summarize: bool = field(default_factory=_default_auto_summarize)
    meeting_template: str = "auto"  # Select a vault template from the transcript.
    summary_length: str = "auto"  # auto|short|long — a length *nudge* in the prompt, not a hard cap
    report_sections: dict | None = None  # None = template default; explicit {section: bool} = per-section override
    recommend_actions: bool = False  # generate the grounded recommended_actions block (draft email + owner/due tasks + decisions to confirm)
    obsidian_vault_path: str | None = None
    obsidian_subfolder: str = "AuraFlow"
    auto_export: bool = False
    webhook_url: str | None = None
    input_device_id: str | None = None  # browser MediaDeviceInfo.deviceId; None = system default
    capture_source: str = "mic"  # "mic" | "system" | "both" — Windows loopback adds system/far-end audio; macOS is mic-only until native capture lands
    silence_guard: bool = True  # auto-pause on silence, then veto + auto-stop a forgotten recording; empty-content auto-stops are hard-deleted (api/ws.py)


def load_settings() -> Settings:
    path = _config_path()
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                raise TypeError("config root must be an object")
            revision = int(data.get(_CONFIG_VERSION_KEY, 0))
            if revision < 3:
                # Preserve the switch states and template from the installed version.
                # A missing old report switch used the platform default.
                old_report = data.pop("auto_agent", _default_auto_summarize())
                data["auto_summarize"] = old_report or data.get("auto_summarize", False)
            known = {f.name for f in fields(Settings)}
            # NOTE: a migration here used to rewrite llm_model_id off "gemma-4-e4b-it-qat-q4_0"
            # while that model was out of the catalog. It was restored on 2026-12-09 (see
            # engines/models.py), so the id is valid again and a config naming it is left alone.
            return Settings(**{k: v for k, v in data.items() if k in known})
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass  # fall back to defaults on a corrupt config
    return Settings()


def save_settings(settings: Settings) -> Settings:
    data = asdict(settings)
    data[_CONFIG_VERSION_KEY] = _CONFIG_VERSION
    _config_path().write_text(json.dumps(data, indent=2))
    return settings

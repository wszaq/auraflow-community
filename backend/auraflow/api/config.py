"""Backend configuration endpoints (read + update settings)."""
from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter
from pydantic import BaseModel, model_validator

from ..config import load_settings, save_settings
from ..llm import client as llm_client
from ..llm import prompts

router = APIRouter(tags=["config"])


class ConfigUpdate(BaseModel):
    default_engine: str | None = None
    whisper_model: str | None = None
    faster_whisper_model: str | None = None
    parakeet_model: str | None = None
    ollama_host: str | None = None
    ollama_model: str | None = None
    llm_backend: str | None = None
    llamacpp_host: str | None = None
    llm_model_id: str | None = None
    llm_ctx_size: int | None = None
    summary_language: str | None = None
    auto_transcribe: bool | None = None
    auto_summarize: bool | None = None
    meeting_template: str | None = None
    summary_length: str | None = None
    report_sections: dict | None = None
    recommend_actions: bool | None = None
    obsidian_vault_path: str | None = None
    obsidian_subfolder: str | None = None
    auto_export: bool | None = None
    webhook_url: str | None = None
    input_device_id: str | None = None
    capture_source: str | None = None
    silence_guard: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_report_switch(cls, data):
        if isinstance(data, dict) and "auto_agent" in data and "auto_summarize" not in data:
            return {**data, "auto_summarize": data["auto_agent"]}
        return data


@router.get("/config")
def get_config() -> dict:
    return asdict(load_settings())


@router.get("/config/summary-meta")
def get_summary_meta(model: str | None = None) -> dict:
    """Templates + section catalog + per-tier availability for the summary controls, keyed to the
    active LLM model (the tier that decides which sections may be enabled). No LLM call needed.

    ``model`` lets the Settings UI preview availability for a *pending* model selection before it is
    saved; without it, the currently-saved active model's tier is used."""
    settings = load_settings()
    model = model or llm_client.default_model(settings)
    return {"model": model, "length_options": ["short", "auto", "long"], **prompts.summary_meta(model)}


@router.patch("/config")
def update_config(body: ConfigUpdate) -> dict:
    settings = load_settings()
    for key, value in body.model_dump(exclude_none=True).items():
        setattr(settings, key, value)
    return asdict(save_settings(settings))

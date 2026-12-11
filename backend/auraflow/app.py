"""AuraFlow backend FastAPI application.

The backend owns all data and actions (STT, storage, LLM, export) and is consumed by
the Electron client and any local automation over REST/WS on 127.0.0.1.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__, db, diagnostics, net_compat
from .api import (
    agent,
    chat,
    config,
    consent,
    diarize,
    engines,
    export,
    health,
    jobs,
    meetings,
    models,
    ollama,
    retranscribe,
    summaries,
    transcribe,
    ws,
)
from .api import diagnostics as diagnostics_api
from .llm import llama_server


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    db.reconcile_interrupted_jobs()
    diagnostics.install()
    net_compat.ensure_idna_codec()  # keep HTTPS (model downloads) alive on damaged bundles
    yield
    llama_server.stop()  # no-op if never started (e.g. macOS/Ollama)


app = FastAPI(title="AuraFlow", version=__version__, lifespan=lifespan)

# Bound to 127.0.0.1. The client is the packaged Electron renderer (file:// → Origin
# "null") or the dev server (localhost). Pin to those rather than "*". Non-browser
# automation clients (curl/scripts) don't send Origin, so CORS doesn't affect them.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(jobs.router)
app.include_router(config.router)
app.include_router(engines.router)
app.include_router(models.router)
app.include_router(ollama.router)
app.include_router(meetings.router)
app.include_router(diarize.router)
app.include_router(transcribe.router)
app.include_router(retranscribe.router)
app.include_router(agent.router)
app.include_router(summaries.router)
app.include_router(chat.router)
app.include_router(export.router)
app.include_router(consent.router)
app.include_router(diagnostics_api.router)
app.include_router(ws.router)

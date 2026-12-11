"""Health endpoint — used by the Electron client to gate the UI on backend readiness."""
from __future__ import annotations

from fastapi import APIRouter

from .. import __version__

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "name": "AuraFlow", "version": __version__}

"""Engine discovery endpoint."""
from __future__ import annotations

from fastapi import APIRouter

from ..config import load_settings
from ..engines import registry

router = APIRouter(tags=["engines"])


@router.get("/engines")
def list_engines() -> dict:
    return {"available": registry.available(), "default": load_settings().default_engine}

"""Session diagnostics endpoint feeding the client's error-gated bug-report UI."""
from __future__ import annotations

from fastapi import APIRouter

from .. import diagnostics

router = APIRouter(tags=["diagnostics"])


@router.get("/diagnostics")
def get_diagnostics() -> dict:
    return {
        "has_error": diagnostics.had_error(),
        "log": diagnostics.get_log_text(),
        "env": diagnostics.env(),
    }

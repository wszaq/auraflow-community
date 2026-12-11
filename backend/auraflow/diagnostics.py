"""In-memory session diagnostics: a bounded log buffer + "an error happened this session" flag.

Feeds the E2 bug-report flow (``GET /diagnostics``): the client only offers to send a report
once something has actually gone wrong, and the report is built entirely from log lines + env
info — never audio or transcript text.
"""
from __future__ import annotations

import collections
import logging
import sys

from . import __version__

_FORMATTER = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

_buffer: collections.deque[str] = collections.deque(maxlen=500)
_had_error = False
_installed = False


class _BufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        global _had_error
        try:
            _buffer.append(_FORMATTER.format(record))
            if record.levelno >= logging.ERROR:
                _had_error = True
        except Exception:
            pass  # a logging handler must never raise


def install() -> None:
    """Attach the buffer handler to the root logger. Idempotent — safe to call more than once
    (e.g. once from ``lifespan`` and once from a test's autouse fixture)."""
    global _installed
    if _installed:
        return
    handler = _BufferHandler()
    handler.setLevel(logging.WARNING)
    logging.getLogger().addHandler(handler)  # leave the root logger's own level untouched
    _installed = True


def had_error() -> bool:
    return _had_error


def get_log_text() -> str:
    return "\n".join(_buffer)


def env() -> dict:
    return {
        "version": __version__,
        "platform": sys.platform,
        "python": "%d.%d.%d" % sys.version_info[:3],
    }


def reset() -> None:
    """Test-only: clear the buffer and error flag between cases."""
    global _had_error
    _buffer.clear()
    _had_error = False

"""LLM error types that the API layer may inspect, and the rule for what a user may read.

``llm/client.py`` is the backend facade, and `CLAUDE.md` forbids call sites from importing a
concrete client. The API layer still needs to tell one failure apart: a transcript that will not
fit is the user's to act on, while everything else is ours. This module holds that one type and
that one rule, and imports no backend, so ``api/agent.py`` can ask without reaching past the
facade.
"""
from __future__ import annotations


class LlmError(Exception):
    """Base for every backend's errors."""


class ContextTooLongError(LlmError):
    """The transcript did not fit in the model's context window.

    Raised in two shapes. (1) The prompt itself is over the window: llama-server answers HTTP 400
    with ``error.type == "exceed_context_size_error"``, whose body carries ``n_prompt_tokens`` and
    ``n_ctx`` beside the prose message. (2) The prompt fit but left no room for the answer, so
    generation stopped at the window and the reply is cut — llama-server reports that as
    ``finish_reason: "length"``. Without (2) the truncated JSON would reach ``enhance``, fail to
    parse, and silently degrade to a raw-text summary.
    """

    def __init__(self, message: str, *, n_prompt: int | None = None, n_ctx: int | None = None):
        super().__init__(message)
        self.n_prompt = n_prompt
        self.n_ctx = n_ctx


def user_facing(error: BaseException) -> str | None:
    """The sentence to show the user, or None to keep the screen's generic wording.

    Allow-list, deliberately: only a failure the user can do something about gets through, so a
    traceback, a file path or a model id never reaches the UI. Everything else stays a generic
    failure plus the log line that ``GET /diagnostics`` already serves.
    """
    if isinstance(error, ContextTooLongError):
        return str(error)
    return None

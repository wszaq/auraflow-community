"""Prompt templates for the LLM layer."""
import json
from pathlib import Path

VAULT_TEMPLATES = {
    item["id"]: item for item in json.loads(
        (Path(__file__).parent / "vault_templates" / "catalog.json").read_text(encoding="utf-8")
    )
}

# ---------------------------------------------------------------------------
# Phase B — structured multi-section extraction (reshaped; see
# docs/features-to-build/2026-07-11-phaseB-spec-DRAFT.md)
# ---------------------------------------------------------------------------

# Section catalog: id -> {schema fragment, one-line instruction}. key_points is the narrative
# summary (stored in the `summary` column); the rest are the optional structured sections.
SECTION_SPECS: dict[str, dict] = {
    "key_points": {
        "schema": {"type": "string"},
        "instruction": "key_points: a concise summary (a short paragraph) of the main topics discussed.",
    },
    "action_items": {
        "schema": {"type": "array", "items": {"type": "string"}},
        "instruction": "action_items: concrete tasks (who does what) — only when the transcript states them.",
    },
    "decisions": {
        "schema": {"type": "array", "items": {"type": "string"}},
        "instruction": "decisions: explicit decisions the group made. Only decisions actually stated; never inferred.",
    },
    "risks": {
        "schema": {"type": "array", "items": {"type": "string"}},
        "instruction": "risks: risks or concerns explicitly raised. Only if stated; do not speculate.",
    },
    "participants": {
        "schema": {"type": "array", "items": {"type": "string"}},
        "instruction": "participants: the named people who took part — use ONLY names from the roster above.",
    },
    "timeline": {
        "schema": {"type": "array", "items": {"type": "string"}},
        "instruction": (
            "timeline: milestones that have an explicit CALENDAR DATE (e.g. '20 marca', '15 kwietnia') "
            "AND were agreed. Copy the date exactly as stated. Include a date ONLY if it was "
            "accepted/committed — EXCLUDE any date that was rejected, dismissed, or only "
            "proposed/hypothetical. Never invent or infer a date, and never attach a date to a task "
            "that had none. Omit relative-only timings like 'next week' or 'wcześniej'."
        ),
    },
    "quotes": {
        "schema": {"type": "array", "items": {"type": "string"}},
        "instruction": "quotes: notable quotes copied EXACTLY (verbatim) from the transcript — no paraphrase, no translation.",
    },
}

# key_points is always present (it is the core summary); action_items nearly always wanted.
_ALWAYS_ON = ("key_points",)

# Sections with a strong per-item grounding guard in enhance._validate — participants (roster filter)
# and quotes (verbatim filter): ungrounded ITEMS are dropped, so they are safe to enable via override
# on ANY tier. `risks` has a lighter guard (a transcript risk-cue gate: no risk vocabulary anywhere →
# the whole section is dropped) and `timeline` a per-item date guard (each entry must carry a
# calendar date whose month/number is grounded in the transcript) — both backstop fabrication but
# can't fully validate free-text, so each is earned by the strong tier (via allowed_sections), NOT
# made universal. `decisions` is unguarded free-text but tier-earned. (kill-test v3/v4: on the weak
# tier Qwen still over-extracts a rejected date into timeline, so it stays strong-tier only.)
_SELF_VALIDATING = frozenset({"participants", "quotes"})

# Meeting templates: tone/format nudge + the sections on by default (before the per-model cap).
TEMPLATES: dict[str, dict] = {
    "general": {"tone": "neutral and factual", "format": "", "default_sections": ["key_points", "action_items"]},
    "standup": {"tone": "terse", "format": "Frame the key points as done / doing / blockers.", "default_sections": ["key_points", "action_items"]},
    "sales": {"tone": "focused on customer needs, objections, and next steps", "format": "Treat decisions as commitments made.", "default_sections": ["key_points", "action_items", "decisions"]},
    "brainstorm": {"tone": "open and exploratory", "format": "Capture distinct ideas without converging or judging; do not invent consensus.", "default_sections": ["key_points", "action_items"]},
    "interview": {"tone": "neutral", "format": "Preserve the interviewee's own points; do not editorialize.", "default_sections": ["key_points", "action_items"]},
    "board": {"tone": "formal", "format": "Emphasize decisions and, where present, risks.", "default_sections": ["key_points", "action_items", "decisions"]},
}

for _id in VAULT_TEMPLATES:
    TEMPLATES[_id] = {"tone": "factual", "format": "", "default_sections": ["key_points", "action_items"]}

_LENGTH_NUDGE = {
    "short": "Keep it brief: a 3-4 sentence summary and at most 5 action items.",
    "auto": "",
    "long": "Be thorough: a 6-10 sentence summary grouped by topic, with detail on each action item.",
}


def allowed_sections(model: str | None) -> set[str]:
    """Per-LLM-model hard cap on which sections may be produced by default (kill-test D1).
    The strong tier earns `decisions`, `risks`, and `timeline`: gemma3:4b (optional Ollama model) and the
    bundled Gemma-4 E4B (Windows/llama-server, catalog id `gemma-4-e4b-it-qat-q4_0`). That entry was
    out of the catalog between 2026-07-21 and 2026-12-09 — a malformed upstream GGUF, not a model or
    binary fault, see `engines/models.py` — during which Windows had no strong-tier model at all. It
    is reachable again, but it is NOT the Windows default, so a Windows user who has not downloaded
    it still runs qwen2.5-1.5b-instruct-q4_k_m on the weak tier below, on purpose (see next
    paragraph), not by omission. `risks` was unlocked on kill-test v3 (0 fabricated
    risks on both strong-tier models) + the risk-cue gate; `timeline` on kill-test v4 (Gemma clean
    after prompt-hardening — the previously over-extracted rejected date is gone) + the date guard
    (month-word/numeric grounding) in enhance._validate. Both stay override-only (never a template
    default). Everything else (smaller or unknown models) is capped to the two sections that held up on the
    weakest tier — kill-test v3/v4 (`docs/plans/features-desktop.md`) showed Qwen *specifically*
    still over-extracts a rejected date into timeline even with the date guard in place, so it stays
    locked there; do not add a qwen/qwen2.5 match here without a fresh kill-test proving that
    fabrication is fixed. Optional sections are never auto; they appear only via an explicit user
    override, always hard-validated."""
    m = (model or "").lower()
    base = {"key_points", "action_items"}
    if "gemma3:4b" in m or "gemma3-4b" in m or "gemma-4" in m:
        base.add("decisions")
        base.add("risks")
        base.add("timeline")
    return base


def resolve_sections(template: str, report_sections: dict | None, model: str | None) -> list[str]:
    """Effective enabled sections, in catalog order. Start from the template defaults capped by the
    model tier. A per-section user override (`report_sections`) may turn any catalog section OFF, but
    may only turn a section ON when it is within the tier ceiling — the earned tier sections plus the
    self-validating ones (participants/quotes) that are safe on any tier. This is the cap/override
    settle: the tier cap binds the user too for un-guarded sections, so a weak model can't be coaxed
    into fabricating decisions/risks/timeline. key_points is always on."""
    tmpl = TEMPLATES.get(template, TEMPLATES["general"])
    ceiling = allowed_sections(model) | _SELF_VALIDATING  # what may be enabled at all, on this tier
    enabled = set(tmpl["default_sections"]) & allowed_sections(model)  # defaults never include opt-ins
    if report_sections:
        for sec, on in report_sections.items():
            if sec not in SECTION_SPECS:
                continue
            if on:
                if sec in ceiling:
                    enabled.add(sec)  # enable only within the tier ceiling
            else:
                enabled.discard(sec)
    enabled.update(_ALWAYS_ON)
    return [s for s in SECTION_SPECS if s in enabled]  # catalog order, deduped


def summary_meta(model: str | None) -> dict:
    """Renderer-facing metadata for the summary controls: each template's auto-on sections (defaults
    capped by tier) + the section catalog flagged always_on / available-on-this-tier. Keeps the tier
    cap authoritative here (via resolve_sections/allowed_sections) rather than re-derived in the UI."""
    ceiling = allowed_sections(model) | _SELF_VALIDATING
    return {
        "templates": [
            {"id": tid, "auto_sections": resolve_sections(tid, None, model)} for tid in TEMPLATES
        ],
        "sections": [
            {"id": sid, "always_on": sid in _ALWAYS_ON, "available": sid in ceiling}
            for sid in SECTION_SPECS
        ],
    }


def build_summary_schema(sections: list[str]) -> dict:
    """A JSON-schema object with exactly the enabled sections as required properties."""
    return {
        "type": "object",
        "properties": {s: SECTION_SPECS[s]["schema"] for s in sections},
        "required": list(sections),
    }


def vault_report_system(template: str, speakers: list[str], language: str | None, length: str) -> str:
    report = VAULT_TEMPLATES[template]["prompt"].removeprefix("Write the output in clear English. ")
    report = report.replace("in concise English", "concisely").replace("Use English and a direct", "Use a direct")
    locale = {"pl": "Polish", "en": "English"}.get(language, "the transcript's language")
    return "\n".join(filter(None, (
        report,
        f"Use {locale} for the whole report, including headings.",
        "Only attribute a task to someone who accepted it or was explicitly assigned it.",
        "Quote the source words for each commitment. If none was made, write Not stated.",
        "Use the following verified names: " + ", ".join(speakers) if speakers else "Keep unnamed speakers anonymous.",
        {"short": "Keep each section brief.", "long": "Include relevant source details in each section."}.get(length),
        "For each heading, check whether the transcript contains the requested evidence. "
        "If it does not, write only Not stated. Do not complete a table with plausible examples. "
        "Testing a change is not a decision to deploy it. A refusal is not a task.",
        "Return the Markdown report only.",
    )))


def structured_summary_system(
    speakers: list[str],
    sections: list[str],
    *,
    template: str = "general",
    length: str = "auto",
    language: str | None = None,
) -> str:
    """System prompt for the dynamic multi-section extraction: base grounding + roster clause +
    template tone/format + length nudge + per-enabled-section instructions + language pin."""
    tmpl = TEMPLATES.get(template, TEMPLATES["general"])
    lines = [
        "You are a meeting assistant. From the raw meeting transcript, extract the fields below.",
        f"Write in a {tmpl['tone']} style.",
    ]
    if tmpl["format"]:
        lines.append(tmpl["format"])
    lines.append(
        "Base everything STRICTLY on the transcript — never invent names, decisions, dates, or quotes. "
        "If a field has nothing to report, return it empty."
    )
    # Roster grounding (reused rule from the single-summary prompt).
    if speakers:
        lines.append(
            "The only people who introduced themselves are: " + ", ".join(speakers) +
            ". These are the ONLY names you may use; attribute a task to one only when the transcript "
            "clearly shows they own it, otherwise state it without a name."
        )
    else:
        lines.append("Nobody introduced themselves by name; do NOT attribute anything to a named person.")
    nudge = _LENGTH_NUDGE.get(length, "")
    if nudge:
        lines.append(nudge)
    lines.append("Fields to produce:")
    lines.extend(f"- {SECTION_SPECS[s]['instruction']}" for s in sections)
    if language == "pl":
        lines.append("Respond entirely in Polish, regardless of the transcript language.")
    elif language == "en":
        lines.append("Respond entirely in English, regardless of the transcript language.")
    else:
        # Auto mode: no explicit pin — keep the output in the transcript's own language
        # (the base prompt is English, which otherwise drifts non-English transcripts to English).
        lines.append("Respond in the same language as the transcript.")
    lines.append("Respond ONLY with JSON matching the schema.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase B — grounded recommended_actions (draft follow-up email + owner/due tasks +
# decisions to confirm). Object-shaped, so it gets its own db column/render block rather than
# living in the `sections` dict.
# ---------------------------------------------------------------------------

RECOMMENDED_ACTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "followup_email": {"type": "string"},
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "owner": {"type": ["string", "null"]},
                    "task": {"type": "string"},
                    "due": {"type": ["string", "null"]},
                },
                "required": ["task"],
            },
        },
        "decisions_to_confirm": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["followup_email", "tasks", "decisions_to_confirm"],
}


def recommended_actions_system(speakers: list[str], *, language: str | None = None) -> str:
    """System prompt for the grounded next-actions extraction: a draft follow-up email, owner+due
    tasks, and decisions to confirm — all STRICTLY from the transcript, never invented."""
    lines = [
        "You are a meeting assistant. From the raw meeting transcript, produce grounded next-actions.",
        "- followup_email: a concise, professional follow-up email (a few sentences) covering what "
        "was discussed and the next steps. Plain text, no placeholders like [Name].",
        "- tasks: a list of {owner, task, due} items. `due` ONLY if an explicit date or deadline was "
        "stated in the transcript, otherwise null. Never invent an owner or a due date.",
        "- decisions_to_confirm: decisions that appear to have been made and should be confirmed with the group.",
        "Base everything STRICTLY on the transcript. If nothing actionable was said, return an empty "
        "followup_email string and empty arrays.",
    ]
    if speakers:
        lines.append(
            "The only people who may be named as owners are: " + ", ".join(speakers) +
            ". Use one of these names only when the transcript clearly assigns them the task; "
            "otherwise leave owner null."
        )
    else:
        lines.append("Nobody introduced themselves; leave every owner null.")
    if language == "pl":
        lines.append("Respond entirely in Polish, regardless of the transcript language.")
    elif language == "en":
        lines.append("Respond entirely in English, regardless of the transcript language.")
    else:
        lines.append("Respond in the same language as the transcript.")
    lines.append("Respond ONLY with JSON matching the schema.")
    return "\n".join(lines)


# Speaker-name extraction (grounded). Given one transcript line with a self-introduction and the
# candidate span the cue regex captured, return the person's name in nominative base form — for
# Polish, de-inflect (e.g. instrumental "Janem Kowalskim" -> "Jan Kowalski"). null when not a name.
SPEAKER_NAME_SYSTEM = (
    "You extract one person's name from a self-introduction in a meeting transcript. You are given "
    "a sentence and the candidate name the speaker stated. Return that name in its base nominative "
    'form. For Polish, convert any inflected form to the nominative (e.g. "Janem Kowalskim" -> '
    '"Jan Kowalski", "Annę" -> "Anna"). Use ONLY the name actually stated — never invent, translate, '
    "or add names. If the candidate is not a real personal name, return null.\n"
    'Respond ONLY with JSON: {"name": "<name>"} or {"name": null}.'
)

SPEAKER_NAME_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": ["string", "null"]}},
    "required": ["name"],
}


def speaker_name_user(sentence: str, candidate: str) -> str:
    return f'Sentence: "{sentence}"\nCandidate name: "{candidate}"'


def chat_system(transcript: str, language: str | None = None) -> str:
    base = (
        "You are a helpful assistant answering questions about a meeting. "
        "Use ONLY the transcript below as context; if the answer is not in it, say so plainly.\n\n"
        f"=== TRANSCRIPT ===\n{transcript}\n=== END TRANSCRIPT ===\n\n"
        # Placed AFTER the transcript on purpose: recency makes small local models honour it,
        # so a Polish transcript can't drag an English question's answer into Polish (or vice versa).
        "Always write your answer in the same language as the user's most recent question, "
        "regardless of the language used in the transcript above."
    )
    if language == "pl":
        return base + "\nRespond entirely in Polish, regardless of the question language."
    if language == "en":
        return base + "\nRespond entirely in English, regardless of the question language."
    return base

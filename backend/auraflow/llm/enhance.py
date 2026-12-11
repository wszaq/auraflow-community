"""Transcript enhancement: structured multi-section summary via the LLM's structured output.

The summary is grounded with a roster of people who introduced themselves by name (detected by
``speaker_id.build_roster``) so the model attributes tasks/participants only to real, named people.

Phase B (see ``docs/features-to-build/2026-07-11-phaseB-spec-DRAFT.md``): the enabled section set is
chosen from the meeting template + a per-model hard cap (weaker models fabricate the richer sections),
the JSON schema is built dynamically from those sections, and every section is hard-validated —
malformed sections trigger ONE targeted re-ask, and ungrounded items (non-roster participants,
non-verbatim quotes, risks with no risk-cue vocabulary, timeline entries with no transcript-grounded
calendar date) are dropped rather than trusted.
"""
from __future__ import annotations

import json
import logging
import re

from .. import transcript
from . import client, prompts, speaker_id

logger = logging.getLogger(__name__)


def _norm(s: object) -> str:
    return " ".join(str(s).split()).lower()


def _as_str_list(v: object) -> list[str] | None:
    """A list of non-empty strings, or None if ``v`` isn't a list (a malformed section)."""
    if not isinstance(v, list):
        return None
    return [str(x).strip() for x in v if str(x).strip()]


def _name_grounded(name: str, rosters: list[set[str]]) -> bool:
    """A participant name is grounded iff its word-tokens are a subset of some roster name's tokens
    (or vice versa) — so "Anna" ↔ "Anna Kowalska" both match, while a plain substring collision like
    roster "Anna" vs fabricated "Joanna" (or "Jan" vs "Janusz") is rejected."""
    xt = set(_norm(name).split())
    return bool(xt) and any(xt <= r or r <= xt for r in rosters)


# Risk-cue stems (normalized, diacritics kept) used to gate the free-text `risks` section. Polish
# stems first, then English. Deliberately high-recall: a false *positive* (cue present, no real risk)
# just defers to the model — which the kill-test (Phase 0 RESULT v3) validated — whereas a false
# *negative* would wrongly drop a real risk, so we err toward including a stem.
_RISK_CUES = frozenset({
    "ryzyk", "obaw", "zagro", "martw", "problem", "niepok",     # PL: ryzyko/obawa/zagrożenie/…/niepokój
    "risk", "concern", "worry", "threat", "blocker", "issue",   # EN
})


def _has_risk_cue(norm_text: str) -> bool:
    """True when the transcript contains any risk-indicating vocabulary. Coarse by design: `risks` is
    free-text paraphrase (not verbatim/roster-checkable per item), so this is a transcript-level
    backstop against risks fabricated from a meeting with NO risk language at all — the catastrophic
    v1/v2 fabrication class. It does NOT parse negation: a meeting that says "no risks / nothing
    worrying" still contains risk vocabulary, so the gate defers to the model there (the kill-test
    showed both strong-tier models handle that denial correctly)."""
    return any(cue in norm_text for cue in _RISK_CUES)


# Calendar-month words used to ground the free-text `timeline` section. Polish months appear in dates
# in the GENITIVE ("20 marca", "15 kwietnia") — and that genitive form is INVARIANT to whether the day
# is a digit or spelled out ("20 marca" ↔ "dwudziestego marca"), so grounding on the month word never
# false-drops a real date the model wrote in digits while the transcript spelled it out. English months
# (+ abbrevs) cover en/auto transcripts; bare "may" is deliberately kept despite the modal-verb clash —
# grounding is a backstop that only over-admits, and the prompt + gate are the primary date defense.
_MONTH_WORDS = frozenset({
    "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca",
    "lipca", "sierpnia", "września", "października", "listopada", "grudnia",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})

# Numeric / ISO dates: 2026-03-20, 20.03, 15/04/2026, 20-03. Day-first or ISO; grounded by substring.
_NUMDATE_RX = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b")


def _grounded_date_token(norm_entry: str, norm_text: str) -> bool:
    """A timeline entry is grounded iff it carries a calendar date the transcript also mentions: a
    month word present in BOTH the entry and the transcript, or a numeric/ISO date present in both.
    This drops entries with no calendar date at all (a non-date line the model dumped into timeline)
    and dates whose month/number never appears in the transcript (hallucinated). It canNOT tell an
    agreed date from a REJECTED one, or from a fabricated commitment that reuses a real month — those
    are semantic, handled by the prompt and proven by the kill-test gate, not by this guard."""
    entry_words = set(re.findall(r"\w+", norm_entry))
    text_words = set(re.findall(r"\w+", norm_text))
    if entry_words & text_words & _MONTH_WORDS:
        return True
    return any(m in norm_text for m in _NUMDATE_RX.findall(norm_entry))


async def _extract(
    text: str,
    speakers: list[str],
    sections: list[str],
    *,
    model: str | None,
    language: str | None,
    template: str,
    length: str,
    focus: bool = False,
) -> dict:
    """One LLM call producing the given sections. Returns the parsed object, or ``{"__raw__": ...}``
    if the model ignored the schema entirely (total parse failure)."""
    schema = prompts.build_summary_schema(sections)
    system = prompts.structured_summary_system(
        speakers, sections, template=template, length=length, language=language
    )
    if template in prompts.VAULT_TEMPLATES and "action_items" in sections:
        system += "\nCompleted work and rejected proposals are not tasks. If nobody agreed to future work, return an empty action_items array."
    if focus:
        system = "Re-extract ONLY the fields below from the transcript, corrected and schema-valid.\n" + system
    content = await client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": text}],
        fmt=schema,
        model=model,
        options={"temperature": 0.2 if focus else 0.3},
    )
    try:
        data = json.loads(content)
        return data if isinstance(data, dict) else {"__raw__": content}
    except (json.JSONDecodeError, TypeError):
        return {"__raw__": content}


def _validate(parsed: dict, sections: list[str], speakers: list[str], norm_text: str) -> tuple[dict, list[str]]:
    """Validate + sanitize each section. Returns ``(clean, malformed)`` where ``clean`` holds the
    validated values and ``malformed`` lists sections that came back the wrong type (→ re-ask).
    Empty is valid (not malformed). Ungrounded items — non-roster participants, non-verbatim quotes,
    risks in a meeting with no risk-cue vocabulary, timeline entries with no transcript-grounded
    calendar date — are dropped, not flagged."""
    clean: dict = {}
    malformed: list[str] = []
    for s in sections:
        val = parsed.get(s)
        if s == "key_points":
            if isinstance(val, str):
                clean[s] = val.strip()
            else:
                malformed.append(s)
            continue
        lst = _as_str_list(val)
        if lst is None:
            malformed.append(s)
            continue
        if s == "participants":
            rosters = [set(_norm(n).split()) for n in speakers]
            lst = [x for x in lst if _name_grounded(x, rosters)]  # roster-grounded only
        elif s == "quotes":
            lst = [x for x in lst if _norm(x) in norm_text]  # verbatim only
        elif s == "risks" and not _has_risk_cue(norm_text):
            lst = []  # no risk vocabulary anywhere → any risk item is fabrication (cue gate)
        elif s == "timeline":
            lst = [x for x in lst if _grounded_date_token(_norm(x), norm_text)]  # calendar-date grounded
        clean[s] = lst
    return clean, malformed


async def summarize(
    segments: list[dict],
    *,
    model: str | None = None,
    language: str | None = None,
    template: str = "general",
    report_sections: dict | None = None,
    length: str = "auto",
) -> dict:
    """Produce a structured summary. Returns ``{summary, action_items, speakers, sections}`` where
    ``summary`` is the key_points narrative, ``action_items`` is its list, and ``sections`` is a dict
    of the other enabled sections (decisions/risks/participants/timeline/quotes)."""
    text = transcript.to_text(segments)
    speakers = await speaker_id.build_roster(segments, model=model)
    sections = prompts.resolve_sections(template, report_sections, model)
    norm_text = _norm(text)

    report = None
    if template in prompts.VAULT_TEMPLATES:
        # Generate the document directly. Small models can corrupt long Markdown inside JSON.
        report = (await client.chat(
            [{"role": "system", "content": prompts.vault_report_system(template, speakers, language, length)},
             {"role": "user", "content": text}],
            model=model, options={"temperature": 0},
        )).strip()
        sections = [s for s in sections if s != "key_points"]

    parsed = await _extract(
        text, speakers, sections, model=model, language=language, template=template, length=length
    ) if sections else {}
    if "__raw__" in parsed:
        # Model ignored the schema entirely; fall back to the raw text as the summary (no re-ask —
        # it would fail the same way), matching the previous single-summary fallback behavior.
        return {"summary": report if report is not None else str(parsed["__raw__"]).strip(), "action_items": [], "speakers": speakers, "sections": {}}

    clean, malformed = _validate(parsed, sections, speakers, norm_text)
    if malformed:
        reasked = await _extract(
            text, speakers, malformed, model=model, language=language,
            template=template, length=length, focus=True,
        )
        if "__raw__" not in reasked:
            fixed, _ = _validate(reasked, malformed, speakers, norm_text)
            clean.update(fixed)

    # Safe defaults for anything still missing (re-ask didn't fix it) — never fabricate.
    result: dict = {}
    for s in sections:
        result[s] = clean.get(s, "" if s == "key_points" else [])
    return {
        "summary": report if report is not None else result.pop("key_points", ""),
        "action_items": result.pop("action_items", []),
        "speakers": speakers,
        "sections": result,  # remaining enabled sections, each validated
    }


_EMPTY_RECOMMENDED_ACTIONS = {"followup_email": "", "tasks": [], "decisions_to_confirm": []}


def _text(v: object) -> str:
    """Coerce to whitespace-collapsed, case-preserved text for user-facing content (email body,
    task/due strings). Unlike `_norm` (which lowercases for grounding comparisons only), this must
    not mangle the casing of a "professional" email or task description; it also treats a JSON
    ``null`` (Python ``None``) as empty rather than the literal string "none"."""
    return " ".join(str(v).split()) if isinstance(v, str) else ""


async def recommend_actions(
    segments: list[dict],
    *,
    model: str | None = None,
    language: str | None = None,
) -> dict:
    """Grounded next-actions: a draft follow-up email, owner+due tasks, and decisions to confirm.
    Object-shaped (not a `sections` entry), so it's its own field. Owners are restricted to the
    self-introduction roster — an invented owner is dropped (null), never trusted; the task text
    itself is kept. Never raises: any LLM/parse failure yields the empty structure."""
    text = transcript.to_text(segments)
    speakers = await speaker_id.build_roster(segments, model=model)
    roster = {s for s in speakers}

    system = prompts.recommended_actions_system(speakers, language=language)
    try:
        content = await client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            fmt=prompts.RECOMMENDED_ACTIONS_SCHEMA,
            model=model,
            options={"temperature": 0.3},
        )
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise TypeError("recommend_actions: non-object response")
    except (json.JSONDecodeError, TypeError, client.LlmError) as e:
        logger.warning("recommend_actions: LLM call/parse failed, returning empty actions: %s", e)
        return dict(_EMPTY_RECOMMENDED_ACTIONS)

    # Per-person token sets (mirrors `_validate`'s participants grounding) — NOT a single flat set
    # of raw names, which would make `_name_grounded`'s subset check never match.
    rosters = [set(_norm(n).split()) for n in roster]
    tasks: list[dict] = []
    for t in parsed.get("tasks") or []:
        if not isinstance(t, dict):
            continue
        task = _text(t.get("task"))
        if not task:
            continue
        owner = _text(t.get("owner"))
        if owner and not _name_grounded(owner, rosters):
            owner = ""  # invented owner dropped — keep the task itself
        due = _text(t.get("due")) or None
        tasks.append({"owner": owner or None, "task": task, "due": due})

    return {
        "followup_email": _text(parsed.get("followup_email")),
        "tasks": tasks,
        "decisions_to_confirm": _as_str_list(parsed.get("decisions_to_confirm")) or [],
    }

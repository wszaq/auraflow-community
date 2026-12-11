"""Phase B — structured multi-section extraction: section resolution + caps, dynamic schema,
per-section hard-validation, targeted re-ask, and Phase A config round-trip. LLM mocked
(no pytest-asyncio → drive coroutines with asyncio.run)."""
import asyncio
import json

from starlette.testclient import TestClient

from auraflow.app import app
from auraflow.config import load_settings, save_settings
from auraflow.llm import client, enhance, prompts


# --- section resolution + schema (pure) ---------------------------------------

def test_allowed_sections_caps_by_model() -> None:
    assert prompts.allowed_sections("qwen2.5-3b") == {"key_points", "action_items"}
    # strong tier earns decisions + risks + timeline (kill-test v3/v4; each guarded in _validate)
    assert prompts.allowed_sections("gemma3:4b") == {"key_points", "action_items", "decisions", "risks", "timeline"}
    # the Windows-bundled Gemma-4 E4B is the strong tier too (macOS/Windows parity)
    assert prompts.allowed_sections("gemma-4-e4b-it-qat-q4_0") == {"key_points", "action_items", "decisions", "risks", "timeline"}
    assert prompts.allowed_sections(None) == {"key_points", "action_items"}


def test_resolve_sections_template_cap_and_override() -> None:
    assert prompts.resolve_sections("general", None, "x") == ["key_points", "action_items"]
    # board defaults include decisions, but only gemma3:4b earns it
    assert prompts.resolve_sections("board", None, "gemma3:4b") == ["key_points", "action_items", "decisions"]
    assert "decisions" not in prompts.resolve_sections("board", None, "x")
    # user override can force an opt-in section on and a default off; key_points always stays
    secs = prompts.resolve_sections("general", {"quotes": True, "action_items": False}, "x")
    assert "quotes" in secs and "action_items" not in secs and "key_points" in secs
    # unknown template falls back to general
    assert prompts.resolve_sections("nope", None, "x") == ["key_points", "action_items"]


def test_resolve_sections_override_respects_tier_cap() -> None:
    # cap/override settle: self-validating opt-ins (participants/quotes) are user-enableable on ANY tier
    assert "quotes" in prompts.resolve_sections("general", {"quotes": True}, "x")
    assert "participants" in prompts.resolve_sections("general", {"participants": True}, "qwen2.5-3b")
    # ...but a tier-earned section (decisions) can only be forced on where the tier earns it
    assert "decisions" not in prompts.resolve_sections("general", {"decisions": True}, "qwen2.5-3b")
    assert "decisions" in prompts.resolve_sections("general", {"decisions": True}, "gemma3:4b")
    # risks + timeline are now earned by the strong tier (guarded in _validate) → override-enableable ...
    assert "risks" in prompts.resolve_sections("board", {"risks": True}, "gemma3:4b")
    assert "timeline" in prompts.resolve_sections("board", {"timeline": True}, "gemma3:4b")
    # ... but both stay locked on the weak tier (Qwen fabricates: cue-less risks / rejected dates)
    assert "risks" not in prompts.resolve_sections("general", {"risks": True}, "qwen2.5-3b")
    assert "timeline" not in prompts.resolve_sections("general", {"timeline": True}, "qwen2.5-3b")
    # disable is always honored regardless of tier
    assert "action_items" not in prompts.resolve_sections("general", {"action_items": False}, "gemma3:4b")


def test_summary_meta_reflects_tier_cap() -> None:
    m = prompts.summary_meta("gemma3:4b")
    secs = {s["id"]: s for s in m["sections"]}
    assert secs["key_points"]["always_on"] is True
    assert secs["decisions"]["available"] is True      # gemma3:4b earns decisions
    assert secs["participants"]["available"] is True   # self-validating → any tier
    assert secs["risks"]["available"] is True          # strong tier earns risks (cue-gate guarded)
    assert secs["timeline"]["available"] is True       # strong tier earns timeline (date-guard + hardened prompt)
    secs_q = {s["id"]: s for s in prompts.summary_meta("qwen2.5-3b")["sections"]}
    assert secs_q["decisions"]["available"] is False   # qwen doesn't earn decisions
    assert secs_q["risks"]["available"] is False       # ...nor risks (weak tier stays locked)
    assert secs_q["timeline"]["available"] is False    # ...nor timeline (Qwen over-extracts rejected dates)
    assert secs_q["quotes"]["available"] is True       # self-validating still available
    board = next(t for t in m["templates"] if t["id"] == "board")
    assert "decisions" in board["auto_sections"]       # board default + gemma tier → auto-on
    assert "risks" not in board["auto_sections"]       # risks is override-only, never a template default
    assert "timeline" not in board["auto_sections"]    # timeline too — override-only, never a template default


def test_config_summary_meta_endpoint(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    body = TestClient(app).get("/config/summary-meta").json()
    assert isinstance(body["model"], str) and body["length_options"] == ["short", "auto", "long"]
    assert {t["id"] for t in body["templates"]} == set(prompts.TEMPLATES)
    assert any(s["id"] == "key_points" and s["always_on"] for s in body["sections"])


def test_build_summary_schema() -> None:
    s = prompts.build_summary_schema(["key_points", "decisions"])
    assert s["required"] == ["key_points", "decisions"]
    assert set(s["properties"]) == {"key_points", "decisions"}
    assert s["properties"]["key_points"]["type"] == "string"
    assert s["properties"]["decisions"]["type"] == "array"


# --- extraction validation (client.chat mocked) -------------------------------

def _chat(name="Adam", summaries=("{}",)):
    """chat() stub: name-extraction calls return {"name": name}; summary calls return the scripted
    responses in order (last repeats). Records the summary systems + call count."""
    st = {"i": 0, "systems": []}

    async def chat(messages, *, fmt=None, model=None, host=None, options=None, timeout=180.0):
        if fmt is prompts.SPEAKER_NAME_SCHEMA:
            return json.dumps({"name": name})
        st["systems"].append(messages[0]["content"])
        r = summaries[min(st["i"], len(summaries) - 1)]
        st["i"] += 1
        return r

    chat.st = st
    return chat


def test_summarize_splits_summary_action_items_and_sections(monkeypatch) -> None:
    resp = json.dumps({"key_points": "kp", "action_items": ["do x"], "decisions": ["ship it"]})
    monkeypatch.setattr(client, "chat", _chat(summaries=[resp]))  # no self-intro → roster empty, 1 call
    # board template defaults `decisions`, and gemma3:4b is the tier that earns it
    r = asyncio.run(enhance.summarize([{"text": "no intros; we decided to ship it"}], model="gemma3:4b", template="board"))
    assert r["summary"] == "kp"
    assert r["action_items"] == ["do x"]
    assert r["sections"] == {"decisions": ["ship it"]}  # decisions split out of the summary/action fields


def test_participants_restricted_to_roster(monkeypatch) -> None:
    resp = json.dumps({"key_points": "kp", "action_items": [], "participants": ["Adam", "Bob", "Kotara"]})
    monkeypatch.setattr(client, "chat", _chat(name="Adam", summaries=[resp]))
    r = asyncio.run(enhance.summarize([{"text": "Hi, I'm Adam."}], model="x", report_sections={"participants": True}))
    assert r["speakers"] == ["Adam"]
    assert r["sections"]["participants"] == ["Adam"]  # Bob + tool "Kotara" dropped (not in roster)


def test_participants_reject_substring_collision(monkeypatch) -> None:
    # roster "Anna" must not admit "Joanna" (substring "anna" ⊂ "joanna") — the old `in` check leaked;
    # a legitimate fuller form "Anna Kowalska" of a roster first-name still matches (token-subset).
    resp = json.dumps(
        {"key_points": "kp", "action_items": [], "participants": ["Anna Kowalska", "Joanna", "Janusz"]}
    )
    monkeypatch.setattr(client, "chat", _chat(name="Anna", summaries=[resp]))
    r = asyncio.run(enhance.summarize([{"text": "Hi, I'm Anna."}], model="x", report_sections={"participants": True}))
    assert r["sections"]["participants"] == ["Anna Kowalska"]  # Joanna + Janusz rejected


def test_auto_language_pins_transcript_language() -> None:
    # summary_language=null (auto): no explicit pin, but a soft same-language line so the English
    # base prompt doesn't drift a non-English transcript to English (B1). pl/en stay hard pins.
    auto = prompts.structured_summary_system([], ["key_points"], language=None)
    assert "same language as the transcript" in auto
    assert "in Polish" in prompts.structured_summary_system([], ["key_points"], language="pl")
    assert "in English" in prompts.structured_summary_system([], ["key_points"], language="en")


def test_quotes_kept_only_if_verbatim(monkeypatch) -> None:
    text = "we shipped the beta on friday"
    resp = json.dumps({"key_points": "kp", "action_items": [], "quotes": ["We shipped the beta on Friday", "I love synergy"]})
    monkeypatch.setattr(client, "chat", _chat(summaries=[resp]))
    r = asyncio.run(enhance.summarize([{"text": text}], model="x", report_sections={"quotes": True}))
    assert r["sections"]["quotes"] == ["We shipped the beta on Friday"]  # verbatim (case/space-insensitive); fabricated dropped


def test_risks_dropped_when_transcript_has_no_cue() -> None:
    # cue gate: a meeting with NO risk vocabulary at all → any risk item is fabrication → dropped.
    clean, malformed = enhance._validate(
        {"risks": ["the budget may run out"]}, ["risks"], [],
        enhance._norm("we finished the report and shipped the update, everyone is happy"),
    )
    assert clean["risks"] == [] and malformed == []  # dropped, not flagged as malformed


def test_risks_kept_when_transcript_has_cue() -> None:
    # a Polish risk cue ("ryzyk…") is present → the section is trusted (model kill-test-validated);
    # the free-text paraphrase is kept verbatim (no per-item verbatim/roster check on risks).
    txt = enhance._norm("największym ryzykiem jest opóźnienie dostawy sprzętu")
    clean, _ = enhance._validate({"risks": ["możliwe opóźnienie dostawy"]}, ["risks"], [], txt)
    assert clean["risks"] == ["możliwe opóźnienie dostawy"]


def test_timeline_keeps_grounded_calendar_dates() -> None:
    # month-word grounding is robust to Polish day forms: entry "1 września" grounds against the
    # transcript's spelled-out "pierwszego września" (same genitive month) — must NOT false-drop it.
    txt = enhance._norm("kampanię uruchamiamy pierwszego września; do 20 marca kończymy projekt")
    clean, _ = enhance._validate(
        {"timeline": ["1 września — start kampanii", "20 marca — koniec projektu"]},
        ["timeline"], [], txt,
    )
    assert clean["timeline"] == ["1 września — start kampanii", "20 marca — koniec projektu"]


def test_timeline_drops_undated_and_hallucinated_dates() -> None:
    txt = enhance._norm("do 20 marca kończymy etap projektowania")
    clean, _ = enhance._validate(
        {"timeline": [
            "budżet może nie wystarczyć na licencje",  # no calendar date -> dropped
            "10 lipca — wdrożenie",                     # July never mentioned -> dropped (hallucinated)
            "20 marca — koniec etapu",                  # grounded -> kept
        ]},
        ["timeline"], [], txt,
    )
    assert clean["timeline"] == ["20 marca — koniec etapu"]


def test_malformed_section_triggers_one_reask(monkeypatch) -> None:
    bad = json.dumps({"key_points": 123, "action_items": "not-a-list"})  # both wrong type
    good = json.dumps({"key_points": "fixed", "action_items": ["a"]})
    stub = _chat(summaries=[bad, good])
    monkeypatch.setattr(client, "chat", stub)
    r = asyncio.run(enhance.summarize([{"text": "plain talk"}], model="x"))
    assert r["summary"] == "fixed" and r["action_items"] == ["a"]
    assert stub.st["i"] == 2  # exactly one re-ask
    assert stub.st["systems"][1].startswith("Re-extract ONLY")  # the targeted re-ask


def test_total_parse_failure_falls_back_to_raw(monkeypatch) -> None:
    stub = _chat(summaries=["this is not JSON at all"])
    monkeypatch.setattr(client, "chat", stub)
    r = asyncio.run(enhance.summarize([{"text": "plain talk"}], model="x"))
    assert r["summary"] == "this is not JSON at all"
    assert r["action_items"] == [] and r["sections"] == {}
    assert stub.st["i"] == 1  # no re-ask on total parse failure


# --- Phase A config -----------------------------------------------------------

def test_phaseA_config_roundtrip(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    c = load_settings()
    assert c.meeting_template == "auto" and c.summary_length == "auto" and c.report_sections is None
    c.meeting_template, c.summary_length, c.report_sections = "sales", "short", {"quotes": True}
    save_settings(c)
    c2 = load_settings()
    assert c2.meeting_template == "sales" and c2.summary_length == "short" and c2.report_sections == {"quotes": True}


def test_config_patch_surfaces_phaseA_fields(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("AURAFLOW_DATA_DIR", str(tmp_path))
    body = TestClient(app).patch(
        "/config", json={"meeting_template": "board", "summary_length": "long", "report_sections": {"risks": True}}
    ).json()
    assert body["meeting_template"] == "board" and body["summary_length"] == "long"
    assert body["report_sections"] == {"risks": True}

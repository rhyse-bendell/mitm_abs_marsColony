"""LLM-to-simulator interface hardening (2026-12-07 audit).

* No task-package element/rule id reaches an LLM prompt (ids such as D_ENG_WATERGEN_TWO_2X2_STACKED_2_HIGH state answers in their names):
  every id is replaced by an opaque alias, and aliased arguments copied back by the model still validate.
* Held DIK reaches the LLM as the agent's BELIEFS: a wrong version (modules/dik_error.py) states the option it recalls, in exactly the same
  form as a correct version, and nothing marks it wrong. Legacy "Inferred rule for [tag]" strings (canonical text) are not shown.
* canonical_choice_v2 prompts are unchanged.
* failure_policy="unattended": Ollama outages are waited out with backoff (no simulated time passes) and bad replies idle the agent,
  until a configured limit halts the run. No other controller ever answers for the agent.

Every test uses a fake model client; nothing talks to a real Ollama.
"""

import contextlib
import io
import json
import re
import tempfile

import pytest

from modules import controller_spec as cs
from modules import ollama_pilot
from modules.controller_context import build_canonical_context, find_forbidden_keys
from modules.dik_error import recalled_option
from modules.knowledge import Data
from modules.llm_belief_view import alias_for, alias_ids, build_belief_view, dealias
from modules.ollama_client import OllamaUnavailableError
from modules.ollama_prompt import build_prompt
from modules.simulation import SimulationState

RAW_ID = re.compile(r"(?<![A-Za-z0-9_\-])[DIKR]_[A-Z0-9][A-Z0-9_]*")


class FakeOllama:
    def __init__(self, base_url="http://127.0.0.1:11434", timeout_s=120.0, reply=None):
        self.reply = reply or (lambda messages, schema: json.dumps({"affordance_id": schema["properties"]["affordance_id"]["enum"][0]}))
        self.calls = []

    def status(self):
        return {"available": True, "base_url": "http://127.0.0.1:11434", "version": "fake"}

    def installed_model_names(self):
        return ["model-a"]

    def chat(self, *, model, messages, options, response_format=None, think=False, timeout_s=None, keep_alive=None):
        self.calls.append(messages)
        return {"content": self.reply(messages, response_format), "latency_s": 0.0, "done_reason": "stop", "token_metadata": {}}


@pytest.fixture(autouse=True)
def _fake_service(monkeypatch):
    monkeypatch.setattr(ollama_pilot, "client_factory", lambda b, t: FakeOllama(b, t))
    monkeypatch.setattr(ollama_pilot, "sleep", lambda s: None)


def _sim(assignments, seed=3, dik_error=None):
    settings = {"constructs": {"teamwork_potential": 0.5, "taskwork_potential": 0.5}, "profile_mode": "compact_panel"}
    if dik_error:
        settings["dik_error"] = dik_error
    return SimulationState(phases=None, project_root=tempfile.mkdtemp(prefix="llmh_"), flash_mode=True, experiment_name="llmh", seed=seed,
                           controller_assignments=assignments, experimental_settings=settings)


def _run(st, seconds):
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(seconds):
            st.update(1.0)


def _stop(st):
    with contextlib.redirect_stdout(io.StringIO()):
        st.stop()


LLM = {"controller_type": "local_ollama", "settings": {"model": "model-a", "max_context_tokens": 32768}}


def _context(messages):
    return json.loads(messages[1]["content"].split("CONTEXT:\n", 1)[1].split("\n\nChoose", 1)[0])


# ------------------------------------------------------------------ aliases
def test_aliases_are_opaque_stable_and_unique_across_the_task_package():
    import csv

    ids = [r["element_id"] for r in csv.DictReader(open("config/tasks/mars_colony/dik_elements.csv", encoding="utf-8"))]
    ids += [r["rule_id"] for r in csv.DictReader(open("config/tasks/mars_colony/rule_definitions.csv", encoding="utf-8"))]
    aliases = {alias_for(i) for i in ids}
    assert len(aliases) == len(set(ids))  # no collisions
    assert alias_for("D_ENG_WATERGEN_CAPPED") == alias_for("D_ENG_WATERGEN_CAPPED") and "CAPPED" not in alias_for("D_ENG_WATERGEN_CAPPED")
    text = '{"gap":"data:D_ENG_WATERGEN_CAPPED","rule":"missing_expected_rule:R_HOUSE_VALIDITY","site":"site_b_house_001","src":"Team_Info"}'
    out, reverse = alias_ids(text)
    assert not RAW_ID.search(out) and "site_b_house_001" in out and "Team_Info" in out
    assert dealias(json.loads(out), reverse) == json.loads(text)


# ------------------------------------------------------------------ prompts from a real run
def test_v3_prompts_carry_no_task_ids_no_canonical_rule_text_and_a_belief_view(monkeypatch):
    fakes = []
    monkeypatch.setattr(ollama_pilot, "client_factory", lambda b, t: fakes.append(FakeOllama(b, t)) or fakes[-1])
    st = _sim({r: LLM for r in ("Architect", "Botanist", "Engineer")}, dik_error={"source_misread_rate": 0.3})
    _run(st, 120)
    prompts = [m for f in fakes for m in f.calls]
    assert prompts
    for messages in prompts:
        user = messages[1]["content"]
        assert not RAW_ID.search(user), RAW_ID.search(user).group(0)
        ctx = _context(messages)
        held = ctx.get("held_dik") or {}
        assert set(held) <= {"beliefs"}
        assert "Inferred rule" not in json.dumps(held)
        assert "variant" not in user and "compliant" not in user and "held_correct" not in user
        assert "design_beliefs" in ctx
    _stop(st)


def test_a_wrong_belief_reaches_the_prompt_as_a_belief_in_the_same_form_as_a_correct_one():
    st = _sim({"Engineer": LLM, "Botanist": LLM})
    eng = next(a for a in st.agents if a.role == "Engineer")
    bot = next(a for a in st.agents if a.role == "Botanist")
    spec = next(s for s in st.environment.construction.specs["water_generator"].values() if s.slot_id == "cap")
    eid = "D_ENG_WATERGEN_CAPPED"
    for ag in (eng, bot):
        if not any(getattr(d, "id", None) == eid for d in ag.mental_model["data"]):
            ag.mental_model["data"].add(Data(eid, "Water generator must be capped."))
    bot.dik_belief_variants[eid] = 1  # the Botanist holds a WRONG version
    views = {ag.role: build_belief_view(ag, st.environment, task_model=st.task_model) for ag in (eng, bot)}
    right = next(b for b in views["Engineer"]["beliefs"] if b["id"] == eid)
    wrong = next(b for b in views["Botanist"]["beliefs"] if b["id"] == eid)
    assert set(right) == set(wrong) == {"id", "type", "states"}  # identical form: nothing says which one is wrong
    stated = lambda b: next(s for s in b["states"] if s["slot"] == "cap")["allowed"]  # noqa: E731
    assert stated(right) == sorted(spec.compliant)
    assert stated(wrong) == [recalled_option(spec, eid, 1)] and stated(wrong) != stated(right)
    assert "capped" not in json.dumps(wrong).replace("uncapped", "")  # the true wording never reaches the wrong holder
    # and through the canonical context into the v3 prompt, aliased
    ctx = st.brain_context_builder.build(st, bot)
    canonical = build_canonical_context(ctx, agent_id=bot.agent_id, role=bot.role, controller_type="local_ollama")
    assert not find_forbidden_keys(canonical)
    built = build_prompt(canonical, budget_tokens=30000)
    body = json.loads(built["user"].split("CONTEXT:\n", 1)[1].split("\n\nChoose", 1)[0])
    mine = next(b for b in body["held_dik"]["beliefs"] if b["id"] == alias_for(eid))
    assert next(s for s in mine["states"] if s["slot"] == "cap")["allowed"] == stated(wrong)
    _stop(st)


def test_design_beliefs_report_what_memory_allows_conflicts_and_absence():
    st = _sim({"Engineer": LLM})
    eng = next(a for a in st.agents if a.role == "Engineer")
    from types import SimpleNamespace

    gen = "site_b_water_generator_001"
    env = SimpleNamespace(construction=SimpleNamespace(specs=st.environment.construction.specs, projects={gen: {"type": "water_generator"}}))
    offered = [{"action_type": "continue_construction", "target_id": gen, "design_slot": "cap"}, {"action_type": "continue_construction", "target_id": gen, "design_slot": "foundation"}]
    for d in list(eng.mental_model["data"]):
        if getattr(d, "id", "").startswith("D_ENG_WATERGEN"):
            eng.mental_model["data"].discard(d)
    eng.mental_model["data"].add(Data("D_ENG_WATERGEN_CAPPED", "x"))
    view = build_belief_view(eng, env, task_model=st.task_model, affordances=offered)
    rows = {r["slot"]: r for r in view["design_beliefs"]}
    assert rows["cap"]["options_my_memory_allows"] == ["capped"] and rows["cap"]["based_on"] == ["D_ENG_WATERGEN_CAPPED"]
    assert rows["foundation"]["my_memory"] == "holds nothing about this choice" and "options_my_memory_allows" not in rows["foundation"]
    _stop(st)


def test_aliased_arguments_copied_back_by_the_model_validate():
    amap = {"a0": {"action_type": "externalize_knowledge", "target_id": "whiteboard", "action_args": {"element_id": "D_ENG_WATERGEN_CAPPED", "kind": "uncertainty"}}}
    reverse = {alias_for("D_ENG_WATERGEN_CAPPED"): "D_ENG_WATERGEN_CAPPED"}
    raw = json.dumps({"affordance_id": "a0", "arguments": {"element_id": alias_for("D_ENG_WATERGEN_CAPPED"), "kind": "uncertainty"}})
    parsed, err = ollama_pilot.OllamaPilotAdapter._validate(raw, amap, reverse)
    assert err is None and parsed[1]["element_id"] == "D_ENG_WATERGEN_CAPPED"
    bad = json.dumps({"affordance_id": "a0", "arguments": {"element_id": alias_for("D_ENG_WATERGEN_GRAY_FOUNDATION")}})
    assert ollama_pilot.OllamaPilotAdapter._validate(bad, amap, reverse)[0] is None


def test_v2_prompts_are_unchanged_by_the_belief_view():
    st = _sim({"Engineer": LLM})
    eng = next(a for a in st.agents if a.role == "Engineer")
    canonical = build_canonical_context(st.brain_context_builder.build(st, eng), agent_id=eng.agent_id, role=eng.role, controller_type="local_ollama")
    assert "belief_view" in canonical
    with_view = build_prompt(canonical, budget_tokens=30000, prompt_version="canonical_choice_v2")
    without = build_prompt({k: v for k, v in canonical.items() if k != "belief_view"}, budget_tokens=30000, prompt_version="canonical_choice_v2")
    assert with_view["user"] == without["user"] and with_view["alias_reverse"] == {}
    _stop(st)


def test_procedural_agents_get_no_belief_view():
    st = _sim({})
    ag = st.agents[0]
    assert "belief_view" not in st.brain_context_builder.build(st, ag).individual_cognitive_state
    _stop(st)


# ------------------------------------------------------------------ unattended policy
def _adapter(**settings):
    s = cs.ControllerSpec.from_value({"controller_type": "local_ollama", "settings": {"model": "model-a", **settings}}).full_settings()
    return ollama_pilot.OllamaPilotAdapter(s, agent_id="engineer_1", role="Engineer")


@pytest.fixture
def request_obj():
    st = _sim({"Engineer": LLM})
    ag = next(a for a in st.agents if a.role == "Engineer")
    req = ag._build_brain_request(st, st.brain_context_builder.build(st, ag), False, "t", request_id="r1")
    yield req
    _stop(st)


def test_spec_accepts_unattended_and_checks_its_limits():
    spec = cs.ControllerSpec.from_value({"controller_type": "local_ollama", "settings": {"model": "m", "failure_policy": "unattended", "outage_wait_max_s": 7200, "max_consecutive_failures": 50}})
    assert spec.full_settings()["failure_policy"] == "unattended"
    with pytest.raises(cs.ControllerConfigError):
        cs.ControllerSpec.from_value({"controller_type": "local_ollama", "settings": {"model": "m", "max_consecutive_failures": 0}})
    assert cs.LOCAL_OLLAMA_DEFAULTS["prompt_version"] == "canonical_choice_v3"


def test_unattended_waits_out_an_outage_without_spending_model_retries(monkeypatch, request_obj):
    waits = []
    monkeypatch.setattr(ollama_pilot, "sleep", lambda s: waits.append(s))
    ad = _adapter(failure_policy="unattended", max_retries=0)
    n = {"c": 0}

    def flaky(**kw):
        n["c"] += 1
        if n["c"] <= 3:
            raise OllamaUnavailableError("connection refused")
        return {"content": json.dumps({"affordance_id": kw["response_format"]["properties"]["affordance_id"]["enum"][0]}), "latency_s": 0.0, "done_reason": "stop", "token_metadata": {}}

    ad.client = type("C", (), {"chat": staticmethod(flaky)})()
    ad.choose_action(request_obj)
    assert ad.last_trace["validation_outcome"] == "valid" and ad.last_trace["outage_waits"] == 3 and sum(waits) == pytest.approx(5 + 10 + 20)


def test_unattended_halts_after_the_outage_budget(monkeypatch, request_obj):
    ad = _adapter(failure_policy="unattended", max_retries=0, outage_wait_max_s=20)

    def down(**kw):
        raise OllamaUnavailableError("connection refused")

    ad.client = type("C", (), {"chat": staticmethod(down)})()
    with pytest.raises(ollama_pilot.ControllerFailure) as err:
        ad.choose_action(request_obj)
    assert err.value.trace["failure_class"] == "outage" and err.value.trace["outage_wait_s"] == pytest.approx(15.0)


def test_stop_run_policy_does_not_wait(monkeypatch, request_obj):
    waits = []
    monkeypatch.setattr(ollama_pilot, "sleep", lambda s: waits.append(s))
    ad = _adapter(max_retries=0)
    ad.client = type("C", (), {"chat": staticmethod(lambda **kw: (_ for _ in ()).throw(OllamaUnavailableError("down")))})()
    with pytest.raises(ollama_pilot.ControllerFailure):
        ad.choose_action(request_obj)
    assert waits == []


def test_unattended_idles_on_bad_replies_then_halts_after_the_streak_limit(monkeypatch):
    monkeypatch.setattr(ollama_pilot, "client_factory", lambda b, t: FakeOllama(b, t, reply=lambda m, s: "garbage"))
    st = _sim({"Engineer": {"controller_type": "local_ollama", "settings": {"model": "model-a", "max_retries": 0, "failure_policy": "unattended", "max_consecutive_failures": 4}}})
    _run(st, 40)
    assert st.controller_error is not None and st.terminal_state == "controller_error"
    eng = next(a for a in st.agents if a.role == "Engineer")
    assert eng._llm_consecutive_failures == 4
    _stop(st)

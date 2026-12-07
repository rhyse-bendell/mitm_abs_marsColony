"""DIK errors: wrong versions from sources, memory, transmission and encoding; their logging, detection and repair (modules/dik_error.py)."""

import json
import tempfile
from pathlib import Path

import pytest

from modules.construction_spec import load_construction_specs
from modules.dik_error import (
    DikErrorConditionError,
    new_wrong_variant,
    recalled_option,
    resolve_dik_error_condition,
    team_accuracy_and_agreement,
)
from modules.experiment_runner import run_condition
from modules.simulation import SimulationState

SPECS = load_construction_specs(Path(__file__).resolve().parents[1] / "config" / "tasks" / "mars_colony")
HEADROOM = SPECS["house"]["place_housing_wall_or_ceiling"]  # options 0|1|2, compliant 2, requirement D_ARCH_HEADROOM (fully specifying)
ALL_ON = {"source_misread_rate": 0.2, "memory_corruption_rate_per_min": 0.05, "transmission_error_rate": 0.2, "encoding_error_rate": 0.2}


@pytest.fixture
def make_sim():
    made = []

    def factory(settings=None, seed=1):
        tmp = tempfile.TemporaryDirectory()
        sim = SimulationState(phases=None, project_root=tmp.name, flash_mode=True, experiment_name="dik_error", seed=seed, experimental_settings=settings or {})
        sim._tmp = tmp
        made.append(sim)
        return sim

    yield factory
    for sim in made:
        sim.stop()
        sim._tmp.cleanup()


def _hold(sim, agent, *ids):
    for eid in ids:
        element = sim.task_model.dik_elements[eid]
        agent.mental_model["data" if element.element_type == "data" else "information"].add(agent._create_dik_object_from_element(element, source_id="test"))


def _agent(sim, role):
    return next(a for a in sim.agents if str(a.role).lower() == role)


def _events(sim, event_type):
    rows = []
    for record in getattr(sim.logger, "events", None) or []:
        if record.get("event_type") == event_type:
            rows.append(record.get("payload") or record)
    return rows


# ------------------------------------------------------------------ condition
def test_condition_defaults_to_zero_and_is_disabled():
    cond = resolve_dik_error_condition(None)
    assert cond["enabled"] is False
    assert all(cond[k] == 0.0 for k in ("source_misread_rate", "memory_corruption_rate_per_min", "transmission_error_rate", "encoding_error_rate"))


def test_condition_refuses_unknown_keys_and_out_of_range_rates():
    with pytest.raises(DikErrorConditionError):
        resolve_dik_error_condition({"misread": 0.1})
    with pytest.raises(DikErrorConditionError):
        resolve_dik_error_condition({"encoding_error_rate": 1.5})
    assert resolve_dik_error_condition({"encoding_error_rate": 0.1})["enabled"] is True


def test_the_condition_reaches_every_agent_and_the_manifest(make_sim):
    sim = make_sim({"dik_error": {"transmission_error_rate": 0.3}})
    assert all(a.dik_error_condition["transmission_error_rate"] == 0.3 for a in sim.agents)
    assert sim._backend_settings_for_manifest()["dik_error"]["transmission_error_rate"] == 0.3


# ------------------------------------------------------------------ what a wrong version means
def test_a_wrong_version_recalls_one_noncompliant_option_and_a_correct_one_is_unchanged():
    assert HEADROOM.options_consistent_with({"D_ARCH_HEADROOM"}) == ("2",)
    assert HEADROOM.options_consistent_with({"D_ARCH_HEADROOM"}, {}) == ("2",)
    wrong = HEADROOM.options_consistent_with({"D_ARCH_HEADROOM"}, {"D_ARCH_HEADROOM": 1})
    assert len(wrong) == 1 and wrong[0] in {"0", "1"} and wrong[0] == recalled_option(HEADROOM, "D_ARCH_HEADROOM", 1)
    assert not HEADROOM.requirement_justified({"D_ARCH_HEADROOM"}, {"D_ARCH_HEADROOM": 1})


def test_a_correct_and_a_wrong_belief_about_one_slot_contradict_each_other():
    held = {"D_ARCH_HEADROOM", "I_ARCH_HOUSING_GEOMETRY"}
    assert HEADROOM.options_consistent_with(held, {"D_ARCH_HEADROOM": 2}) == ()


def test_new_wrong_variant_differs_from_the_current_one():
    import random

    rng = random.Random(0)
    assert all(new_wrong_variant(rng, 2) != 2 for _ in range(50))
    assert all(new_wrong_variant(rng, 0) != 0 for _ in range(50))


# ------------------------------------------------------------------ validation judged with wrong beliefs
def _built_house(sim, headroom):
    from tests.construction_helpers import realize_compliant

    cm = sim.environment.construction
    pid, _ = cm.create_project("site_b", structure_type="house")
    project = cm.projects[pid]
    project["started"] = True
    for step in project.get("build_steps") or []:
        step["completed"] = True
    realize_compliant(cm, pid)
    spec = next(sp for _s, sp in cm.project_slots(project) if sp.slot_id == "headroom_bricks")
    cm.realize_specification(pid, slot_id="headroom_bricks", intended=headroom, realized=headroom, slipped=False, fidelity=0.5, actor="X", sim_time=0.0)
    return pid, project


def test_validation_with_correct_beliefs_is_the_truth_and_wrong_beliefs_change_the_judgment(make_sim):
    sim = make_sim()
    cm = sim.environment.construction
    pid, project = _built_house(sim, "2")
    plain = cm.assess_validation(pid, {"D_ARCH_HEADROOM"})
    assert "judged_valid" not in plain and "headroom_bricks" not in plain["observed_violations"]
    assert cm.assess_validation(pid, {"D_ARCH_HEADROOM"}, {}) == plain
    false_alarm = cm.assess_validation(pid, {"D_ARCH_HEADROOM"}, {"D_ARCH_HEADROOM": 1})
    assert "headroom_bricks" in false_alarm["observed_violations"] and false_alarm["judged_valid"] is False
    recalled = recalled_option(HEADROOM, "D_ARCH_HEADROOM", 1)
    pid, project = _built_house(sim, recalled)
    wrong_pass = cm.assess_validation(pid, {"D_ARCH_HEADROOM"}, {"D_ARCH_HEADROOM": 1})
    assert "headroom_bricks" not in wrong_pass["observed_violations"] and wrong_pass["structural_valid"] is False


# ------------------------------------------------------------------ the four routes
def test_rate_zero_never_draws_and_never_creates_a_wrong_version(make_sim):
    sim = make_sim()
    agent = sim.agents[0]
    _hold(sim, agent, "D_ARCH_HEADROOM")
    agent._encode_dik_version("D_ARCH_HEADROOM", 0, sim, via="source", newly_acquired=True)
    agent._update_dik_corruption(sim, 10.0, 5.0)
    assert agent.dik_belief_variants == {} and agent._dik_error_rng_cache is None


def test_source_misread_creates_a_logged_wrong_version(make_sim):
    sim = make_sim({"dik_error": {"source_misread_rate": 1.0}})
    agent = _agent(sim, "architect")
    _hold(sim, agent, "D_ARCH_HEADROOM")
    agent._encode_dik_version("D_ARCH_HEADROOM", 0, sim, via="source", source="Architect_Info", newly_acquired=True)
    assert agent.dik_belief_variants.get("D_ARCH_HEADROOM")
    assert agent.dik_error_metrics["errors_source_misread"] == 1


def test_memory_corruption_turns_held_elements_wrong_deterministically(make_sim):
    def corrupted(seed):
        sim = make_sim({"dik_error": {"memory_corruption_rate_per_min": 0.5}}, seed)
        agent = sim.agents[0]
        _hold(sim, agent, "D_ARCH_HEADROOM", "D_ARCH_AIRLOCK_SIZE", "I_ARCH_HOUSING_GEOMETRY")
        for t in range(5, 600, 5):
            sim.time = float(t)
            agent._update_memory(sim)
        return dict(agent.dik_belief_variants)

    first = corrupted(3)
    assert first and first == corrupted(3)


def test_transmission_error_delivers_a_wrong_version_the_sender_does_not_hold(make_sim):
    sim = make_sim({"dik_error": {"transmission_error_rate": 1.0}})
    sender, receiver = _agent(sim, "architect"), _agent(sim, "engineer")
    _hold(sim, sender, "D_ARCH_HEADROOM")
    obj = next(d for d in sender.mental_model["data"] if d.id == "D_ARCH_HEADROOM")
    msg = sender._stamp_transmitted_versions({"type": "TDP", "content": [obj], "sender": sender.name}, sim)
    assert msg["variants"]["D_ARCH_HEADROOM"] and msg["transmission_errors"] == ["D_ARCH_HEADROOM"]
    assert not sender.dik_belief_variants  # the sender's own belief is untouched
    receiver.receive_message(msg, from_agent=sender.name, sim_state=sim)
    assert receiver.dik_belief_variants.get("D_ARCH_HEADROOM") == msg["variants"]["D_ARCH_HEADROOM"]
    assert receiver.dik_error_metrics["errors_transmission_error"] == 1


def test_encoding_error_corrupts_a_correct_delivery(make_sim):
    sim = make_sim({"dik_error": {"encoding_error_rate": 1.0}})
    sender, receiver = _agent(sim, "architect"), _agent(sim, "engineer")
    _hold(sim, sender, "D_ARCH_HEADROOM")
    obj = next(d for d in sender.mental_model["data"] if d.id == "D_ARCH_HEADROOM")
    receiver.receive_message({"type": "TDP", "content": [obj], "sender": sender.name}, from_agent=sender.name, sim_state=sim)
    assert receiver.dik_belief_variants.get("D_ARCH_HEADROOM")
    assert receiver.dik_error_metrics["errors_encoding_error"] == 1


def test_a_wrong_belief_spreads_through_messages_without_any_new_error(make_sim):
    sim = make_sim()
    sender, receiver = _agent(sim, "architect"), _agent(sim, "engineer")
    _hold(sim, sender, "D_ARCH_HEADROOM")
    sender.dik_belief_variants["D_ARCH_HEADROOM"] = 2
    obj = next(d for d in sender.mental_model["data"] if d.id == "D_ARCH_HEADROOM")
    msg = sender._stamp_transmitted_versions({"type": "TDP", "content": [obj], "sender": sender.name}, sim)
    receiver.receive_message(msg, from_agent=sender.name, sim_state=sim)
    assert receiver.dik_belief_variants.get("D_ARCH_HEADROOM") == 2
    assert receiver.dik_error_metrics["errors_received_wrong_version"] == 1


def test_a_derivation_from_a_wrong_input_is_itself_wrong(make_sim):
    sim = make_sim()
    agent = _agent(sim, "architect")
    _hold(sim, agent, "D_ARCH_HEADROOM")
    agent.dik_belief_variants["D_ARCH_HEADROOM"] = 1
    agent._inherit_wrong_inputs("I_ARCH_HOUSING_GEOMETRY", ["D_ARCH_HEADROOM", "D_ARCH_AIRLOCK_SIZE"], sim)
    assert agent.dik_belief_variants["I_ARCH_HOUSING_GEOMETRY"] == 1


# ------------------------------------------------------------------ detection and repair
def test_a_conflicting_version_from_the_owner_role_is_adopted_and_logged_as_a_repair(make_sim):
    sim = make_sim()
    architect, engineer = _agent(sim, "architect"), _agent(sim, "engineer")
    _hold(sim, engineer, "D_ARCH_HEADROOM")
    engineer.dik_belief_variants["D_ARCH_HEADROOM"] = 1
    engineer._encode_dik_version("D_ARCH_HEADROOM", 0, sim, via="communication", source=architect.name, source_role="architect", newly_acquired=False)
    assert "D_ARCH_HEADROOM" not in engineer.dik_belief_variants
    assert engineer.dik_error_metrics["conflicts_detected"] == 1 and engineer.dik_error_metrics["revisions_repaired"] == 1


def test_a_conflict_from_a_non_owner_is_doubted_not_adopted(make_sim):
    sim = make_sim()
    architect, botanist = _agent(sim, "architect"), _agent(sim, "botanist")
    _hold(sim, architect, "D_ARCH_HEADROOM")
    architect._encode_dik_version("D_ARCH_HEADROOM", 2, sim, via="communication", source=botanist.name, source_role="botanist", newly_acquired=False)
    assert "D_ARCH_HEADROOM" not in architect.dik_belief_variants  # kept its own (correct) version
    assert "D_ARCH_HEADROOM" in architect.dik_belief_contested
    assert "data:D_ARCH_HEADROOM" in architect.known_gaps
    architect._reconcile_known_gaps(sim)
    assert "data:D_ARCH_HEADROOM" in architect.known_gaps  # a doubted element stays a gap while it is held
    architect._encode_dik_version("D_ARCH_HEADROOM", 0, sim, via="source", source="Architect_Info", newly_acquired=False)
    assert "D_ARCH_HEADROOM" not in architect.dik_belief_contested and "data:D_ARCH_HEADROOM" not in architect.known_gaps
    assert architect.dik_error_metrics["contests_corroborated"] == 1


def test_re_reading_the_source_repairs_a_wrong_version(make_sim):
    sim = make_sim()
    agent = _agent(sim, "architect")
    _hold(sim, agent, "D_ARCH_HEADROOM")
    agent.dik_belief_variants["D_ARCH_HEADROOM"] = 1
    agent._encode_dik_version("D_ARCH_HEADROOM", 0, sim, via="source", source="Architect_Info", newly_acquired=False)
    assert not agent.dik_belief_variants and agent.dik_error_metrics["revisions_repaired"] == 1


def test_contradictory_beliefs_about_one_slot_are_noticed(make_sim):
    sim = make_sim({"dik_error": {"encoding_error_rate": 0.01}})
    agent = _agent(sim, "architect")
    _hold(sim, agent, "D_ARCH_HEADROOM", "I_ARCH_HOUSING_GEOMETRY")
    agent.dik_belief_variants["D_ARCH_HEADROOM"] = 1
    agent._check_belief_consistency(sim)
    assert {"D_ARCH_HEADROOM", "I_ARCH_HOUSING_GEOMETRY"} <= set(agent.dik_belief_contested)
    assert all(v["reason"] == "internal_inconsistency" for v in agent.dik_belief_contested.values())


def test_forgetting_a_wrong_element_drops_its_version(make_sim):
    sim = make_sim()
    agent = sim.agents[0]
    _hold(sim, agent, "D_ARCH_HEADROOM")
    agent.dik_belief_variants["D_ARCH_HEADROOM"] = 1
    agent._drop_belief_state("D_ARCH_HEADROOM")
    assert not agent.dik_belief_variants


# ------------------------------------------------------------------ accuracy vs agreement
def test_accuracy_and_agreement_are_reported_separately(make_sim):
    sim = make_sim()
    a, b, c = sim.agents[:3]
    for agent in (a, b, c):
        _hold(sim, agent, "D_ARCH_HEADROOM")
    a.dik_belief_variants["D_ARCH_HEADROOM"] = b.dik_belief_variants["D_ARCH_HEADROOM"] = c.dik_belief_variants["D_ARCH_HEADROOM"] = 1
    row = team_accuracy_and_agreement(sim.agents)
    assert "D_ARCH_HEADROOM" in row["agreed_on_wrong_version"]  # full agreement, wrong
    assert row["accuracy"] < 1.0


# ------------------------------------------------------------------ whole runs
def test_rate_zero_reproduces_a_run_without_the_setting_exactly():
    plain = run_condition(seed=2, duration_s=60, experimental_settings={})
    zero = run_condition(seed=2, duration_s=60, experimental_settings={"dik_error": {k: 0.0 for k in ALL_ON}})
    strip = lambda m: json.dumps({k: v for k, v in m.items() if k != "dik_error"}, sort_keys=True, default=str)
    assert strip(plain["measures"]) == strip(zero["measures"])
    assert zero["measures"]["dik_error"]["team"]["accuracy"] in (None, 1.0)


def test_an_error_run_logs_errors_and_is_deterministic():
    first = run_condition(seed=2, duration_s=240, experimental_settings={"dik_error": ALL_ON})
    second = run_condition(seed=2, duration_s=240, experimental_settings={"dik_error": ALL_ON})
    a, b = first["measures"]["dik_error"], second["measures"]["dik_error"]
    assert a == b
    assert sum(sum(v for k, v in row["counts"].items() if k.startswith("errors_")) for row in a["per_agent"].values()) > 0

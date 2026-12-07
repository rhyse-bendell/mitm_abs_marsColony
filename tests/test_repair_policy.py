"""Repair choices: a rework must name a different option from the one physically built, and the Procedural Baseline does not
knowingly build an option its own DIK rules out (it leaves the slot instead).

Regression for the pilot test run (low sharing, scarce bricks) where an Engineer "repaired" an already-correct cap 177 times,
re-rolling the execution slip each time, while the real defect sat in another slot."""
import tempfile
from types import SimpleNamespace

import pytest

from modules.brain_provider import ProceduralBaselinePilot
from modules.simulation import SimulationState
from tests.construction_helpers import build_all_steps


@pytest.fixture
def sim():
    with tempfile.TemporaryDirectory() as tmp:
        state = SimulationState(phases=[], project_root=tmp, flash_mode=True, experiment_name="repair_policy", seed=3)
        try:
            yield state
        finally:
            state.stop()


def _built_house(sim):
    cm = sim.environment.construction
    pid, _ = cm.create_project("site_b", structure_type="house", project_id_override="site_b_house_001")
    p = cm.projects[pid]
    required = p["required_resources"]["bricks"]
    p.update({"started": True, "staged_resources": {"bricks": required}, "delivered_resources": {"bricks": required}})
    if getattr(cm, "typed_materials", False):
        p["staged_materials"] = {m: 999 for m in ("vip_floor", "glass", "foundation", "structural")}
    cm.update()
    build_all_steps(cm, pid)
    return cm, pid


def test_repair_to_the_option_already_built_is_refused(sim):
    cm, pid = _built_house(sim)
    slot = next(sp for step, sp in cm.project_slots(cm.projects[pid]) if step.get("completed"))
    current = cm.projects[pid]["specification"][slot.slot_id]["realized"]
    assert cm.check_design_choice(pid, slot.slot_id, current, for_repair=True) == ["repair_option_unchanged"]
    other = next(o for o in slot.options if o != current)
    assert cm.check_design_choice(pid, slot.slot_id, other, for_repair=True) == []


def _context(held):
    return SimpleNamespace(individual_cognitive_state={"data_summary": list(held), "information_summary": [], "knowledge_summary": []},
                           static_task_context={"task_id": "mars_colony"})


def _repair(option):
    return {"action_type": "repair_or_correct_construction", "target_id": "site_b_water_generator_001", "project_type": "water_generator",
            "design_slot": "water_stack", "design_option": option, "action_args": {"design_slot": "water_stack", "design_option": option}}


def test_a_knowingly_wrong_only_option_is_excluded_not_just_scored_down():
    pilot = ProceduralBaselinePilot()
    affordances = [_repair("non_translucent"), {"action_type": "validate_construction", "target_id": "site_b_water_generator_001"}]
    scores = {"0:repair_or_correct_construction": 10.0, "1:validate_construction": 1.0}
    pilot._apply_design_choice_policy(scores, affordances, _context({"D_ENG_WATERGEN_TWO_2X2_STACKED_2_HIGH"}), is_request=False)
    assert scores["0:repair_or_correct_construction"] < scores["1:validate_construction"] - 100
    assert scores["1:validate_construction"] == 1.0


def test_a_consistent_option_is_unaffected():
    pilot = ProceduralBaselinePilot()
    affordances = [_repair("two_by_two_translucent_blue_two_high")]
    scores = {"0:repair_or_correct_construction": 10.0}
    pilot._apply_design_choice_policy(scores, affordances, _context({"D_ENG_WATERGEN_TWO_2X2_STACKED_2_HIGH"}), is_request=False)
    assert scores["0:repair_or_correct_construction"] == 10.0


def test_holding_nothing_relevant_leaves_every_option_open():
    pilot = ProceduralBaselinePilot()
    affordances = [_repair("non_translucent")]
    scores = {"0:repair_or_correct_construction": 10.0}
    pilot._apply_design_choice_policy(scores, affordances, _context(set()), is_request=False)
    assert scores["0:repair_or_correct_construction"] == 10.0

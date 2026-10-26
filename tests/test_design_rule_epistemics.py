"""Characterization of the Procedural design-choice rule (resolve_design_variant) against what the held DIK actually states.

Full, irrelevant and no knowledge behave as intended. The PARTIAL cases document a known epistemic over-grant of the any-of rule
(see Documentation/research/MITM_full_mission_feasibility.md): they pin the CURRENT behaviour so a later correction flips them on purpose.
The 'auditor reading' of which element is insufficient alone lives in the audit script, not in the engine.
"""
import csv
from pathlib import Path

import pytest

from modules.brain_provider import resolve_design_variant
from modules.construction_spec import load_construction_specs

TASK = Path(__file__).resolve().parents[1] / "config" / "tasks" / "mars_colony"
SPECS = load_construction_specs(TASK)
SLOTS = [(st, sp) for st, comps in SPECS.items() for sp in comps.values()]

# Auditor's reading: elements that, taken alone, do not state the whole requirement of the slot.
INSUFFICIENT_ALONE = {
    ("floor_wall_colour", "D_ARCH_FLOOR_SINGLE_COLOR"), ("floor_wall_colour", "D_ARCH_WALLS_CEILING_DIFF_COLOR"),
    ("airlock_opening", "D_ARCH_HOUSE_ENCLOSED"), ("soil_composition", "D_BOT_SOIL_BROWN_2X2"),
    ("soil_composition", "D_BOT_SOIL_GREEN_2X2"), ("water_stack", "D_ENG_WATERGEN_BLUE_ON_GRAY"),
}


def _pick(st, sp, held, key):
    allowed = [{"action_type": "continue_construction", "target_id": "p1", "design_slot": sp.slot_id, "design_option": o, "project_type": st} for o in sp.options]
    return resolve_design_variant(dict(allowed[0]), allowed, held, "mars_colony", key)["design_option"]


def _picks(st, sp, held, n=60):
    return {_pick(st, sp, held, f"agent{i}") for i in range(n)}


@pytest.mark.parametrize("st,sp", SLOTS, ids=lambda x: getattr(x, "slot_id", x))
def test_no_knowledge_spans_the_menu_including_noncompliant_options(st, sp):
    assert _picks(st, sp, set()) == set(sp.options)


@pytest.mark.parametrize("st,sp", SLOTS, ids=lambda x: getattr(x, "slot_id", x))
def test_irrelevant_knowledge_changes_nothing(st, sp):
    irrelevant = {"D_SHARED_BUILD_TYPES", "I_SHARED_PHASE_OBJECTIVES", "K_PHASE1_SUPPORT_TARGET"} | {e for s2, o in SLOTS if o.slot_id != sp.slot_id for e in o.requirement_elements if e not in sp.requirement_elements}
    assert all(_pick(st, sp, irrelevant, f"a{i}") == _pick(st, sp, set(), f"a{i}") for i in range(30))


@pytest.mark.parametrize("st,sp", SLOTS, ids=lambda x: getattr(x, "slot_id", x))
def test_each_element_that_states_the_whole_requirement_yields_only_compliant_choices(st, sp):
    full = [e for e in sp.requirement_elements if (sp.slot_id, e) not in INSUFFICIENT_ALONE]
    assert full, "every slot has at least one fully specifying element"
    for eid in full:
        assert _picks(st, sp, {eid}) <= set(sp.compliant)


@pytest.mark.parametrize("slot_id,eid", sorted(INSUFFICIENT_ALONE))
def test_partial_knowledge_currently_yields_compliant_choice_only_CHARACTERIZATION_OF_OVERGRANT(slot_id, eid):
    st, sp = next((s, p) for s, p in SLOTS if p.slot_id == slot_id)
    assert _picks(st, sp, {eid}) <= set(sp.compliant)  # unearned: the element alone leaves a non-compliant option licensed


def test_compound_requirements_need_both_halves_for_a_justified_choice():
    st, sp = next((s, p) for s, p in SLOTS if p.slot_id == "soil_composition")
    both = {"D_BOT_SOIL_BROWN_2X2", "D_BOT_SOIL_GREEN_2X2"}
    assert _picks(st, sp, both) <= set(sp.compliant)  # jointly they do state the whole requirement

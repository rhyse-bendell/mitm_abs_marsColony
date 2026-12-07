"""Characterization of the Procedural design-choice rule (resolve_design_variant) against what the held DIK actually states.

Full, irrelevant and no knowledge behave as intended. PARTIAL knowledge used to be an epistemic over-grant (the any-of rule handed a
holder of one half of a compound requirement the compliant answer; see Documentation/research/MITM_full_mission_feasibility.md).
Since the correction, ``construction_specs.csv`` declares per partial element which options it rules out, and the Pilot draws only
among the options its held elements leave open. INSUFFICIENT_ALONE below is the auditor's independent reading; the tests check the
task package agrees with it.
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


# Auditor's reading of what each insufficient element, alone, does exclude (from its wording in dik_elements.csv).
EXPECTED_RULED_OUT = {
    ("floor_wall_colour", "D_ARCH_FLOOR_SINGLE_COLOR"): {"mixed_floor"},
    ("floor_wall_colour", "D_ARCH_WALLS_CEILING_DIFF_COLOR"): {"single_solid_floor_walls_same"},
    ("airlock_opening", "D_ARCH_HOUSE_ENCLOSED"): {"no_opening"},  # enclosed = roofed with a point of egress (Rhyse), so it needs an opening but not its size
    ("soil_composition", "D_BOT_SOIL_BROWN_2X2"): {"green_plate_only"},
    ("soil_composition", "D_BOT_SOIL_GREEN_2X2"): {"brown_dirt_only"},
    ("water_stack", "D_ENG_WATERGEN_BLUE_ON_GRAY"): {"non_translucent"},
}


def test_the_task_package_declares_exactly_the_audited_partial_elements():
    declared = {(sp.slot_id, eid) for _st, sp in SLOTS for eid, _r in sp.partial_rules_out}
    assert declared == INSUFFICIENT_ALONE == set(EXPECTED_RULED_OUT)


@pytest.mark.parametrize("slot_id,eid", sorted(INSUFFICIENT_ALONE))
def test_partial_knowledge_leaves_exactly_the_options_it_does_not_rule_out(slot_id, eid):
    st, sp = next((s, p) for s, p in SLOTS if p.slot_id == slot_id)
    expected = set(sp.options) - EXPECTED_RULED_OUT[(slot_id, eid)]
    assert _picks(st, sp, {eid}, n=120) == expected
    assert not expected <= set(sp.compliant)  # partial knowledge no longer licenses only the compliant answer
    assert not sp.requirement_justified({eid})


def test_compound_requirements_need_both_halves_for_a_justified_choice():
    st, sp = next((s, p) for s, p in SLOTS if p.slot_id == "soil_composition")
    both = {"D_BOT_SOIL_BROWN_2X2", "D_BOT_SOIL_GREEN_2X2"}
    assert _picks(st, sp, both) <= set(sp.compliant)  # jointly they do state the whole requirement


def test_both_colour_rules_together_justify_the_compliant_floor_scheme():
    st, sp = next((s, p) for s, p in SLOTS if p.slot_id == "floor_wall_colour")
    both = {"D_ARCH_FLOOR_SINGLE_COLOR", "D_ARCH_WALLS_CEILING_DIFF_COLOR"}
    assert _picks(st, sp, both) == set(sp.compliant) and sp.requirement_justified(both)


def test_a_partial_element_cannot_rule_out_a_compliant_option(tmp_path):
    header = "structure_type,component,slot_id,label,options,compliant,requirement_elements,partial_elements,source\n"
    row = "house,c,s,l,a|b|c,a,E1|E2,E1>a,src\n"
    (tmp_path / "construction_specs.csv").write_text(header + row, encoding="utf-8")
    with pytest.raises(ValueError, match="cannot rule out a compliant option"):
        load_construction_specs(tmp_path)


def test_a_package_without_the_partial_column_treats_every_element_as_fully_specifying(tmp_path):
    header = "structure_type,component,slot_id,label,options,compliant,requirement_elements,source\n"
    row = "house,c,s,l,a|b|c,a,E1,src\n"
    (tmp_path / "construction_specs.csv").write_text(header + row, encoding="utf-8")
    sp = load_construction_specs(tmp_path)["house"]["c"]
    assert sp.options_consistent_with({"E1"}) == ("a",) and sp.options_consistent_with(set()) == ("a", "b", "c")

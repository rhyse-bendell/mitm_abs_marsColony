"""Task-condition layer: manipulable task demands (arrivals, capacities, resources) with Experimenter-Log needs."""

import pytest

from modules.support_accounting import load_support_model
from modules.task_condition import (
    TaskConditionError,
    apply_to_phases,
    apply_to_support_model,
    apply_to_task_model,
    load_condition_config,
    resolve_task_condition,
)
from modules.task_model import load_task_model

PARAMS = {"pile_a_quantity": 100, "pile_c_quantity": 100}


def _resolve(overrides=None):
    return resolve_task_condition(load_task_model("mars_colony"), load_support_model("mars_colony"), dict(PARAMS), overrides)


def _needs(cond, phase):
    return {k: v for k, v in cond["needs_by_phase"][phase].items() if not k.startswith("cumulative_")}


def test_defaults_reproduce_the_human_study_rubric_needs():
    cond = _resolve()
    assert cond["phases"]["phase1"]["civilians"] == 50 and cond["phases"]["phase1"]["VIPs"] == 0
    assert cond["phases"]["phase2"]["civilians"] == 30 and cond["phases"]["phase2"]["VIPs"] == 20
    assert _needs(cond, "phase1") == {"water_generators": 3, "civilian_living_space_blocks": 17, "vip_living_space_blocks": 0, "greenhouse_dirt_blocks": 10}
    assert _needs(cond, "phase2") == {"water_generators": 7, "civilian_living_space_blocks": 27, "vip_living_space_blocks": 10, "greenhouse_dirt_blocks": 26}
    assert cond["needs_by_phase"]["phase2"]["cumulative_civilians"] == 80
    assert cond["overridden"] == []


def test_overrides_change_needs_and_are_recorded():
    cond = _resolve({"phases": {"phase1": {"civilians": 20}}, "capacity": {"housing_civilians_per_unit": 4}})
    assert cond["overridden"] == ["capacity.housing_civilians_per_unit", "phases.phase1.civilians"]
    assert cond["needs_by_phase"]["phase1"]["civilian_living_space_blocks"] == 5
    assert cond["needs_by_phase"]["phase2"]["civilian_living_space_blocks"] == 13  # ceil(50/4)
    assert cond["sha1"] != _resolve()["sha1"]


@pytest.mark.parametrize("overrides", [
    {"bogus": {}},
    {"phases": {"phase9": {"civilians": 1}}},
    {"phases": {"phase1": {"colonists": 1}}},
    {"capacity": {"housing_civilians_per_unit": 0}},
    {"phases": {"phase1": {"civilians": -1}}},
    {"resources": {"pile_b_quantity": 5}},
])
def test_invalid_overrides_are_refused(overrides):
    with pytest.raises(TaskConditionError):
        _resolve(overrides)


def test_agents_learn_condition_numbers_only_through_rendered_dik_text():
    model = load_task_model("mars_colony")
    cond = resolve_task_condition(model, load_support_model("mars_colony"), dict(PARAMS), {"phases": {"phase2": {"civilians": 12, "VIPs": 4}}, "capacity": {"generator_output": 80}})
    apply_to_task_model(model, cond, load_condition_config("mars_colony"))
    assert "12 civilians and 4 VIPs" in model.dik_elements["D_SHARED_PHASE2_TARGET"].description
    assert "80 units" in model.dik_elements["D_ENG_WATERGEN_60_UNITS"].description
    phase2 = next(p for p in model.phases if p.phase_id == "phase2")
    assert phase2.colonist_manifest == {"civilians": 12, "VIPs": 4}


def test_default_condition_leaves_dik_text_unchanged():
    base = load_task_model("mars_colony")
    model = load_task_model("mars_colony")
    cond = resolve_task_condition(model, load_support_model("mars_colony"), dict(PARAMS), None)
    apply_to_task_model(model, cond, load_condition_config("mars_colony"))
    for element_id in load_condition_config("mars_colony")["dik_text_templates"]:
        assert model.dik_elements[element_id].description == base.dik_elements[element_id].description, element_id


def test_support_model_and_phases_take_the_condition():
    cond = _resolve({"capacity": {"generator_max_structures": 3, "soil_vips_per_unit": 1}, "phases": {"phase1": {"duration_minutes": 10}}})
    model = apply_to_support_model(load_support_model("mars_colony"), cond)
    assert model["water"]["max_supported_structures_per_generator"] == 3
    assert model["greenhouse"]["capacity_per_soil_unit"]["vips"] == 1
    phases = apply_to_phases([{"id": "phase1", "duration_minutes": 30, "required_structures": {"housing": {"civilians": 50, "VIPs": 0}}}], cond)
    assert phases[0]["duration_minutes"] == 10.0 and phases[0]["required_structures"]["housing"] == {"civilians": 50, "VIPs": 0}


def test_only_texts_stating_an_overridden_number_are_rerendered():
    base = load_task_model("mars_colony")
    model = load_task_model("mars_colony")
    cond = resolve_task_condition(model, load_support_model("mars_colony"), dict(PARAMS), {"phases": {"phase2": {"VIPs": 6}}})
    apply_to_task_model(model, cond, load_condition_config("mars_colony"))
    assert model.dik_elements["D_SHARED_PHASE1_TARGET"] == base.dik_elements["D_SHARED_PHASE1_TARGET"]
    assert "30 civilians and 6 VIPs" in model.dik_elements["D_SHARED_PHASE2_TARGET"].description

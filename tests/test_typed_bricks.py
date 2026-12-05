"""Typed bricks (task package v2): the Resource Split Printout as per-pile materials, consumed by the option a Pilot names."""

import pytest

from modules.brick_inventory import load_option_materials, load_typed_piles, materials_for
from modules.construction import ConstructionManager
from modules.controller_context import affordance_blockers
from modules.task_model import load_task_model


@pytest.fixture
def cm():
    manager = ConstructionManager(load_task_model("mars_colony"))
    manager.sites["site_b"].capacity = 8
    return manager


def _staged(cm, structure_type, **kwargs):
    pid, _ = cm.create_project("site_b", structure_type, **kwargs)
    cm.deliver_resource(pid, "bricks", cm.projects[pid]["required_resources"]["bricks"])
    return pid


def _carry(cm, pid, material, n, pile="pile_a"):
    for _ in range(n):
        assert cm.take_material_from_pile(pile, material)
        assert cm.deliver_material(pid, material)


def test_printout_piles_split_materials_across_the_bridge():
    piles = load_typed_piles("mars_colony")
    assert piles["pile_a"]["vip_floor"] == 42 and "vip_floor" not in piles["pile_c"]  # all pink on the start side
    assert piles["pile_a"]["food_line"] == 8 and "food_line" not in piles["pile_c"]  # all dark green on the start side
    assert (piles["pile_a"]["soil_dirt"], piles["pile_c"]["soil_dirt"]) == (10, 20)  # most dirt beyond the bridge
    assert piles["pile_a"]["water_body"] + piles["pile_c"]["water_body"] == 60


def test_option_materials_scale_with_size_where_they_should():
    table = load_option_materials("mars_colony")
    assert materials_for(table, "greenhouse", "soil_composition", "brown_dirt_and_green_plate", 4) == {"soil_dirt": 4, "soil_grass": 4}
    assert materials_for(table, "water_generator", "water_stack", "two_by_two_translucent_blue_two_high", 3) == {"water_body": 8}
    assert materials_for(table, "greenhouse", "cover", "no_cover", 2) == {}


def test_a_step_waits_for_the_named_options_material_and_then_consumes_it(cm):
    pid = _staged(cm, "greenhouse", size_units=2)
    assert cm.execute_build_step(pid, actor="A", intended_option="brown_dirt_and_green_plate")[:2] == (False, "materials_needed")
    assert cm.outstanding_materials(pid) == {"soil_dirt": 2, "soil_grass": 2}
    assert not cm.deliver_material(pid, "glass")  # not what the project waits on
    _carry(cm, pid, "soil_dirt", 2)
    _carry(cm, pid, "soil_grass", 2)
    assert not cm.deliver_material(pid, "soil_dirt")  # no over-delivery
    assert cm.execute_build_step(pid, actor="A", intended_option="brown_dirt_and_green_plate")[:2] == (True, "build_step_completed")
    assert cm.projects[pid]["materials_used"] == {"soil_dirt": 2, "soil_grass": 2} and cm.projects[pid]["material_need"] is None


def test_a_wrong_colour_uses_up_that_colour(cm):
    pid = _staged(cm, "food_connector")
    before = dict(cm.site_material_inventory["site_a"])
    assert cm.execute_build_step(pid, actor="A", intended_option="dark_blue")[1] == "materials_needed"
    _carry(cm, pid, "water_line", 1)
    assert cm.execute_build_step(pid, actor="A", intended_option="dark_blue")[0]
    after = cm.site_material_inventory["site_a"]
    assert after["water_line"] == before["water_line"] - 1 and after["food_line"] == before["food_line"]
    assert cm.projects[pid]["correct"] is False


def test_vip_floor_needs_pink_per_floor_unit_and_size_adds_bricks(cm):
    civ = _staged(cm, "house")
    vip = _staged(cm, "house", size_units=3, vip_floor=True)
    assert cm.projects[vip]["floor_units"] == 3 and cm.projects[vip]["vip_floor"] is True
    assert cm.projects[vip]["required_resources"]["bricks"] == cm.projects[civ]["required_resources"]["bricks"] + 2 * 5
    assert cm.execute_build_step(civ, actor="A", intended_option="single_solid_floor_walls_differ")[0]  # a civilian floor is structural bricks
    assert cm.execute_build_step(vip, actor="A", intended_option="single_solid_floor_walls_differ")[1] == "materials_needed"
    assert cm.outstanding_materials(vip) == {"vip_floor": 3}


def test_materials_are_conserved(cm):
    pid = _staged(cm, "greenhouse", size_units=2)
    cm.execute_build_step(pid, actor="A", intended_option="brown_dirt_and_green_plate")
    _carry(cm, pid, "soil_dirt", 1)
    summary = cm.materials_summary()
    for material in ("soil_dirt", "soil_grass"):
        initial = sum(s.get(material, 0) for s in summary["initial"].values())
        remaining = sum(s.get(material, 0) for s in summary["remaining"].values())
        assert initial == remaining + summary["used"].get(material, 0) + summary["staged_unused"].get(material, 0)


def test_an_option_whose_material_ran_out_is_stated_unavailable_not_selectable():
    assert affordance_blockers({"action_type": "continue_construction", "material_available": False, "materials_short": ["food_line"]}) == ["material_unavailable:food_line"]
    assert affordance_blockers({"action_type": "continue_construction", "materials_needed": {"food_line": 1}}) == []


def test_without_a_task_package_inventory_nothing_changes():
    manager = ConstructionManager()
    assert manager.typed_materials is False
    manager.sites["site_b"].capacity = 4
    pid, _ = manager.create_project("site_b", "greenhouse")
    assert manager.step_material_need(manager.projects[pid], "place_greenhouse_soil", "brown_dirt_and_green_plate") == {}

"""Cart model (task package v2): carts unload into a site's construction zone; projects there build from it; rework returns bricks."""

import pytest

from modules.action_schema import ExecutableActionType as A, format_cart_load, parse_cart_load, validate_action_args
from modules.construction import ConstructionManager
from modules.task_model import load_task_model


@pytest.fixture
def cm():
    manager = ConstructionManager(load_task_model("mars_colony"), parameters={"carry_capacity": 4})
    manager.sites["site_b"].capacity = 8
    return manager


def test_cart_load_args_round_trip_and_are_validated():
    assert parse_cart_load("glass:2,soil_dirt:1") == {"glass": 2, "soil_dirt": 1}
    assert format_cart_load({"glass": 2, "soil_dirt": 1}) == "glass:2,soil_dirt:1"
    assert validate_action_args(A.TRANSPORT_RESOURCES, {"load": "glass:2"}) == []
    assert validate_action_args(A.TRANSPORT_RESOURCES, {"load": "glass"}) == ["malformed_cart_load"]


def test_a_cart_load_is_capped_by_capacity_and_pile_and_kept_in_order(cm):
    pid, _ = cm.create_project("site_b", "greenhouse")
    assert cm.cart_load("pile_a", pid, {"glass": 3, "soil_dirt": 3}) == {"glass": 3, "soil_dirt": 1}
    assert cm.cart_load("pile_a", pid, {"vip_floor": 2}) == {"vip_floor": 2}  # bringing what nothing needs yet is allowed (stockpiling)
    assert cm.cart_load("pile_a", pid) == {"bricks": 4}  # no request: the structural bricks the project still needs


def test_unloaded_bricks_are_shared_by_the_sites_projects_and_drawn_when_building(cm):
    a, _ = cm.create_project("site_b", "food_connector")
    b, _ = cm.create_project("site_b", "water_connector")
    cm.unload_cart("site_b", {"bricks": 4})
    assert cm.projects[a]["build_ready"] and cm.projects[b]["build_ready"]  # both see the same 4 bricks in the zone
    cm.unload_cart("site_b", {"food_line": 1})
    assert cm.execute_build_step(a, actor="X", intended_option="dark_green")[:2] == (True, "build_step_completed")
    assert cm.site_stock_of("site_b", "bricks") == 0 and cm.site_stock_of("site_b", "food_line") == 0
    assert not cm.projects[b]["build_ready"]  # the first builder took them


def test_a_typed_step_takes_its_material_from_the_zone(cm):
    pid, _ = cm.create_project("site_b", "greenhouse", size_units=2)
    cm.unload_cart("site_b", {"bricks": cm.projects[pid]["required_resources"]["bricks"], "soil_dirt": 2})
    assert cm.execute_build_step(pid, actor="X", intended_option="brown_dirt_and_green_plate")[1] == "materials_needed"
    assert cm.outstanding_materials(pid) == {"soil_grass": 2}  # dirt is already in the zone
    cm.unload_cart("site_b", {"soil_grass": 2})
    assert cm.execute_build_step(pid, actor="X", intended_option="brown_dirt_and_green_plate")[0]
    assert cm.site_stock_of("site_b", "soil_dirt") == 0


def test_rework_returns_the_removed_bricks_to_the_zone(cm):
    pid, _ = cm.create_project("site_b", "food_connector")
    cm.unload_cart("site_b", {"bricks": 4, "water_line": 1})
    assert cm.execute_build_step(pid, actor="X", intended_option="dark_blue")[0]  # wrong colour
    cm.unload_cart("site_b", {"food_line": 1})
    assert cm.repair_specification(pid, slot_id="food_connector_colour", intended="dark_green", realized="dark_green", slipped=False, fidelity=1.0, actor="X")
    assert cm.site_stock_of("site_b", "water_line") == 1  # the dark blue piece came back off
    assert cm.projects[pid]["materials_used"] == {"water_line": 0, "food_line": 1}


def test_site_deficits_count_what_is_already_in_the_zone(cm):
    pid, _ = cm.create_project("site_b", "house")
    need = cm.projects[pid]["required_resources"]["bricks"]
    assert cm.site_deficits("site_b") == {"bricks": need}
    cm.unload_cart("site_b", {"bricks": 3})
    assert cm.site_deficits("site_b") == {"bricks": need - 3}


def test_size_is_limited_by_the_runs_setting():
    manager = ConstructionManager(load_task_model("mars_colony"), parameters={"max_size_units": 3})
    manager.sites["site_b"].capacity = 4
    pid, _ = manager.create_project("site_b", "house", size_units=10)
    assert manager.projects[pid]["floor_units"] == 3

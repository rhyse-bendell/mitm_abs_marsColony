"""Bounded build space, connector run cost and the 3-D brick log (modules/build_space.py)."""

import json

import pytest

from modules.build_space import ColonyLayout, footprint_size
from modules.colony_viewer import write_viewer
from modules.construction import ConstructionManager
from modules.task_model import load_task_model
from tests.construction_helpers import build_all_steps


@pytest.fixture
def cm():
    manager = ConstructionManager(load_task_model("mars_colony"), parameters={"carry_capacity": 4, "max_size_units": 6})
    manager.sites["site_b"].capacity = 40
    return manager


def _complete(cm, pid, **stock):
    cm.unload_cart(cm.projects[pid]["site_id"], {"bricks": 200, "food_line": 4, "water_line": 4, "soil_dirt": 12, "soil_grass": 12, "glass": 12,
                                                 "foundation": 4, "water_body": 12, "vip_floor": 12, **stock})
    results = build_all_steps(cm, pid, actor="X", sim_time=5.0)
    assert all(ok for ok, _r, _s in results), results
    return pid


def test_footprints_scale_with_size_and_keep_six_studs_apart(cm):
    assert footprint_size("house", 1) == (4, 4) and footprint_size("house", 6) == (8, 6) and footprint_size("water_generator") == (4, 4)
    assert footprint_size("greenhouse", 4) == (6, 4) and footprint_size("food_connector") is None
    ids = [cm.create_project("site_b", t)[0] for t in ("house", "water_generator", "greenhouse")]
    fps = [cm.projects[i]["footprint"] for i in ids]
    for i, a in enumerate(fps):
        for b in fps[i + 1:]:
            gap_x = max(b["x"] - (a["x"] + a["w"]), a["x"] - (b["x"] + b["w"]))
            gap_y = max(b["y"] - (a["y"] + a["d"]), a["y"] - (b["y"] + b["d"]))
            assert max(gap_x, gap_y) >= 6
    connector, _ = cm.create_project("site_b", "water_connector")
    assert cm.projects[connector]["footprint"] is None  # a connector is only its runs


def test_a_full_plate_refuses_new_structures_and_shrinks_oversized_ones(cm):
    made = []
    while True:
        pid, status = cm.create_project("site_b", "house", size_units=6)
        if pid is None:
            break
        made.append(pid)
    assert status == "site_space_exhausted"
    assert any(cm.projects[p].get("size_clamped_by_space_from") == 6 for p in made) or len(made) >= 9
    legal, blockers, _ = cm.check_start("site_b", "house")
    assert not legal and blockers == ["site_space_exhausted"]
    assert cm.check_start("site_b", "food_connector")[0]  # connectors take no plot


def test_size_cap_defaults_to_six_units():
    manager = ConstructionManager(load_task_model("mars_colony"))
    pid, _ = manager.create_project("site_b", "greenhouse", size_units=12)
    assert manager.projects[pid]["size_units"] == 6


def test_connector_ports_are_four_studs_apart():
    layout = ColonyLayout(site_ids={"site_b"})
    layout.reserve("g", "site_b", "water_generator", 1)
    ports = layout.ports("g")
    assert len(ports) == 4
    assert all(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) >= 16 for i, a in enumerate(ports) for b in ports[i + 1:])


def test_a_link_costs_connector_bricks_by_run_length(cm):
    gen = _complete(cm, cm.create_project("site_b", "water_generator")[0])
    house = _complete(cm, cm.create_project("site_b", "house")[0])
    wc = _complete(cm, cm.create_project("site_b", "water_connector")[0])
    run, blocker = cm._plan_link_run(cm.projects[wc], gen, house)
    assert blocker is None
    plan, material, _colour, charged = run
    assert material == "water_line" and charged and plan["run_units"] == -(-plan["run_studs"] // 4) and plan["run_studs"] >= 6
    before = cm.material_stock("water_line") + cm.site_stock_of("site_b", "water_line")
    assert cm.attach_connector(wc, from_project_id=gen, to_project_id=house, actor="E", sim_time=9.0) == (True, "attached")
    after = cm.material_stock("water_line") + cm.site_stock_of("site_b", "water_line")
    assert before - after == plan["run_units"]
    link = cm.projects[wc]["connections"][-1]
    assert link["run_units"] == plan["run_units"] and link["run_material"] == "water_line"
    runs = [b for b in cm.layout.bricks.values() if b["part"] == "connector_run"]
    assert sum(b["sx"] * b["sy"] for b in runs) == plan["run_studs"]


def test_a_link_without_enough_connector_bricks_is_not_legal(cm):
    gen = _complete(cm, cm.create_project("site_b", "water_generator")[0])
    house = _complete(cm, cm.create_project("site_b", "house")[0])
    wc = _complete(cm, cm.create_project("site_b", "water_connector")[0])
    for pile in cm.resource_nodes:
        cm.site_material_inventory[cm.resource_nodes[pile].site_id]["water_line"] = 0
    cm.site_stock["site_b"]["water_line"] = 0
    legal, blockers = cm.check_connection(wc, gen, house)
    assert not legal and blockers == ["connector_run_materials_insufficient"]
    assert cm.attach_connector(wc, from_project_id=gen, to_project_id=house) == (False, "connector_run_materials_insufficient")


def test_house_bricks_follow_the_realised_options_and_rework_is_logged(cm):
    pid = _complete(cm, cm.create_project("site_b", "house")[0])
    bricks = [b for b in cm.layout.bricks.values() if b["project_id"] == pid]
    parts = {b["part"] for b in bricks}
    assert parts == {"floor", "wall", "roof"}
    roof_z = {b["z"] for b in bricks if b["part"] == "roof"}
    assert roof_z == {9}  # floor layer + 2 bricks of headroom, 3 plates per brick
    fp = cm.projects[pid]["footprint"]
    for b in bricks:
        assert fp["x"] <= b["x"] and b["x"] + b["sx"] <= fp["x"] + fp["w"] and fp["y"] <= b["y"] and b["y"] + b["sy"] <= fp["y"] + fp["d"]
    walls_before = sum(b["sx"] * b["sy"] for b in bricks if b["part"] == "wall")
    n_events = len(cm.layout.events)
    cm.repair_specification(pid, slot_id="airlock_opening", intended="no_opening", realized="no_opening", slipped=False, fidelity=1.0, actor="A", sim_time=20.0)
    walls_after = sum(b["sx"] * b["sy"] for b in cm.layout.bricks.values() if b["project_id"] == pid and b["part"] == "wall")
    assert walls_after == walls_before + 2  # the 2-stud airlock gap is bricked up
    new = cm.layout.events[n_events:]
    assert {e["op"] for e in new} <= {"place", "remove"} and any(e["op"] == "place" for e in new) and all(e["t"] == 20.0 for e in new)


def test_bridge_deck_bricks_follow_delivery(cm):
    cm.build_bridge_bc(quantity=10)
    half = [b for b in cm.layout.bricks.values() if b["part"] == "bridge_deck"]
    cm.build_bridge_bc(quantity=10)
    full = [b for b in cm.layout.bricks.values() if b["part"] == "bridge_deck"]
    assert 0 < len(half) < len(full)


def test_build_space_can_be_switched_off():
    manager = ConstructionManager(load_task_model("mars_colony"), parameters={"build_space": {"enabled": False}})
    pid, _ = manager.create_project("site_b", "house")
    assert manager.layout is None and "footprint" not in manager.projects[pid]


def test_viewer_is_self_contained_html(cm, tmp_path):
    _complete(cm, cm.create_project("site_b", "water_generator")[0])
    path = write_viewer(cm.layout.snapshot(cm.projects), cm.layout.events, tmp_path / "v.html", title="t")
    html = path.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "http" not in html.split("<script>")[1]
    data = json.loads(html.split("const DATA = ")[1].split(";\n")[0])
    assert any(e["op"] == "place" and e["colour"] == "translucent_blue" for e in data["events"])

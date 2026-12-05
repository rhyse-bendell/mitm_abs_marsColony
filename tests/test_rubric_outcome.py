"""Experimenter-rubric outcome: only correct, validated structures count; errors are reported separately."""

from types import SimpleNamespace

from modules.construction_spec import SlotSpec
from modules.rubric_outcome import construction_errors, evaluate_rubric
from modules.support_accounting import load_support_model


def _structure(pid, ptype, valid=True, correct=True, **extra):
    return {"id": pid, "type": ptype, "status": "complete" if valid else "in_progress", "validated_complete": valid, "correct": correct, "connections": [], **extra}


def _connector(pid, support, pairs):
    links = [{"connection_id": f"{pid}:link:{i}", "connection_type": support, "from_project_id": a, "to_project_id": b} for i, (a, b) in enumerate(pairs)]
    return {"id": pid, "type": f"{support}_connector", "status": "complete", "validated_complete": True, "correct": True, "connections": links}


def _colony(*projects, slots=None):
    return SimpleNamespace(projects={p["id"]: p for p in projects}, connectors=[], project_slots=lambda project: (slots or {}).get(project.get("type"), []))


MODEL = load_support_model("mars_colony")


def test_counts_follow_it_has_to_be_right():
    colony = _colony(
        _structure("h1", "house", floor_units=4), _structure("h2", "house", floor_units=2, vip_floor=True),
        _structure("h3", "house", correct=False, floor_units=9), _structure("h4", "house", valid=False),
        _structure("gh1", "greenhouse", soil_units=6), _structure("gh2", "greenhouse", soil_units=4),
        _structure("g1", "water_generator"), _structure("g2", "water_generator"),
        _connector("wc", "water", [("g1", "gh1"), ("g1", "h1")]), _connector("fc", "food", [("gh1", "h1"), ("gh2", "h2")]),
    )
    out = evaluate_rubric(colony, MODEL, needs={"water_generators": 7, "civilian_living_space_blocks": 27, "vip_living_space_blocks": 10, "greenhouse_dirt_blocks": 26})
    assert out["counts"] == {"water_generators_built_connected": 1, "civilian_living_space_blocks": 4, "vip_living_space_blocks": 2, "greenhouse_dirt_blocks": 10}
    assert out["greenhouse_dirt_tiers"] == {"placed": 10, "in_covered_greenhouses": 10, "covered_and_watered": {"min": 6, "max": 6}}
    assert out["resource_connections"]["water"]["built"] == 2
    food = out["resource_connections"]["food"]
    assert food["built"] == 2 and food["functional"] == {"min": 1, "max": 1}  # gh2 has no water input
    assert food["soil_units_delivered"] == {"min": 6, "max": 6}  # value scales with greenhouse size
    assert out["proportion_of_need"]["civilian_living_space_blocks"] == round(4 / 27, 4)
    assert out["vip_floor_modelled"] is True


def test_a_watered_greenhouse_counts_toward_water_but_not_food_without_a_food_line():
    colony = _colony(_structure("gh", "greenhouse", soil_units=4), _structure("g1", "water_generator"), _connector("wc", "water", [("g1", "gh")]))
    out = evaluate_rubric(colony, MODEL)
    assert out["counts"]["greenhouse_dirt_blocks"] == 4
    assert out["resource_connections"]["water"]["functional"] == {"min": 1, "max": 1}
    assert out["resource_connections"]["food"] == {"built": 0, "functional": {"min": 0, "max": 0}, "soil_units_delivered": {"min": 0, "max": 0}}
    assert "proportion_of_need" not in out


def test_overconnected_generator_gives_a_dirt_range_not_a_winner():
    ghs = [_structure(f"gh{i}", "greenhouse", soil_units=2) for i in range(3)]
    colony = _colony(*ghs, _structure("g1", "water_generator"), _connector("wc", "water", [("g1", g["id"]) for g in ghs]))
    out = evaluate_rubric(colony, MODEL)
    assert out["counts"]["greenhouse_dirt_blocks"] == 6
    assert out["greenhouse_dirt_tiers"]["covered_and_watered"] == {"min": 0, "max": 6}
    assert out["counts"]["water_generators_built_connected"] == 1


def test_construction_errors_separate_knowledge_from_slip_and_track_repairs():
    spec = SlotSpec("house", "floor", "floor_colour", "Floor", ("ok", "bad"), frozenset({"ok"}), ("D_X",), "test")
    rec = lambda intended, realized: {"slot_id": "floor_colour", "intended": intended, "realized": realized}
    wrong_knowledge = _structure("h1", "house", correct=False, specification={"floor_colour": rec("bad", "bad")}, specification_log=[rec("bad", "bad")])
    slip_repaired = _structure("h2", "house", specification={"floor_colour": rec("ok", "ok")}, specification_log=[rec("ok", "bad"), rec("ok", "ok")], repair_count=1)
    slip_left = _structure("h3", "house", correct=False, specification={"floor_colour": rec("ok", "bad")}, specification_log=[rec("ok", "bad")])
    colony = _colony(wrong_knowledge, slip_repaired, slip_left, slots={"house": [({}, spec)]})
    errs = construction_errors(colony)
    assert errs["by_cause"] == {"knowledge": 1, "slip": 1}
    assert errs["errors_introduced"] == 3 and errs["errors_repaired"] == 1
    assert errs["structures_with_errors"] == 2 and errs["near_miss_structures"] == 2
    assert errs["structures_with_detected_errors"] == 1
    out = evaluate_rubric(colony, MODEL)
    assert out["counts"]["civilian_living_space_blocks"] == 1  # only the repaired, correct house counts


def test_dirt_counts_correctly_placed_soil_even_before_cover_or_water():
    soil = SlotSpec("greenhouse", "place_greenhouse_soil", "soil_composition", "Soil", ("brown_dirt_and_green_plate", "brown_dirt_only"), frozenset({"brown_dirt_and_green_plate"}), ("D_X",), "test")
    rec = lambda realized: {"soil_composition": {"slot_id": "soil_composition", "intended": realized, "realized": realized}}
    colony = _colony(
        _structure("gh1", "greenhouse", valid=False, soil_units=3, specification=rec("brown_dirt_and_green_plate")),  # no cover yet
        _structure("gh2", "greenhouse", valid=False, soil_units=5, specification=rec("brown_dirt_only")),  # wrong: no green plate
        _structure("gh3", "greenhouse", valid=False, soil_units=2),  # soil not placed yet
        slots={"greenhouse": [({}, soil)]},
    )
    out = evaluate_rubric(colony, MODEL, needs={"greenhouse_dirt_blocks": 6})
    assert out["counts"]["greenhouse_dirt_blocks"] == 3
    assert out["greenhouse_dirt_tiers"]["in_covered_greenhouses"] == 0
    assert out["proportion_of_need"]["greenhouse_dirt_blocks"] == 0.5

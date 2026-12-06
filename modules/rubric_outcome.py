"""Experimenter-rubric outcome: the four counts the Mars Colony Experimenter Log scores, plus resource connections and build errors.

Primary outcome of task package v2 (see the task package v2 spec). Read-only and deterministic: it reads the
construction state and the structural support report, and never changes anything.

Rubric columns (Experimenter Log -> simulator definition):

* Water Generators Built+Connected: validated generators with at least one water link to a validated structure.
* Civilian Housing Built+Covered: 2x2 living-space blocks (floor units) in validated houses whose floor is not VIP pink.
* VIP Housing Built+Covered: floor units in validated houses with a VIP (pink) floor.
* Greenhouse Dirt: dirt placed correctly (green plate on brown dirt), in soil units, whether or not the greenhouse is finished,
  covered or watered. Rhyse: the dirt count is its own foundational component; covering and water are separate counts
  (``greenhouse_dirt_tiers``) so progress on each interdependent part shows on its own.

"It has to be right": only validated structures count. Errors are reported separately (``construction_errors``), never credited.

Floor units / soil units per structure come from the project (``floor_units`` / ``soil_units``, set when structure size is
modelled) and otherwise from the support model's per-structure abstraction (1). VIP houses are those whose project carries
``vip_floor: True``; until the typed-brick model records floor colour, no house is VIP and the VIP count is 0 (reported as
``vip_floor_modelled: False``).

Water ranges: when a generator is connected to more structures than it can serve, the sources do not say which ones are served
(support_accounting), so dirt and functional-connection counts are reported as {min, max}.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from modules.support_accounting import UNDETERMINED_WATER, evaluate_structural_support


def _range(low, high):
    return {"min": low, "max": high}


def _units(project: Dict[str, Any], key: str, default: int) -> int:
    try:
        value = int(project.get(key, default) or default)
    except (TypeError, ValueError):
        value = default
    return max(0, value)


def construction_errors(construction) -> Dict[str, Any]:
    """Where construction went wrong, per structure and slot. Never affects the rubric counts."""
    specs_for = getattr(construction, "project_slots", None)
    rows: List[Dict[str, Any]] = []
    totals = {"structures_with_errors": 0, "near_miss_structures": 0, "slot_errors_final": 0, "by_cause": {"knowledge": 0, "slip": 0},
              "errors_introduced": 0, "errors_repaired": 0, "structures_with_detected_errors": 0}
    for pid in sorted(getattr(construction, "projects", {}) or {}):
        project = construction.projects[pid]
        if not isinstance(project, dict) or specs_for is None:
            continue
        slots = {sp.slot_id: sp for _step, sp in specs_for(project)}
        if not slots:
            continue
        final = project.get("specification") or {}
        slot_errors = []
        for slot_id, record in sorted(final.items()):
            spec = slots.get(slot_id)
            if spec is None or spec.is_compliant(record.get("realized")):
                continue
            cause = "knowledge" if not spec.is_compliant(record.get("intended")) else "slip"
            slot_errors.append({"slot_id": slot_id, "intended": record.get("intended"), "realized": record.get("realized"), "cause": cause})
            totals["by_cause"][cause] += 1
        introduced = repaired = 0
        last_bad = {}
        for record in project.get("specification_log") or []:
            spec = slots.get(record.get("slot_id"))
            if spec is None:
                continue
            bad = not spec.is_compliant(record.get("realized"))
            if bad and not last_bad.get(spec.slot_id):
                introduced += 1
            if not bad and last_bad.get(spec.slot_id):
                repaired += 1
            last_bad[spec.slot_id] = bad
        detected = bool(int(project.get("repair_count", 0) or 0) > 0 or (str(project.get("closure_status") or "") == "failed" and project.get("validation_attempted")))
        totals["errors_introduced"] += introduced
        totals["errors_repaired"] += repaired
        totals["slot_errors_final"] += len(slot_errors)
        if slot_errors:
            totals["structures_with_errors"] += 1
            if len(slot_errors) == 1:
                totals["near_miss_structures"] += 1
        if detected and (slot_errors or repaired):
            totals["structures_with_detected_errors"] += 1
        if slot_errors or introduced:
            rows.append({"project_id": pid, "type": project.get("type"), "status": project.get("status"), "validated": bool(project.get("validated_complete")),
                         "slot_errors": slot_errors, "errors_introduced": introduced, "errors_repaired": repaired, "error_detected": detected})
    return {**totals, "structures": rows}


def evaluate_rubric(construction, support_model: Dict[str, Any], needs: Optional[Dict[str, int]] = None, support_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    report = support_report or evaluate_structural_support(construction, support_model)
    projects = getattr(construction, "projects", {}) or {}
    floor_default = int(support_model.get("housing", {}).get("floorspace_units_per_structure", 1) or 1)
    soil_default = int(support_model.get("greenhouse", {}).get("soil_units_per_structure", 1) or 1)

    housing_ids = _validated_ids(projects, support_model, "housing")
    greenhouse_ids = _validated_ids(projects, support_model, "greenhouse")
    generator_rows = report.get("water", {}).get("generators", []) or []

    civ_blocks = sum(_units(projects[h], "floor_units", floor_default) for h in housing_ids if not projects[h].get("vip_floor"))
    vip_blocks = sum(_units(projects[h], "floor_units", floor_default) for h in housing_ids if projects[h].get("vip_floor"))
    generators_connected = sum(1 for g in generator_rows if g.get("connection_count", 0) > 0)

    greenhouse_rows = {r["greenhouse"]: r for r in report.get("food", {}).get("greenhouses", []) or []}
    dirt_placed = sum(_units(projects[gh], "soil_units", soil_default) for gh in _dirt_placed_ids(construction, projects, support_model))
    dirt_covered = sum(_units(projects[gh], "soil_units", soil_default) for gh in greenhouse_ids)
    dirt_min = dirt_max = 0
    for gh in greenhouse_ids:
        state = (greenhouse_rows.get(gh) or {}).get("water")
        soil = _units(projects[gh], "soil_units", soil_default)
        if state == "served":
            dirt_min += soil
            dirt_max += soil
        elif state == UNDETERMINED_WATER:
            dirt_max += soil

    # resource connections (inputs/outputs)
    water_built = sum(int(g.get("connection_count", 0) or 0) for g in generator_rows)
    water_functional_min = sum(int(g.get("service_slots", 0) or 0) if g.get("allocation_determined") else 0 for g in generator_rows)
    water_functional_max = sum(int(g.get("service_slots", 0) or 0) for g in generator_rows)
    food_built = food_fun_min = food_fun_max = 0
    food_value_min = food_value_max = 0
    for gh, row in greenhouse_rows.items():
        feeds = row.get("housing_connected") or []
        soil = _units(projects.get(gh, {}), "soil_units", soil_default)
        food_built += len(feeds)
        if row.get("water") == "served":
            food_fun_min += len(feeds)
            food_value_min += soil * len(feeds)
        if row.get("water") in ("served", UNDETERMINED_WATER):
            food_fun_max += len(feeds)
            food_value_max += soil * len(feeds)

    counts = {
        "water_generators_built_connected": generators_connected,
        "civilian_living_space_blocks": civ_blocks,
        "vip_living_space_blocks": vip_blocks,
        "greenhouse_dirt_blocks": dirt_placed,
    }
    result = {
        "schema": "experimenter_rubric/1",
        "counts": counts,
        "needs": dict(needs or {}),
        "greenhouse_dirt_tiers": {"placed": dirt_placed, "in_covered_greenhouses": dirt_covered, "covered_and_watered": _range(dirt_min, dirt_max)},
        "resource_connections": {
            "water": {"built": water_built, "functional": _range(water_functional_min, water_functional_max)},
            "food": {"built": food_built, "functional": _range(food_fun_min, food_fun_max), "soil_units_delivered": _range(food_value_min, food_value_max)},
        },
        "vip_floor_modelled": any("vip_floor" in (p or {}) for p in projects.values() if isinstance(p, dict)),
        "construction_errors": construction_errors(construction),
    }
    if needs:
        result["proportion_of_need"] = {
            "water_generators": _ratio(generators_connected, needs.get("water_generators")),
            "civilian_living_space_blocks": _ratio(civ_blocks, needs.get("civilian_living_space_blocks")),
            "vip_living_space_blocks": _ratio(vip_blocks, needs.get("vip_living_space_blocks")),
            "greenhouse_dirt_blocks": _ratio(dirt_placed, needs.get("greenhouse_dirt_blocks")),
        }
    return result


def _ratio(value, need):
    if not need:
        return None
    return round(float(value) / float(need), 4)


def _validated_ids(projects, support_model, kind) -> List[str]:
    types = {t for t in (support_model.get("structure_types", {}) or {}).get(kind, [])}
    return sorted(pid for pid, p in projects.items() if isinstance(p, dict) and str(p.get("type") or "").strip().lower() in types
                  and p.get("validated_complete") and p.get("correct", True) is not False)


def _dirt_placed_ids(construction, projects, support_model) -> List[str]:
    """Greenhouses whose soil step was built with the correct composition. Without a modelled soil slot, a correct validated greenhouse."""
    types = set((support_model.get("structure_types", {}) or {}).get("greenhouse", []))
    slots_for = getattr(construction, "project_slots", None)
    placed = []
    for pid, p in sorted(projects.items()):
        if not isinstance(p, dict) or str(p.get("type") or "").strip().lower() not in types:
            continue
        soil_specs = [sp for _step, sp in (slots_for(p) if slots_for else []) if sp.component == "place_greenhouse_soil"]
        if soil_specs:
            record = (p.get("specification") or {}).get(soil_specs[0].slot_id)
            if record is not None and soil_specs[0].is_compliant(record.get("realized")):
                placed.append(pid)
        elif p.get("validated_complete") and p.get("correct", True) is not False:
            placed.append(pid)
    return placed

"""Run-level task condition: the task-demand factors an experiment may manipulate.

Task demands (how many colonists arrive in each phase, how long each phase lasts, how many colonists a unit of floorspace,
soil or water supports, how many structures a generator can serve, and how many bricks each pile holds) are experimental
factors, not constants. This module resolves them ONCE per run from

1. the task package defaults (``phase_definitions.csv``, ``support_model.json``, ``construction_parameters.json``), then
2. a run-level override ``experimental_settings['task_condition']`` (CLI ``--task-condition``, condition JSON, GUI),

and applies the result to the run: phase manifests and durations, the support model the evaluators read, pile quantities,
and the TEXT of the DIK elements that state those numbers (``task_condition.json`` -> ``dik_text_templates``), so agents
learn the manipulated values only by reading their sources, exactly as before.

Override shape (every key optional)::

    {"phases": {"phase2": {"civilians": 40, "VIPs": 20, "duration_minutes": 20}},
     "capacity": {"housing_civilians_per_unit": 3, "housing_vips_per_unit": 2,
                  "soil_civilians_per_unit": 5, "soil_vips_per_unit": 2,
                  "generator_output": 60, "generator_max_structures": 2},
     "resources": {"pile_a_quantity": 100, "pile_c_quantity": 100}}

Unknown keys are refused so a typo cannot silently leave a default in place.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import string
import math
from pathlib import Path
from typing import Any, Dict, Optional

TASKS_ROOT = Path(__file__).resolve().parents[1] / "config" / "tasks"
CONDITION_FILE = "task_condition.json"
SCHEMA = "task_condition/1"

CAPACITY_KEYS = (
    "housing_civilians_per_unit",
    "housing_vips_per_unit",
    "soil_civilians_per_unit",
    "soil_vips_per_unit",
    "generator_output",
    "generator_max_structures",
)
PHASE_KEYS = ("civilians", "VIPs", "duration_minutes")
RESOURCE_KEYS = ("pile_a_quantity", "pile_c_quantity", "carry_capacity", "max_size_units")


class TaskConditionError(ValueError):
    pass


def load_condition_config(task_id: str = "mars_colony") -> Dict[str, Any]:
    path = TASKS_ROOT / str(task_id) / CONDITION_FILE
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _water_per(model: Dict[str, Any], unit: str) -> Optional[float]:
    for atom in (model.get("water") or {}).get("demand_atoms", []) or []:
        if atom.get("unit") == unit and atom.get("count"):
            return float(atom["water"]) / float(atom["count"])
    return None


def _defaults(task_model, support_model: Dict[str, Any], construction_parameters: Dict[str, Any]) -> Dict[str, Any]:
    phases = {}
    for p in getattr(task_model, "phases", []) or []:
        manifest = dict(p.colonist_manifest or {})
        phases[p.phase_id] = {
            "civilians": int(manifest.get("civilians", 0) or 0),
            "VIPs": int(manifest.get("VIPs", 0) or 0),
            "duration_minutes": float(p.duration_minutes),
        }
    housing = (support_model.get("housing") or {}).get("capacity_per_floorspace_unit", {}) or {}
    soil = (support_model.get("greenhouse") or {}).get("capacity_per_soil_unit", {}) or {}
    water = support_model.get("water") or {}
    capacity = {
        "housing_civilians_per_unit": housing.get("civilians"),
        "housing_vips_per_unit": housing.get("vips"),
        "soil_civilians_per_unit": soil.get("civilians"),
        "soil_vips_per_unit": soil.get("vips"),
        "generator_output": water.get("output_per_generator"),
        "generator_max_structures": water.get("max_supported_structures_per_generator"),
    }
    resources = {k: construction_parameters.get(k) for k in RESOURCE_KEYS if k in construction_parameters}
    materials = _material_defaults(task_model)
    # Package-level stock adjustments over the printout (construction_parameters.json -> default_material_stock), e.g. extra connector
    # bricks because link runs cost bricks by length (modules/build_space.py). A run's task_condition.materials.stock still overrides.
    for pile_id, mats in (construction_parameters.get("default_material_stock") or {}).items():
        if pile_id in (materials.get("stock") or {}):
            materials["stock"][pile_id].update({m: int(q) for m, q in mats.items()})
    return {"phases": phases, "capacity": capacity, "resources": resources, "materials": materials}


def _material_defaults(task_model) -> Dict[str, Any]:
    """Typed-brick defaults from the task package (Resource Split Printout): stock per pile and units each option uses."""
    from modules.brick_inventory import STRUCTURAL, load_option_materials, load_typed_piles

    base = getattr(task_model, "base_path", None)
    piles = load_typed_piles(base_path=base) if base else None
    if not piles:
        return {}
    stock = {pid: {m: q for m, q in mats.items() if m != STRUCTURAL} for pid, mats in piles.items()}
    option_units: Dict[str, Any] = {}
    for (stype, slot, option), rows in sorted(load_option_materials(base_path=base).items()):
        option_units.setdefault(stype, {}).setdefault(slot, {})[option] = {r["material"]: r["units"] for r in rows}
    return {"stock": stock, "option_units": option_units}


def _apply_material_overrides(resolved: Dict[str, Any], given: Dict[str, Any], overridden: list) -> None:
    """materials.stock.<pile>.<material> = units (0 = none) and materials.option_units.<type>.<slot>.<option>.<material> = units."""
    _check_keys("materials", given, ("stock", "option_units"))
    defaults = resolved.get("materials") or {}
    if not defaults:
        raise TaskConditionError("task_condition.materials: this task package has no typed inventory")
    known_materials = {m for mats in defaults["stock"].values() for m in mats} | {
        m for slots in defaults["option_units"].values() for opts in slots.values() for mats in opts.values() for m in mats}
    for pile_id, mats in (given.get("stock") or {}).items():
        if pile_id not in defaults["stock"]:
            raise TaskConditionError(f"task_condition.materials.stock: unknown pile {pile_id!r}; known: {sorted(defaults['stock'])}")
        for material, units in (mats or {}).items():
            if material not in known_materials:
                raise TaskConditionError(f"task_condition.materials.stock.{pile_id}: unknown material {material!r}; known: {sorted(known_materials)}")
            if int(units) < 0:
                raise TaskConditionError(f"task_condition.materials.stock.{pile_id}.{material} must be >= 0")
            defaults["stock"][pile_id][material] = int(units)
            overridden.append(f"materials.stock.{pile_id}.{material}")
    for stype, slots in (given.get("option_units") or {}).items():
        for slot, options in (slots or {}).items():
            for option, mats in (options or {}).items():
                for material, units in (mats or {}).items():
                    if material not in known_materials:
                        raise TaskConditionError(f"task_condition.materials.option_units: unknown material {material!r}")
                    if int(units) < 0:
                        raise TaskConditionError(f"task_condition.materials.option_units.{stype}.{slot}.{option}.{material} must be >= 0")
                    defaults["option_units"].setdefault(stype, {}).setdefault(slot, {}).setdefault(option, {})[material] = int(units)
                    overridden.append(f"materials.option_units.{stype}.{slot}.{option}.{material}")


def _check_keys(section: str, given: Dict[str, Any], allowed) -> None:
    unknown = sorted(set(given) - set(allowed))
    if unknown:
        raise TaskConditionError(f"task_condition.{section}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def resolve_task_condition(task_model, support_model: Dict[str, Any], construction_parameters: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return the resolved condition (defaults + overrides) with its provenance and derived rubric needs."""
    overrides = dict(overrides or {})
    _check_keys("", overrides, ("phases", "capacity", "resources", "materials"))
    defaults = _defaults(task_model, support_model or {}, construction_parameters or {})
    resolved = copy.deepcopy(defaults)
    overridden = []
    for phase_id, values in (overrides.get("phases") or {}).items():
        if phase_id not in resolved["phases"]:
            raise TaskConditionError(f"task_condition.phases: unknown phase {phase_id!r}; known: {sorted(resolved['phases'])}")
        _check_keys(f"phases.{phase_id}", values or {}, PHASE_KEYS)
        for key, value in (values or {}).items():
            number = float(value) if key == "duration_minutes" else int(value)
            if number < 0:
                raise TaskConditionError(f"task_condition.phases.{phase_id}.{key} must be >= 0")
            resolved["phases"][phase_id][key] = number
            overridden.append(f"phases.{phase_id}.{key}")
    for section, allowed in (("capacity", CAPACITY_KEYS), ("resources", RESOURCE_KEYS)):
        given = overrides.get(section) or {}
        _check_keys(section, given, allowed)
        for key, value in given.items():
            number = int(value)
            if number <= 0 and section == "capacity":
                raise TaskConditionError(f"task_condition.capacity.{key} must be > 0")
            if number < 0:
                raise TaskConditionError(f"task_condition.{section}.{key} must be >= 0")
            resolved[section][key] = number
            overridden.append(f"{section}.{key}")
    if overrides.get("materials"):
        _apply_material_overrides(resolved, overrides["materials"], overridden)
    resolved["schema"] = SCHEMA
    resolved["overridden"] = sorted(overridden)
    resolved["needs_by_phase"] = rubric_needs_by_phase(resolved, support_model or {})
    resolved["sha1"] = hashlib.sha1(json.dumps({k: resolved.get(k) for k in ("phases", "capacity", "resources", "materials")}, sort_keys=True).encode()).hexdigest()[:12]
    return resolved


def rubric_needs_by_phase(condition: Dict[str, Any], support_model: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    """Experimenter-Log "Total Needed" values, cumulative over phases (default: P1 needs for 50/0, P2 needs for 80/20)."""
    cap = condition["capacity"]
    output = float(cap["generator_output"])
    water_civ = _water_per(support_model, "civilians") or 2.0
    water_vip = _water_per(support_model, "vips") or 3.0
    water_soil = _water_per(support_model, "soil_blocks") or 6.0
    needs = {}
    civ = vip = 0
    for phase_id, phase in condition["phases"].items():
        civ += int(phase["civilians"])
        vip += int(phase["VIPs"])
        soil_need = math.ceil(civ / cap["soil_civilians_per_unit"]) + math.ceil(vip / cap["soil_vips_per_unit"])
        water_need = civ * water_civ + vip * water_vip + soil_need * water_soil
        needs[phase_id] = {
            "cumulative_civilians": civ,
            "cumulative_vips": vip,
            "water_generators": math.ceil(round(water_need / output, 9)) if output else 0,
            "civilian_living_space_blocks": math.ceil(civ / cap["housing_civilians_per_unit"]),
            "vip_living_space_blocks": math.ceil(vip / cap["housing_vips_per_unit"]),
            "greenhouse_dirt_blocks": soil_need,
        }
    return needs


def apply_to_support_model(support_model: Dict[str, Any], condition: Dict[str, Any]) -> Dict[str, Any]:
    model = copy.deepcopy(support_model)
    cap = condition["capacity"]
    model.setdefault("housing", {}).setdefault("capacity_per_floorspace_unit", {}).update({"civilians": cap["housing_civilians_per_unit"], "vips": cap["housing_vips_per_unit"]})
    model.setdefault("greenhouse", {}).setdefault("capacity_per_soil_unit", {}).update({"civilians": cap["soil_civilians_per_unit"], "vips": cap["soil_vips_per_unit"]})
    model.setdefault("water", {}).update({"output_per_generator": cap["generator_output"], "max_supported_structures_per_generator": cap["generator_max_structures"]})
    model["task_condition_sha1"] = condition.get("sha1")
    return model


def apply_to_phases(phases, condition: Dict[str, Any]):
    """Return the phase dicts SimulationState passes to the Environment, with the condition's arrivals and durations."""
    updated = []
    for phase in phases or []:
        phase = dict(phase)
        values = condition["phases"].get(phase.get("id"))
        if values:
            manifest = {"civilians": int(values["civilians"]), "VIPs": int(values["VIPs"])}
            phase["colonist_manifest"] = manifest
            phase["duration_minutes"] = float(values["duration_minutes"])
            required = dict(phase.get("required_structures") or {})
            if "housing" in required:
                required["housing"] = dict(manifest)
            phase["required_structures"] = required
        updated.append(phase)
    return updated


def apply_to_task_model(task_model, condition: Dict[str, Any], config: Dict[str, Any]) -> None:
    """Rewrite phase definitions and the DIK texts that state condition numbers (in place on the run's TaskModel)."""
    phases = []
    for p in task_model.phases:
        values = condition["phases"].get(p.phase_id)
        if values:
            manifest = {"civilians": int(values["civilians"]), "VIPs": int(values["VIPs"])}
            required = dict(p.required_structures or {})
            if "housing" in required:
                required["housing"] = dict(manifest)
            p = dataclasses.replace(p, colonist_manifest=manifest, duration_minutes=float(values["duration_minutes"]), required_structures=required)
        phases.append(p)
    task_model.phases = phases
    fields = template_fields(condition)
    changed = _overridden_fields(condition)
    for element_id, template in (config.get("dik_text_templates") or {}).items():
        element = task_model.dik_elements.get(element_id)
        if element is None:
            continue
        # Only texts that state an overridden number are re-rendered, so every other DIK text stays byte-identical to the task package
        # (prompt wording is not a hidden difference between conditions).
        used = {name for text in template.values() for _lit, name, _spec, _conv in string.Formatter().parse(str(text)) if name}
        if not used & changed:
            continue
        changes = {k: str(v).format(**fields) for k, v in template.items() if k in ("label", "description")}
        task_model.dik_elements[element_id] = dataclasses.replace(element, **changes)


def _overridden_fields(condition: Dict[str, Any]) -> set:
    names = set()
    for path in condition.get("overridden") or []:
        parts = path.split(".")
        if parts[0] == "phases":
            names.add(f"{parts[1]}_{'vips' if parts[2] == 'VIPs' else parts[2]}")
        else:
            names.add(parts[-1])
    return names


def template_fields(condition: Dict[str, Any]) -> Dict[str, Any]:
    fields = dict(condition["capacity"])
    for phase_id, values in condition["phases"].items():
        fields[f"{phase_id}_civilians"] = values["civilians"]
        fields[f"{phase_id}_vips"] = values["VIPs"]
        fields[f"{phase_id}_duration_minutes"] = values["duration_minutes"]
    return fields

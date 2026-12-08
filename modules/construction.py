# File: modules/construction.py

"""Authoritative construction lifecycle manager.

Construction in this simulator is both physical and epistemic. Projects track
material delivery, build progress, rule/evidence support, support connectors
(food/water), and validation status. A structure is only complete when lifecycle
checks pass, not merely when materials arrive.

For readers: follow create_project -> deliver_resource -> execute_build_step ->
support/validation helpers. Canonical task rules live in
config/tasks/mars_colony/CANONICAL_TASK_TRUTH.md.
"""


from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Dict, List, Optional, Tuple

from modules.build_space import footprint_size
from modules.task_model import normalize_rule_token


@dataclass
class ConstructionSite:
    site_id: str
    label: str
    position: Tuple[float, float]
    capacity: int
    buildable: bool
    started_structures: List[str] = field(default_factory=list)


@dataclass
class ResourcePile:
    pile_id: str
    site_id: str
    position: Tuple[float, float]
    quantity: int
    max_quantity: int


@dataclass
class BridgeState:
    bridge_id: str
    start_site_id: str
    end_site_id: str
    status: str
    delivered_resources: int
    required_resources: int


class ConstructionManager:
    """Authoritative project lifecycle state machine for construction work.

    Tracks physical progress and epistemic support together, including connectors
    required for house-level functional completion.
    """
    LOGGER = logging.getLogger(__name__)
    DEFAULT_PARAMETERS = {
        "pile_a_quantity": 100,
        "pile_c_quantity": 100,
        "housing_cost": 10,
        "greenhouse_cost": 10,
        "water_generator_cost": 10,
        "bridge_bc_cost": 20,
        "site_a_capacity": 0,
        "site_b_capacity": 8,
        "site_c_capacity": 16,
        "move_time_per_unit": 4,
        "carry_capacity": 1,
        "max_size_units": 6,
    }
    STRUCTURE_STYLE_MAP = {
        "house": {"symbol": "square", "color": "#c6362f"},
        "housing": {"symbol": "square", "color": "#c6362f"},
        "greenhouse": {"symbol": "square", "color": "#2f8f46"},
        "water_generator": {"symbol": "square", "color": "#2f6fbf"},
    }
    PROJECT_TO_SITE = {
        "Build_Site_A": "site_a",
        "Build_Site_B": "site_b",
        "Build_Site_C": "site_c",
    }
    LEGACY_PROJECT_TO_SITE = {
        "Build_Table_A": "site_a",
        "Build_Table_B": "site_b",
        "Build_Table_C": "site_c",
    }
    SITE_TO_BUILD_TARGET = {
        "site_a": "Build_Site_A",
        "site_b": "Build_Site_B",
        "site_c": "Build_Site_C",
    }
    DEFAULT_SITE_DEFINITIONS = {
        "site_a": {"label": "Site A", "position": (6.5, 3.4), "capacity_parameter": "site_a_capacity", "buildable": True},
        "site_b": {"label": "Site B", "position": (5.0, 4.4), "capacity_parameter": "site_b_capacity", "buildable": True},
        "site_c": {"label": "Site C", "position": (3.5, 3.4), "capacity_parameter": "site_c_capacity", "buildable": False, "buildable_when_bridge_complete": "bridge_bc"},
    }

    def __init__(self, task_model=None, parameters: Optional[Dict] = None):
        self.task_model = task_model
        self.parameters = dict(self.DEFAULT_PARAMETERS)
        if isinstance(parameters, dict):
            self.parameters.update(parameters)

        self.site_definitions = self._load_site_definitions()
        self.sites = self._build_sites()
        self.resource_nodes = {
            "pile_a": ResourcePile("pile_a", "site_a", (7.25, 3.7), int(self.parameters["pile_a_quantity"]), int(self.parameters["pile_a_quantity"])),
            "pile_c": ResourcePile("pile_c", "site_c", (2.75, 3.65), int(self.parameters["pile_c_quantity"]), int(self.parameters["pile_c_quantity"])),
        }
        self.site_resource_inventory = {site_id: 0 for site_id in self.sites}
        self.site_resource_inventory["site_a"] = self.resource_nodes["pile_a"].quantity
        self.site_resource_inventory["site_c"] = self.resource_nodes["pile_c"].quantity
        self.bridges = {
            "bridge_ab": BridgeState("bridge_ab", "site_a", "site_b", "complete", 0, 0),
            "bridge_bc": BridgeState("bridge_bc", "site_b", "site_c", "not_started", 0, max(0, int(self.parameters["bridge_bc_cost"]))),
        }
        self.connectors: List[Dict] = []
        self._active_transports: Dict[str, Dict] = {}
        self._closure_reservations: Dict[str, Dict] = {}
        self.project_templates = self._build_project_templates()
        from modules.construction_spec import load_construction_specs

        self.specs = load_construction_specs(getattr(task_model, "base_path", None)) if task_model is not None else {}
        self._init_typed_materials(getattr(task_model, "base_path", None) if task_model is not None else None)
        self._project_counters: Dict[Tuple[str, str], int] = {}
        self._warned_legacy_targets = set()
        # Bounded build space + 3-D brick layout (modules/build_space.py). 'build_space': {"enabled": false} turns it off.
        from modules.build_space import ColonyLayout

        space = self.parameters.get("build_space")
        enabled = space is not False and not (isinstance(space, dict) and space.get("enabled") is False)
        self.layout = ColonyLayout(space if isinstance(space, dict) else None, site_ids={sid for sid, site in self.sites.items() if site.capacity > 0}) if enabled else None

        self.projects = {}
        self.update()

    def _load_site_definitions(self):
        configured = self.parameters.get("site_definitions")
        if not isinstance(configured, dict):
            return dict(self.DEFAULT_SITE_DEFINITIONS)
        merged = dict(self.DEFAULT_SITE_DEFINITIONS)
        for site_id, row in configured.items():
            if not isinstance(row, dict):
                continue
            merged[site_id] = {**merged.get(site_id, {}), **row}
        return merged

    def _build_sites(self):
        sites = {}
        for site_id, conf in self.site_definitions.items():
            capacity_key = conf.get("capacity_parameter")
            fallback_capacity = conf.get("capacity", 1)
            raw_capacity = self.parameters.get(capacity_key, fallback_capacity)
            pos = tuple(conf.get("position", (0.0, 0.0)))
            sites[site_id] = ConstructionSite(
                site_id=site_id,
                label=str(conf.get("label", site_id.replace("_", " ").title())),
                position=(float(pos[0]), float(pos[1])),
                capacity=max(0, int(raw_capacity)),
                buildable=bool(conf.get("buildable", True)),
            )
        return sites

    def _build_project_templates(self):
        defaults = {
            "template_greenhouse": {
                "name": "Greenhouse",
                "type": "greenhouse",
                "artifact_type": "greenhouse_construction",
                "expected_rules": [normalize_rule_token("rule:greenhouse_requires_water")],
                "required": int(self.parameters["greenhouse_cost"]),
            },
            "template_house": {
                "name": "House",
                "type": "house",
                "artifact_type": "house_construction",
                "expected_rules": [normalize_rule_token("rule:house_enclosed")],
                "required": int(self.parameters["housing_cost"]),
            },
            "template_water_generator": {
                "name": "Water Generator",
                "type": "water_generator",
                "artifact_type": "water_generator_construction",
                "expected_rules": [normalize_rule_token("rule:water_generator_2x2")],
                "required": int(self.parameters["water_generator_cost"]),
            },
            "template_food_connector": {
                "name": "Food Connector",
                "type": "food_connector",
                "artifact_type": "food_connector_construction",
                "expected_rules": [normalize_rule_token("R_CONNECTOR_REQUIRED_FOR_FLOW")],
                "required": 4,
            },
            "template_water_connector": {
                "name": "Water Connector",
                "type": "water_connector",
                "artifact_type": "water_connector_construction",
                "expected_rules": [normalize_rule_token("R_CONNECTOR_REQUIRED_FOR_FLOW")],
                "required": 4,
            },
        }
        templates = {}
        if self.task_model and getattr(self.task_model, "construction_templates", None):
            for template in self.task_model.construction_templates.values():
                template_key = str(template.project_id or "").strip() or f"template_{template.structure_type}"
                templates[template.project_id] = {
                    "name": template.name or f"{template.structure_type}",
                    "type": template.structure_type,
                    "artifact_type": template.artifact_type,
                    "expected_rules": [normalize_rule_token(r) for r in template.expected_rules if normalize_rule_token(r)],
                    "required": int((template.required_resources or {}).get("bricks", 1) or 1),
                    "enabled": bool(template.enabled),
                    "source": "task_package",
                }
                templates[template_key] = templates.pop(template.project_id)
        if templates:
            existing_types = {str(v.get("type") or "").strip().lower() for v in templates.values()}
            for key, row in defaults.items():
                row_type = str(row.get("type") or "").strip().lower()
                if row_type not in existing_types:
                    templates[key] = {**row, "source": "engine_default"}
            return templates
        for key, row in defaults.items():
            templates[key] = dict(row)
        return templates

    def _template_for_structure_type(self, structure_type):
        normalized = str(structure_type or "").strip().lower()
        if not normalized:
            return None
        for template in self.project_templates.values():
            if str(template.get("type") or "").strip().lower() == normalized:
                return template
        return None

    def _normalize_rule_references(self, references):
        return sorted(
            {
                normalize_rule_token(r)
                for r in list(references or [])
                if normalize_rule_token(r)
            }
        )

    def _site_project_ids(self, site_id):
        return [p.get("id") for p in self.projects.values() if p.get("site_id") == site_id]

    def _site_structure_position(self, site_id):
        site = self.sites[site_id]
        existing_count = len(self._site_project_ids(site_id))
        offset_patterns = [
            (0.0, 0.0),
            (-0.2, 0.17),
            (0.2, 0.17),
            (-0.2, -0.17),
            (0.2, -0.17),
            (0.0, 0.28),
            (-0.28, 0.0),
            (0.28, 0.0),
        ]
        dx, dy = offset_patterns[existing_count % len(offset_patterns)]
        return (site.position[0] + dx, site.position[1] + dy)

    def _next_project_id(self, site_id, structure_type):
        key = (site_id, str(structure_type))
        next_idx = int(self._project_counters.get(key, 0)) + 1
        self._project_counters[key] = next_idx
        return f"{site_id}_{structure_type}_{next_idx:03d}"

# Project creation initializes physical + epistemic workspace state for a structure.
    # ---- typed materials (task package v2: Resource Split Printout) -------------------------------------------------------------
    # Generic "bricks" remain the structural bulk (walls, ceilings, caps, bridge) and keep the pile_*_quantity economy. Specific
    # materials (pink floor, dirt, grass, glass, translucent blue, grey foundation, dark green / dark blue connectors) are separate
    # per-pile stocks. A build step whose chosen option uses a material cannot be built until that material, in the quantity the
    # option and the structure's size need, has been carried to the project. Which option is chosen stays the Pilot's choice.
    SIZED_TYPES = {"house": "floor_units", "housing": "floor_units", "greenhouse": "soil_units"}

    def _init_typed_materials(self, base_path):
        from modules.brick_inventory import load_option_materials, load_typed_piles

        typed = load_typed_piles(base_path=base_path) if (base_path and self.parameters.get("typed_materials", True)) else None
        self.typed_materials = bool(typed)
        self.option_materials = load_option_materials(base_path=base_path) if typed else {}
        # A run's task condition may set every option's material units (materials.option_units); it replaces the package table.
        units = self.parameters.get("option_material_units") if typed else None
        if isinstance(units, dict):
            table = {}
            for stype, slots in units.items():
                for slot, options in (slots or {}).items():
                    for option, mats in (options or {}).items():
                        scaled = {r["material"]: r["per_size_unit"] for r in self.option_materials.get((stype, slot, option), [])}
                        table[(stype, slot, option)] = [{"material": m, "units": int(q), "per_size_unit": scaled.get(m, False)} for m, q in mats.items() if int(q) > 0]
            self.option_materials = table
        self.site_material_inventory = {site_id: {} for site_id in self.sites}
        for pile_id, materials in (typed or {}).items():
            pile = self.resource_nodes.get(pile_id)
            if pile is None:
                continue
            stock = {m: int(q) for m, q in materials.items() if m != "structural"}
            stock.update({m: int(q) for m, q in (self.parameters.get(f"{pile_id}_materials") or {}).items()})
            self.site_material_inventory[pile.site_id] = stock
        self.initial_material_inventory = {site: dict(stock) for site, stock in self.site_material_inventory.items()}
        # Cart model (task package v2): carts are unloaded into a build site's construction-zone stock; any project at that site builds
        # from it, and bricks removed in a rework go back to it. 'bricks' = structural bulk.
        self.site_stock = {site_id: {} for site_id in self.sites}

    def site_stock_of(self, site_id, material="bricks"):
        return int((self.site_stock.get(site_id) or {}).get(material, 0) or 0)

    def unload_cart(self, site_id, load):
        """A cart's load ({material: units}) is unloaded into the site's construction-zone stock."""
        if site_id not in self.site_stock:
            return False
        stock = self.site_stock[site_id]
        for material, qty in (load or {}).items():
            if int(qty) > 0:
                stock[material] = int(stock.get(material, 0) or 0) + int(qty)
        self.update()
        return True

    def _draw_from_site(self, site_id, material, quantity):
        """Take up to ``quantity`` units of ``material`` from the site's stock; returns how many were taken."""
        stock = self.site_stock.get(site_id) or {}
        taken = max(0, min(int(quantity), int(stock.get(material, 0) or 0)))
        if taken:
            stock[material] -= taken
        return taken

    def _draw_bricks_for_project(self, project):
        """The builder takes the project's remaining structural bricks from its site's stock (bricks at the site are shared)."""
        required = int(project["required_resources"].get("bricks", 0) or 0)
        staged = int((project.get("staged_resources") or {}).get("bricks", 0) or 0)
        taken = self._draw_from_site(project.get("site_id"), "bricks", required - staged)
        if taken:
            project.setdefault("staged_resources", {})["bricks"] = staged + taken
            project["delivered_resources"]["bricks"] = min(required, int(project["delivered_resources"].get("bricks", 0) or 0) + taken)
        return taken

    def site_deficits(self, site_id):
        """What unfinished projects at a site still need beyond what is staged and in the site's stock (observable; read-only)."""
        need = {}
        for project in self.projects.values():
            if not isinstance(project, dict) or project.get("site_id") != site_id or str(project.get("status") or "") == "complete":
                continue
            required = int((project.get("required_resources") or {}).get("bricks", 0) or 0)
            need["bricks"] = need.get("bricks", 0) + max(0, required - int((project.get("staged_resources") or {}).get("bricks", 0) or 0))
            for material, qty in self._typed_shortfall(project).items():
                need[material] = need.get(material, 0) + qty
        return {m: q - self.site_stock_of(site_id, m) for m, q in need.items() if q - self.site_stock_of(site_id, m) > 0}

    def pile_accessible(self, pile_id):
        """A pile can be taken from only when its site is reachable: Bin B (pile_c, beyond the bridge) needs the bridge built."""
        pile = self.resource_nodes.get(pile_id)
        if pile is None:
            return False
        if pile.site_id == "site_c":
            return self.can_transport("site_b", "site_c")
        return True

    def material_piles(self, material):
        """Accessible piles that currently hold at least one unit of ``material`` ('bricks' = the structural bulk)."""
        if material in (None, "bricks"):
            return [pid for pid, pile in self.resource_nodes.items() if int(pile.quantity or 0) > 0 and self.pile_accessible(pid)]
        return [pid for pid, pile in self.resource_nodes.items() if int(self.site_material_inventory.get(pile.site_id, {}).get(material, 0) or 0) > 0 and self.pile_accessible(pid)]

    def material_stock(self, material, *, accessible_only=False):
        """Units of ``material`` left across all piles (or only those that can be taken from now)."""
        return sum(int(self.site_material_inventory.get(pile.site_id, {}).get(material, 0) or 0) for pid, pile in self.resource_nodes.items()
                   if not accessible_only or self.pile_accessible(pid))

    def cart_capacity(self):
        return max(1, int(self.parameters.get("carry_capacity", 1) or 1))

    def pile_holds(self, pile_id, material):
        pile = self.resource_nodes.get(pile_id)
        if pile is None:
            return 0
        if material in (None, "bricks"):
            return int(self.site_resource_inventory.get(pile.site_id, 0) or 0)
        return int(self.site_material_inventory.get(pile.site_id, {}).get(material, 0) or 0)

    def cart_load(self, pile_id, project_id, requested=None):
        """What one cart trip from ``pile_id`` picks up: the requested {material: units} (the Pilot's load), in the order given, capped by
        the cart's capacity and what the pile holds. Without a request: the structural bricks the project still needs beyond what is
        staged and already at its site. Read-only."""
        capacity = self.cart_capacity()
        project = self.projects.get(str(project_id or "")) or {}
        if not requested:
            required = int((project.get("required_resources") or {}).get("bricks", 0) or 0)
            have = int((project.get("staged_resources") or {}).get("bricks", 0) or 0) + self.site_stock_of(project.get("site_id"), "bricks")
            requested = {"bricks": max(0, required - have) if project else capacity}
        load = {}
        for material, qty in requested.items():
            room = capacity - sum(load.values())
            take = max(0, min(int(qty), room, self.pile_holds(pile_id, material)))
            if take:
                load[material] = take
        return load

    def trip_load(self, pile_id, project_id, material="bricks"):
        """Single-material form of ``cart_load`` (units of ``material`` one trip picks up)."""
        requested = None if material in (None, "bricks") else {material: int(self.outstanding_materials(project_id).get(material, 0) or 0)}
        return int(self.cart_load(pile_id, project_id, requested).get(material or "bricks", 0))

    def take_material_from_pile(self, pile_id, material, quantity=1):
        if material in (None, "bricks"):
            return self.take_from_pile(pile_id, quantity)
        pile = self.resource_nodes.get(pile_id)
        stock = self.site_material_inventory.get(pile.site_id, {}) if pile else {}
        quantity = max(1, int(quantity))
        if pile is None or not self.pile_accessible(pile_id) or int(stock.get(material, 0) or 0) < quantity:
            return False
        stock[material] -= quantity
        return True

    def return_material_to_pile(self, pile_id, material, quantity=1):
        if material in (None, "bricks"):
            return self.return_to_pile(pile_id, quantity)
        pile = self.resource_nodes.get(pile_id)
        if pile is None:
            return False
        stock = self.site_material_inventory.setdefault(pile.site_id, {})
        stock[material] = int(stock.get(material, 0) or 0) + max(1, int(quantity))
        return True

    def step_material_need(self, project, component, option):
        """Materials (whole 2x2-equivalent units) the build step ``component`` uses when built with ``option``. Empty = structural only."""
        if not self.typed_materials or not isinstance(project, dict):
            return {}
        from modules.brick_inventory import materials_for

        ptype = str(project.get("type") or "").strip().lower()
        size = int(project.get("size_units", 1) or 1)
        spec = self.specified_slot(ptype, component)
        need = materials_for(self.option_materials, ptype, spec.slot_id, option, size) if (spec is not None and option is not None) else {}
        if ptype in ("house", "housing") and component == "place_housing_floor" and project.get("vip_floor"):
            for material, qty in materials_for(self.option_materials, "house", "vip_floor", "pink", size).items():
                need[material] = need.get(material, 0) + qty
        return need

    def outstanding_materials(self, project_id):
        """{material: units still to carry} for the option the project is waiting on (empty when nothing is pending)."""
        project = self.projects.get(str(project_id or ""))
        site = (project or {}).get("site_id")
        return {m: q - self.site_stock_of(site, m) for m, q in self._typed_shortfall(project).items() if q - self.site_stock_of(site, m) > 0}

    def _typed_shortfall(self, project):
        pending = (project or {}).get("material_need") or {}
        staged = (project or {}).get("staged_materials") or {}
        return {m: q - int(staged.get(m, 0) or 0) for m, q in (pending.get("need") or {}).items() if q - int(staged.get(m, 0) or 0) > 0}

    def deliver_material(self, project_id, material, quantity=1, source_pile_id=None):
        """A carried load of a specific material arrives at the project. Accepted only while the project is waiting on it; units beyond
        what it still needs go back to the pile they came from (a load is never lost)."""
        project = self.projects.get(str(project_id or ""))
        outstanding = int(self.outstanding_materials(project_id).get(material, 0))
        if not isinstance(project, dict) or outstanding <= 0:
            return False
        quantity = max(1, int(quantity))
        accepted = min(quantity, outstanding)
        if quantity > accepted and source_pile_id:
            self.return_material_to_pile(source_pile_id, material, quantity - accepted)
        staged = project.setdefault("staged_materials", {})
        staged[material] = int(staged.get(material, 0) or 0) + accepted
        self.update_project_provenance(project_id, event="project_materials_staged", sim_time=None)
        return True

    def missing_materials_for_option(self, project_id, slot_id, option):
        """Read the materials a (re)build of ``slot_id`` with ``option`` still lacks at the project; records them as the project's
        material_need when something is missing. Consumes nothing."""
        project = self.projects.get(str(project_id or ""))
        spec = next((sp for _step, sp in self.project_slots(project) if sp.slot_id == slot_id), None) if isinstance(project, dict) else None
        if spec is None:
            return {}
        need = self.step_material_need(project, spec.component, option)
        staged = project.get("staged_materials") or {}
        returned = (project.get("slot_materials") or {}).get(slot_id) or {}  # a rework puts the removed bricks back first
        site = project.get("site_id")
        have = {m: int(staged.get(m, 0) or 0) + self.site_stock_of(site, m) + int(returned.get(m, 0) or 0) for m in need}
        missing = {m: q - have[m] for m, q in need.items() if have[m] < q}
        if missing:
            project["material_need"] = {"component": spec.component, "slot_id": slot_id, "option": option, "need": dict(need)}
        return missing

    def _claim_step_materials(self, project, component, option, *, slot_id=None):
        """Consume the step's materials from what is staged at the project, or record what is still needed. Returns the missing map."""
        need = self.step_material_need(project, component, option)
        if not need:
            return {}
        staged = project.setdefault("staged_materials", {})
        for material, qty in need.items():  # the builder takes what the site's construction zone holds
            short = qty - int(staged.get(material, 0) or 0)
            if short > 0:
                staged[material] = int(staged.get(material, 0) or 0) + self._draw_from_site(project.get("site_id"), material, short)
        missing = {m: q - int(staged.get(m, 0) or 0) for m, q in need.items() if int(staged.get(m, 0) or 0) < q}
        if missing:
            project["material_need"] = {"component": component, "slot_id": slot_id, "option": option, "need": dict(need)}
            return missing
        for material, qty in need.items():
            staged[material] = int(staged.get(material, 0) or 0) - qty
        used = project.setdefault("materials_used", {})
        for material, qty in need.items():
            used[material] = int(used.get(material, 0) or 0) + qty
        if slot_id:
            project.setdefault("slot_materials", {})[slot_id] = dict(need)
        project["material_need"] = None
        return {}

    def _return_slot_materials(self, project, slot_id):
        """Rework removes the slot's previous bricks; they go back to the site's construction-zone stock."""
        removed = (project.get("slot_materials") or {}).pop(slot_id, None) or {}
        stock = self.site_stock.setdefault(project.get("site_id"), {})
        used = project.setdefault("materials_used", {})
        for material, qty in removed.items():
            stock[material] = int(stock.get(material, 0) or 0) + int(qty)
            used[material] = int(used.get(material, 0) or 0) - int(qty)
        return removed

    def materials_summary(self):
        used = {}
        for project in self.projects.values():
            for material, qty in ((project or {}).get("materials_used") or {}).items():
                used[material] = used.get(material, 0) + int(qty)
        staged = {}
        for project in self.projects.values():
            for material, qty in ((project or {}).get("staged_materials") or {}).items():
                if int(qty):
                    staged[material] = staged.get(material, 0) + int(qty)
        return {"typed_materials": self.typed_materials, "initial": self.initial_material_inventory, "remaining": {s: dict(v) for s, v in self.site_material_inventory.items()}, "used": used, "staged_unused": staged, "site_stock": {s: {m: q for m, q in v.items() if q} for s, v in self.site_stock.items()}}

    def create_project(self, site_id, structure_type=None, *, template=None, target_id=None, author="system", project_id_override=None, size_units=None, vip_floor=False):
        site = self.sites.get(site_id)
        if not site:
            return None, "unknown_site"
        if not self._is_site_buildable(site_id):
            site_conf = self.site_definitions.get(site_id, {})
            required_bridge = site_conf.get("buildable_when_bridge_complete")
            if required_bridge:
                return None, "site_locked_by_bridge"
            return None, "site_not_buildable"
        if len(self._site_project_ids(site_id)) >= site.capacity:
            return None, "site_capacity_reached"
        template = dict(template or self._template_for_structure_type(structure_type) or {})
        resolved_structure_type = str(structure_type or template.get("type") or "house").strip().lower()
        project_id = str(project_id_override or self._next_project_id(site_id, resolved_structure_type))
        if project_id in self.projects:
            return project_id, "exists"
        expected_rules = self._normalize_rule_references(template.get("expected_rules", []))
        required = max(1, int(template.get("required", 1)))
        size_key = self.SIZED_TYPES.get(resolved_structure_type)
        size = min(max(1, int(size_units or 1)), max(1, int(self.parameters.get("max_size_units", 6) or 6))) if size_key else 1
        space_clamped_from = None
        if self.layout is not None and self.layout.bounded(site_id) and footprint_size(resolved_structure_type, size) is not None:
            fit = self.layout.largest_fitting_size(site_id, resolved_structure_type, size)
            if fit <= 0:
                return None, "site_space_exhausted"
            if fit < size:  # the plate has room only for a smaller structure: it is built at the largest size that fits
                space_clamped_from, size = size, fit
        if size_key and size > 1:
            # Provisional (task package v2 spec, section 4): each extra floor / soil unit adds perimeter and ceiling bricks.
            required += (size - 1) * max(0, int(self.parameters.get("size_cost_per_extra_unit", 5)))
        canonical_target_id = str(target_id or self.SITE_TO_BUILD_TARGET.get(site_id, ""))
        support_requirements = self._default_support_requirements(resolved_structure_type)
        support_counts = {support_type: 0 for support_type in support_requirements}
        project = {
            "id": project_id,
            "name": str(template.get("name") or f"{resolved_structure_type.replace('_', ' ').title()} at {self.sites[site_id].label}"),
            "type": resolved_structure_type,
            "location": self._site_structure_position(site_id),
            "site_id": site_id,
            "status": "not_started",
            "in_progress": False,
            "started": False,
            "correct": True,
            "required_resources": {"bricks": required},
            "delivered_resources": {"bricks": 0},
            "staged_resources": {"bricks": 0},
            "expected_rules": list(expected_rules),
            "resource_complete": False,
            "build_ready": False,
            "structurally_complete": False,
            "epistemically_supported": False,
            "validated_complete": False,
            "build_steps": [
                {"step_id": f"{project_id}:step:{idx+1}", "component": component, "completed": False, "completed_at": None, "completed_by": None}
                for idx, component in enumerate(self._project_component_templates({"type": resolved_structure_type}))
            ],
            "connections": [],
            "support_requirements": support_requirements,
            "support_counts": support_counts,
            "support_status": {support_type: False for support_type in support_requirements},
            "functional_support_complete": len(support_requirements) == 0,
            "epistemic_workspace": {
                "candidate_claim": f"{template.get('name') or resolved_structure_type} meets mission constraints",
                "entries": [],
                "uncertainties": [],
                "last_updated_at": None,
                "last_updated_by": None,
            },
            "builders": set(),
            "author": author,
            "artifact_type": str(template.get("artifact_type") or f"{resolved_structure_type}_construction"),
            "target_id": canonical_target_id,
            "last_actor": None,
            "last_event_time": None,
            "closure_owner": None,
            "closure_started_at": None,
            "closure_attempt_count": 0,
            "closure_status": "idle",
            "closure_assignment_declined": False,
            "provenance": {
                "last_actor": None,
                "contributors": [],
                "last_update_time": None,
                "timeline": [],
                "expected_rules": list(expected_rules),
                "held_rule_ids_at_build": [],
                "held_information_ids_at_build": [],
                "held_data_ids_at_build": [],
                "held_expected_rules_locally": False,
                "missing_expected_rules": list(expected_rules),
                "team_rule_snapshot_ids": [],
            },
            "validation_discussion": {},
            "specification": {},
            "specification_log": [],
            "observed_validation_feedback": None,
            "size_units": size,
            "staged_materials": {},
            "materials_used": {},
            "material_need": None,
        }
        if size_key:
            project[size_key] = size
        if resolved_structure_type in ("house", "housing"):
            project["vip_floor"] = bool(vip_floor)
        if self.layout is not None:
            project["footprint"] = self.layout.reserve(project_id, site_id, resolved_structure_type, size)
            if space_clamped_from is not None:
                project["size_clamped_by_space_from"] = space_clamped_from
        project["validation_discussion"] = self._default_validation_discussion(project)
        self.projects[project_id] = project
        return project_id, "created"

    def get_project_work_stage(self, project_id):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return "blocked"
        if bool(project.get("validated_complete")) or str(project.get("status") or "") == "complete":
            return "complete"
        required = int((project.get("required_resources") or {}).get("bricks", 0) or 0)
        delivered = int((project.get("delivered_resources") or {}).get("bricks", 0) or 0)
        resource_complete = bool(project.get("resource_complete")) or (required > 0 and delivered >= required)
        structurally_complete = bool(project.get("structurally_complete"))
        if not resource_complete:
            return "material_delivery"
        if not structurally_complete:
            return "physical_build"
        readiness = self.evaluate_project_validation_readiness(project.get("id"))
        if bool(readiness.get("validation_ready", False)):
            return "validation"
        return "support_chain"

    def get_site_capacity_summary(self):
        summary = []
        for site_id, site in self.sites.items():
            used = len(self._site_project_ids(site_id))
            remaining = max(0, int(site.capacity) - int(used))
            site_conf = self.site_definitions.get(site_id, {})
            unlock_bridge_id = site_conf.get("buildable_when_bridge_complete")
            unlock_bridge_status = None
            locked_by_bridge = False
            if unlock_bridge_id:
                bridge = self.bridges.get(str(unlock_bridge_id))
                unlock_bridge_status = str(getattr(bridge, "status", "unknown"))
                locked_by_bridge = unlock_bridge_status != "complete"
            summary.append({
                "site_id": site_id,
                "capacity": int(site.capacity),
                "used": int(used),
                "remaining": int(remaining),
                "buildable": bool(self._is_site_buildable(site_id)),
                "locked_by_bridge": bool(locked_by_bridge),
                "unlock_bridge_id": unlock_bridge_id,
                "unlock_bridge_status": unlock_bridge_status,
            })
        return summary

    def startable_structure_types(self):
        """Structure types a Pilot may start, derived from the task package's enabled construction templates.

        When a task package defines construction templates only those count (engine-default rows merged in for
        other types are not Pilot-startable). Without a task package the engine defaults apply. Bridges are not
        projects and are built through the separate capacity-unlock path.
        """
        out = []
        for template in self.project_templates.values():
            if template.get("source") == "engine_default" and self.task_model and getattr(self.task_model, "construction_templates", None):
                continue
            if not bool(template.get("enabled", True)):
                continue
            stype = str(template.get("type") or "").strip().lower()
            if stype and stype not in out:
                out.append(stype)
        return out

    def _site_for_start_target(self, target):
        requested = str(target or "").strip()
        if requested in self.sites:
            return requested
        return self.PROJECT_TO_SITE.get(requested) or self.LEGACY_PROJECT_TO_SITE.get(requested)

    def check_start(self, target, structure_type):
        """Read-only legality of starting a NEW project of ``structure_type`` at a build site/target.

        Returns (legal, blockers, site_id). Never creates a project or touches any counter.
        """
        blockers = []
        stype = str(structure_type or "").strip().lower()
        if stype not in self.startable_structure_types():
            blockers.append("unknown_structure_type")
        site_id = self._site_for_start_target(target)
        if site_id is None or site_id not in self.sites:
            return False, blockers + ["unknown_start_site"], None
        if not self._is_site_buildable(site_id):
            blockers.append("site_locked_by_bridge" if self.site_definitions.get(site_id, {}).get("buildable_when_bridge_complete") else "site_not_buildable")
        elif len(self._site_project_ids(site_id)) >= self.sites[site_id].capacity:
            blockers.append("site_capacity_reached")
        elif self.layout is not None and self.layout.bounded(site_id) and footprint_size(stype, 1) is not None \
                and self.layout.largest_fitting_size(site_id, stype, 1) <= 0:
            blockers.append("site_space_exhausted")
        return not blockers, blockers, site_id

    def list_start_options(self):
        """Read-only: every currently legal (build target, structure type) start. States legality only."""
        options = []
        for site_id, target_id in self.SITE_TO_BUILD_TARGET.items():
            for stype in self.startable_structure_types():
                legal, _blockers, _site = self.check_start(site_id, stype)
                if legal:
                    template = self._template_for_structure_type(stype) or {}
                    options.append(
                        {
                            "site_id": site_id,
                            "target_id": target_id,
                            "structure_type": stype,
                            "required_resources": {"bricks": int(template.get("required", 1) or 1)},
                        }
                    )
        return options

    def start_new_project(self, target, structure_type, *, author="system", size_units=None, vip_floor=False):
        """Committed creation of a project of an explicit structure type: (project_id, status).

        The only runtime creation path for Pilot-started structures. Re-checks legality; never defaults the type.
        """
        legal, blockers, site_id = self.check_start(target, structure_type)
        if not legal:
            return None, blockers[0]
        return self.create_project(site_id, str(structure_type).strip().lower(), author=author, size_units=size_units, vip_floor=vip_floor)

    def find_buildable_site_for_structure(self, structure_type):
        del structure_type
        for row in self.get_site_capacity_summary():
            if row.get("buildable") and int(row.get("remaining", 0)) > 0:
                return row.get("site_id")
        return None

    def get_next_capacity_unlock(self):
        summary = self.get_site_capacity_summary()
        buildable_capacity = [r for r in summary if r.get("buildable") and int(r.get("remaining", 0)) > 0]
        if buildable_capacity:
            return None
        locked = [r for r in summary if (not r.get("buildable")) and int(r.get("remaining", 0)) > 0 and r.get("unlock_bridge_id")]
        if not locked:
            return None
        locked.sort(key=lambda x: int(x.get("remaining", 0)), reverse=True)
        bridge_id = str(locked[0].get("unlock_bridge_id") or "")
        bridge = self.bridges.get(bridge_id)
        required_resources = int(getattr(bridge, "required_resources", 0) or 0)
        delivered_resources = int(getattr(bridge, "delivered_resources", 0) or 0)
        bridge_status = str(getattr(bridge, "status", locked[0].get("unlock_bridge_status") or "not_started"))
        return {
            "bridge_id": bridge_id,
            "site_id": locked[0].get("site_id"),
            "locked_site_id": locked[0].get("site_id"),
            "remaining_capacity": int(locked[0].get("remaining", 0)),
            "locked_remaining_capacity": int(locked[0].get("remaining", 0)),
            "bridge_status": bridge_status,
            "required_resources": required_resources,
            "delivered_resources": delivered_resources,
            "buildable_capacity_exhausted": True,
        }

    def _default_support_requirements(self, structure_type):
        stype = str(structure_type or "").strip().lower()
        if stype in {"house", "housing"}:
            return {"water": 1, "food": 1}
        return {}

    def _default_validation_discussion(self, project):
        project_id = str((project or {}).get("id") or "")
        target = str((project or {}).get("name") or project_id or "project")
        expected = [normalize_rule_token(r) for r in ((project or {}).get("expected_rules") or []) if normalize_rule_token(r)]
        unresolved = [f"Need team-grounded justification for {target} compliance."]
        if expected:
            unresolved.append("Need evidence for expected rule satisfaction from teammate statements, inspected sources, or artifacts.")
        return {
            "project_id": project_id,
            "candidate_claim": f"{target} is compliant for validation.",
            "validation_target": target,
            "unresolved_topics": unresolved,
            "support_items": [],
            "conflict_items": [],
            "open_requests": [],
            "coordinator": str((project or {}).get("closure_owner") or ""),
            "status": "blocked",
            "stagnation_count": 0,
            "last_meaningful_update_tick": None,
            "last_support_update_time": None,
        }

    def ensure_validation_discussion(self, project_id, *, sim_time=None, trigger_reason=None):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return None
        discussion = dict(project.get("validation_discussion") or self._default_validation_discussion(project))
        discussion["project_id"] = str(project.get("id") or discussion.get("project_id") or "")
        discussion["coordinator"] = str(project.get("closure_owner") or discussion.get("coordinator") or "")
        status = str(project.get("status") or "")
        if status == "complete":
            discussion["status"] = "resolved"
        elif status == "ready_for_validation":
            if not discussion.get("open_requests"):
                discussion.setdefault("open_requests", []).append(
                    {"request_type": "request_validation_help", "note": "Any teammate-held support or conflict evidence?", "time": sim_time}
                )
            discussion["status"] = "active_discussion" if (discussion.get("support_items") or discussion.get("conflict_items")) else "open"
        elif status == "needs_repair":
            discussion["status"] = "blocked"
        else:
            discussion["status"] = "blocked"
        if trigger_reason:
            discussion["last_trigger_reason"] = str(trigger_reason)
        project["validation_discussion"] = discussion
        return discussion

    def record_validation_dialogue_event(self, project_id, *, event_type, actor=None, payload=None, sim_time=None):
        discussion = self.ensure_validation_discussion(project_id, sim_time=sim_time, trigger_reason=event_type)
        if not isinstance(discussion, dict):
            return None
        payload = dict(payload or {})
        evt = str(event_type or "")
        if "references" in payload:
            payload["references"] = self._normalize_rule_references(payload.get("references") or [])
        if evt in {"validation_request_externalized", "request_validation_help", "ask_if_knows"}:
            discussion.setdefault("open_requests", []).append({"request_type": evt, "actor": actor, "time": sim_time, **payload})
        elif evt in {"validation_support_externalized", "state_support", "externalize_evidence"}:
            discussion.setdefault("support_items", []).append({"event": evt, "actor": actor, "time": sim_time, **payload})
        elif evt in {"validation_conflict_externalized", "state_conflict", "reject_compliance"}:
            discussion.setdefault("conflict_items", []).append({"event": evt, "actor": actor, "time": sim_time, **payload})
        elif evt in {"validation_uncertainty_externalized", "state_uncertainty", "propose_source_check"}:
            discussion.setdefault("open_requests", []).append({"request_type": evt, "actor": actor, "time": sim_time, **payload})
        if evt.startswith("validation_") or evt.startswith("state_") or evt in {"externalize_evidence", "confirm_compliance", "reject_compliance"}:
            discussion["last_meaningful_update_tick"] = sim_time
            discussion["stagnation_count"] = 0
        support_count = len(discussion.get("support_items") or [])
        conflict_count = len(discussion.get("conflict_items") or [])
        if support_count >= 2 and conflict_count == 0:
            discussion["status"] = "provisionally_supported"
            discussion["last_support_update_time"] = sim_time
        elif conflict_count > 0:
            discussion["status"] = "active_discussion"
        project = self.projects.get(str(project_id or ""))
        if isinstance(project, dict):
            project["validation_discussion"] = discussion
        return discussion

    def resolve_project_id(self, project_or_target_id, *, create_if_missing=False, unambiguous_only=False):
        """Map a project id or a site alias to a project id.

        A site alias used to pick "the first unfinished project at that site". With ``unambiguous_only`` an alias that
        names several unfinished projects resolves to nothing instead, so middleware cannot choose among them.
        """
        requested = str(project_or_target_id or "").strip()
        if requested in self.projects:
            return requested
        site_id = self.PROJECT_TO_SITE.get(requested)
        if site_id is None and requested in self.LEGACY_PROJECT_TO_SITE:
            site_id = self.LEGACY_PROJECT_TO_SITE.get(requested)
            if requested not in self._warned_legacy_targets:
                self.LOGGER.warning("Deprecated project/target alias '%s' used; migrate to canonical Build_Site_* ids.", requested)
                self._warned_legacy_targets.add(requested)
        if site_id is None:
            return None
        site_projects = [p for p in self.projects.values() if p.get("site_id") == site_id]
        unfinished = [p for p in site_projects if p.get("status") != "complete"]
        if unfinished:
            if unambiguous_only and len(unfinished) > 1:
                return None
            unfinished.sort(key=lambda p: (0 if p.get("started") else 1, p.get("id")))
            return unfinished[0].get("id")
        if not create_if_missing:
            return None
        project_id, _ = self.create_project(site_id=site_id, structure_type="house", author="system")
        return project_id

    def update_project_provenance(self, project_id, *, event, actor=None, sim_time=None, held_data_ids=None, held_information_ids=None, held_rule_ids=None, team_rule_snapshot_ids=None):
        project = self.projects.get(project_id)
        if not project:
            return
        prov = project.setdefault("provenance", {})
        expected = self._normalize_rule_references(project.get("expected_rules") or prov.get("expected_rules") or [])
        held_rules = self._normalize_rule_references(held_rule_ids or prov.get("held_rule_ids_at_build") or [])
        held_info = sorted({str(i) for i in (held_information_ids or prov.get("held_information_ids_at_build") or []) if str(i)})
        held_data = sorted({str(d) for d in (held_data_ids or prov.get("held_data_ids_at_build") or []) if str(d)})
        team_rules = self._normalize_rule_references(team_rule_snapshot_ids or prov.get("team_rule_snapshot_ids") or [])
        project["expected_rules"] = list(expected)
        expected_set = set(expected)
        held_expected_locally = bool(expected_set.issubset(set(held_rules))) if expected_set else True
        missing_expected = sorted(expected_set - set(held_rules))
        contributors = sorted(
            set(
                list(prov.get("contributors", []))
                + ([actor] if actor else [])
                + list(project.get("builders", []) if isinstance(project.get("builders", []), set) else project.get("builders", []))
            )
        )
        prov.update(
            {
                "last_actor": actor or prov.get("last_actor"),
                "contributors": contributors,
                "last_update_time": sim_time,
                "expected_rules": expected,
                "held_rule_ids_at_build": held_rules,
                "held_information_ids_at_build": held_info,
                "held_data_ids_at_build": held_data,
                "held_expected_rules_locally": held_expected_locally,
                "missing_expected_rules": missing_expected,
                "team_rule_snapshot_ids": team_rules,
            }
        )
        timeline = list(prov.get("timeline", []))
        timeline.append(
            {
                "event": str(event),
                "actor": actor,
                "time": sim_time,
                "status": project.get("status"),
                "correct": bool(project.get("correct", True)),
                "delivered_resources": dict(project.get("delivered_resources", {})),
                "required_resources": dict(project.get("required_resources", {})),
                "held_expected_rules_locally": held_expected_locally,
                "missing_expected_rules": missing_expected,
            }
        )
        prov["timeline"] = timeline[-20:]
        project["last_actor"] = actor or project.get("last_actor")
        project["last_event_time"] = sim_time

    def _project_progress(self, project):
        if not isinstance(project, dict):
            return 0.0
        if "progress" in project:
            return float(project.get("progress", 0.0) or 0.0)
        return float(self._recompute_project_progress(project))

    # ---- task-package construction specification (intended vs realized features -> structural validity)
    def specified_slot(self, structure_type, component):
        return (self.specs.get(str(structure_type or "").strip().lower()) or {}).get(component)

    def has_specification(self, project):
        return bool(self.specs.get(str((project or {}).get("type") or "").strip().lower()))

    def project_slots(self, project):
        """[(step, SlotSpec)] for the project's build steps that involve a specification choice, in build order."""
        spec_by_component = self.specs.get(str((project or {}).get("type") or "").strip().lower()) or {}
        return [(step, spec_by_component[step.get("component")]) for step in list((project or {}).get("build_steps") or []) if step.get("component") in spec_by_component]

    def pending_specification(self, project_id):
        """The next build step's specification slot, or None. Read-only. A step with a slot cannot be built until the Pilot names an option."""
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return None
        for step in list(project.get("build_steps") or []):
            if not bool(step.get("completed")):
                spec = self.specified_slot(project.get("type"), step.get("component"))
                return None if spec is None else {"step_id": step.get("step_id"), "component": step.get("component"), "slot_id": spec.slot_id, "label": spec.label, "options": list(spec.options)}
        return None

    def check_design_choice(self, project_id, slot_id, option, *, for_repair=False):
        """Structural legality of a named design choice (the option must exist for the slot). It never says which option is right."""
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return ["unknown_project"]
        if for_repair:
            slots = {spec.slot_id: spec for step, spec in self.project_slots(project) if bool(step.get("completed"))}
        else:
            pending = self.pending_specification(project_id)
            slots = {pending["slot_id"]: self.specified_slot(project.get("type"), pending["component"])} if pending else {}
        spec = slots.get(str(slot_id or ""))
        if spec is None:
            return ["design_slot_not_available"]
        if str(option or "") not in spec.options:
            return ["design_option_not_offered"]
        if for_repair and str(option or "") == str(((project.get("specification") or {}).get(spec.slot_id) or {}).get("realized") or ""):
            # Reworking a slot to the option that is already physically there changes nothing but re-rolls the execution slip.
            # The built feature is observable (what was built, not whether it is right), so this is not a repair.
            return ["repair_option_unchanged"]
        return []

    def realize_specification(self, project_id, *, slot_id, intended, realized, slipped, fidelity, actor=None, sim_time=None, episode=None, repair=False):
        """Record the intended and realized option for a slot, then re-derive structural validity. Nothing is decided here: the
        Pilot chose ``intended``; the caller's execution-slip draw produced ``realized``."""
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return None
        spec = next((sp for _step, sp in self.project_slots(project) if sp.slot_id == slot_id), None)
        record = {
            "slot_id": slot_id, "component": spec.component if spec else None, "intended": intended, "realized": realized, "slipped": bool(slipped),
            "fidelity": round(float(fidelity), 4), "actor": actor, "time": sim_time, "episode": episode, "repair": bool(repair),
        }
        project.setdefault("specification", {})[slot_id] = record
        project.setdefault("specification_log", []).append(dict(record))
        self.derive_structural_validity(project)
        self.update_project_provenance(project_id, event="specification_realized" if not repair else "specification_reworked", actor=actor, sim_time=sim_time)
        if self.layout is not None:
            self.layout.refresh_project(project, sim_time)
        return record

    def structural_assessment(self, project):
        """World truth: which realized slots violate the requirement. {'violations': [...], 'unspecified': [...], 'valid': bool}."""
        realized = (project or {}).get("specification") or {}
        violations, unspecified = [], []
        for step, spec in self.project_slots(project):
            entry = realized.get(spec.slot_id)
            if entry is None:
                if bool(step.get("completed")):
                    unspecified.append(spec.slot_id)
                continue
            if not spec.is_compliant(entry.get("realized")):
                violations.append(spec.slot_id)
        # A completed step without a recorded realization cannot arise through the engine (a step with a slot is not built without an option),
        # so it is reported but does not by itself make the artifact defective; only a realized non-compliant feature does.
        return {"violations": violations, "unspecified": unspecified, "valid": not violations}

    def derive_structural_validity(self, project):
        """For a project whose type has a specification, ``project['correct']`` is a DERIVED mirror of its realized features. Nothing
        else writes it: validation, support and repair-by-toggle cannot change it."""
        if self.has_specification(project):
            project["correct"] = bool(self.structural_assessment(project)["valid"])
        return project.get("correct", True)

    def assess_validation(self, project_id, held_element_ids, belief_variants=None):
        """What one validation observes. Truth (structural validity) is separate from what the validator can ASSESS with the DIK it holds:
        a violation is observable only for slots whose requirement the validator holds; the others are reported as 'cannot assess'.

        ``belief_variants`` ({element_id: variant}, modules/dik_error.py) are requirement elements the validator holds a WRONG version of.
        For a slot judged with a wrong version the validator compares the realized option with what its own beliefs allow, so it can
        report a violation on a compliant feature or pass a non-compliant one. Without wrong versions (the default) nothing changes."""
        project = self.projects.get(str(project_id or ""))
        held = set(held_element_ids or [])
        variants = {k: v for k, v in dict(belief_variants or {}).items() if v}
        if not isinstance(project, dict):
            return {"structural_valid": False, "observed_violations": [], "cannot_assess": [], "slots": 0}
        truth = self.structural_assessment(project)
        observed, cannot = [], []
        judged_violations = set(truth["violations"])  # without wrong versions the verdict is the truth (unchanged behaviour)
        for _step, spec in self.project_slots(project):
            if any(eid in held for eid in spec.requirement_elements):
                entry = (project.get("specification") or {}).get(spec.slot_id)
                if entry is not None and any(eid in held and variants.get(eid) for eid in spec.requirement_elements):
                    if entry.get("realized") not in spec.options_consistent_with(held, variants):
                        observed.append(spec.slot_id)
                        judged_violations.add(spec.slot_id)
                    else:
                        judged_violations.discard(spec.slot_id)
                elif spec.slot_id in truth["violations"] or spec.slot_id in truth["unspecified"]:
                    observed.append(spec.slot_id)
            else:
                cannot.append(spec.slot_id)
        structural_valid = bool(project.get("correct", True)) if not self.has_specification(project) else bool(truth["valid"])
        result = {"structural_valid": structural_valid, "observed_violations": observed, "cannot_assess": cannot, "slots": len(self.project_slots(project))}
        if variants:
            result["judged_valid"] = structural_valid if not self.has_specification(project) else not judged_violations
        return result

    def record_validation_observation(self, project_id, *, actor, sim_time, passed, assessment, support_missing=None):
        """The team-visible outcome of a validation attempt (the observation, not the world truth behind it)."""
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return
        project["observed_validation_feedback"] = {
            "validator": actor, "time": sim_time, "passed": bool(passed),
            "observed_violations": list(assessment.get("observed_violations") or []),
            "cannot_assess": list(assessment.get("cannot_assess") or []),
            "support_missing": dict(support_missing or {}),
        }

    def repair_specification(self, project_id, *, slot_id, intended, realized, slipped, fidelity, actor=None, sim_time=None, episode=None):
        """Rework one slot: a new intended option and its realization replace the old ones. This changes artifact features; it does not
        toggle correctness."""
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict) or not project.get("started"):
            return None
        spec = next((sp for _step, sp in self.project_slots(project) if sp.slot_id == slot_id), None)
        if spec is not None and self.missing_materials_for_option(project_id, slot_id, intended):
            return None  # rework needs the new option's materials first (project["material_need"] says which)
        if spec is not None:
            self._return_slot_materials(project, slot_id)
            if self._claim_step_materials(project, spec.component, intended, slot_id=slot_id):
                return None
        record = self.realize_specification(project_id, slot_id=slot_id, intended=intended, realized=realized, slipped=slipped, fidelity=fidelity, actor=actor, sim_time=sim_time, episode=episode, repair=True)
        feedback = project.get("observed_validation_feedback")
        if isinstance(feedback, dict):
            feedback["observed_violations"] = [s for s in feedback.get("observed_violations", []) if s != slot_id]
        project["repair_count"] = int(project.get("repair_count", 0) or 0) + 1
        project["validated_complete"] = False
        project["awaiting_revalidation"] = True
        if str(project.get("closure_status") or "") == "failed":
            project["closure_status"] = "idle"
            project["closure_owner"] = None
            self._closure_reservations.pop(str(project_id), None)
        self.update()
        return record

    def _project_component_templates(self, project):
        structure_type = str((project or {}).get("type") or "").strip().lower()
        templates = {
            "house": ["place_housing_floor", "place_housing_wall_or_ceiling", "place_housing_roof", "place_airlock"],
            "housing": ["place_housing_floor", "place_housing_wall_or_ceiling", "place_housing_roof", "place_airlock"],
            "greenhouse": ["place_greenhouse_soil", "place_greenhouse_cover", "place_food_connector"],
            "water_generator": ["place_water_generator_foundation", "place_water_generator_body", "cap_water_generator", "place_water_connector"],
            "food_connector": ["place_food_connector_base", "seal_food_connector"],
            "water_connector": ["place_water_connector_base", "seal_water_connector"],
        }
        return list(templates.get(structure_type, [f"place_{structure_type or 'structure'}_core"]))

# Functional support status captures connector/provider dependencies (e.g., house->water/food).
    def recompute_support_status(self, project_id):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return False
        requirements = dict(project.get("support_requirements") or {})
        counts = dict(project.get("support_counts") or {})
        status = {}
        for support_type, needed in requirements.items():
            status[support_type] = int(counts.get(support_type, 0) or 0) >= max(0, int(needed or 0))
        project["support_status"] = status
        project["functional_support_complete"] = all(status.values()) if status else True
        return bool(project["functional_support_complete"])

    def get_structure_support_summary(self, project_id):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return {}
        self.recompute_support_status(project_id)
        return {
            "project_id": project.get("id"),
            "required": dict(project.get("support_requirements") or {}),
            "counts": dict(project.get("support_counts") or {}),
            "status": dict(project.get("support_status") or {}),
            "functional_support_complete": bool(project.get("functional_support_complete", False)),
        }

    def get_missing_support_requirements(self, project_id):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return {}
        self.recompute_support_status(project_id)
        requirements = dict(project.get("support_requirements") or {})
        counts = dict(project.get("support_counts") or {})
        missing = {}
        for support_type, required in requirements.items():
            required_count = max(0, int(required or 0))
            current_count = max(0, int(counts.get(support_type, 0) or 0))
            deficit = required_count - current_count
            if deficit > 0:
                missing[str(support_type)] = deficit
        return missing

    def find_support_provider_project(self, support_type):
        provider_type = {
            "water": "water_generator",
            "food": "greenhouse",
        }.get(str(support_type or "").strip().lower())
        if not provider_type:
            return None
        candidates = [
            p for p in self.projects.values()
            if isinstance(p, dict) and str(p.get("type") or "").strip().lower() == provider_type
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda p: (
                0 if str(p.get("status") or "") == "complete" else 1,
                0 if bool(p.get("structurally_complete")) else 1,
                0 if bool(p.get("resource_complete")) else 1,
                str(p.get("id") or ""),
            )
        )
        return candidates[0].get("id")

    def find_or_create_connector_project(self, site_id, support_type, author="system"):
        connector_type = self._connector_type_for_support(support_type)
        if not connector_type:
            return None, "unsupported_support_type"
        existing = self.find_connector_project(site_id=site_id, support_type=support_type, include_complete=False)
        existing_project = self.projects.get(str(existing or ""))
        if isinstance(existing_project, dict):
            return existing_project.get("id"), "exists"
        return self.create_project(site_id, structure_type=connector_type, author=author)

    def _connector_type_for_support(self, support_type):
        support_type_norm = str(support_type or "").strip().lower()
        return {
            "water": "water_connector",
            "food": "food_connector",
        }.get(support_type_norm)

    def find_connector_project(self, *, support_type, project_id=None, site_id=None, include_complete=True):
        connector_type = self._connector_type_for_support(support_type)
        if not connector_type:
            return None
        resolved_site = str(site_id or "")
        if not resolved_site and project_id:
            anchor = self.projects.get(str(project_id or ""))
            if isinstance(anchor, dict):
                resolved_site = str(anchor.get("site_id") or "")
        if not resolved_site:
            return None
        candidates = [
            p for p in self.projects.values()
            if isinstance(p, dict)
            and p.get("site_id") == resolved_site
            and str(p.get("type") or "").strip().lower() == connector_type
            and (include_complete or str(p.get("status") or "") != "complete")
        ]
        if candidates:
            candidates.sort(
                key=lambda p: (
                    0 if bool(p.get("structurally_complete")) else 1,
                    0 if bool(p.get("resource_complete")) else 1,
                    0 if bool(p.get("started")) else 1,
                    str(p.get("id") or ""),
                )
            )
            return candidates[0].get("id")
        return None

    def find_attachable_connector(self, project_id, support_type):
        return self.find_connector_project(
            project_id=project_id,
            support_type=support_type,
            include_complete=True,
        )

    def _apply_support_deficit_state(self, project_id, *, sim_time=None, trigger=None):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return False
        missing = self.get_missing_support_requirements(project_id)
        support_deficit_active = bool(project.get("structurally_complete")) and not bool(project.get("functional_support_complete")) and bool(missing)
        snapshot = {
            "project_id": project.get("id"),
            "missing_support": dict(missing),
            "support_counts": dict(project.get("support_counts") or {}),
            "support_requirements": dict(project.get("support_requirements") or {}),
            "status": str(project.get("status") or ""),
            "time": sim_time,
            "trigger": trigger,
        }
        previous_snapshot = dict(project.get("last_support_deficit_snapshot") or {})
        previous_missing = dict(previous_snapshot.get("missing_support") or {})
        previous_status = str(previous_snapshot.get("status") or "")
        project["support_deficit_active"] = bool(support_deficit_active)
        if support_deficit_active:
            project["support_deficit"] = dict(snapshot)
            changed = (previous_missing != snapshot["missing_support"]) or (previous_status != snapshot["status"]) or not bool(previous_snapshot)
            if changed:
                project["last_support_deficit_snapshot"] = dict(snapshot)
            return changed
        if previous_snapshot:
            project["support_deficit_resolved_snapshot"] = {
                "project_id": project.get("id"),
                "status": str(project.get("status") or ""),
                "time": sim_time,
                "trigger": trigger,
            }
            project["support_deficit"] = {}
            project["last_support_deficit_snapshot"] = {}
            return True
        project["support_deficit"] = {}
        return False

    def _required_epistemic_entries(self, project):
        required = {"claim", "evidence"}
        expected_rules = list((project or {}).get("expected_rules") or [])
        if expected_rules:
            required.add("design_note")
        return required

    def _project_physical_completeness(self, project):
        steps = list((project or {}).get("build_steps") or [])
        if not steps:
            return False
        completed = [step for step in steps if bool(step.get("completed"))]
        return len(completed) >= len(steps)

# Epistemic completeness checks whether project claims have sufficient rule/evidence support.
    def _project_epistemic_completeness(self, project):
        workspace = dict((project or {}).get("epistemic_workspace") or {})
        entries = workspace.get("entries") or []
        covered = {str(e.get("entry_type") or "").strip() for e in entries if str(e.get("entry_type") or "").strip()}
        required = self._required_epistemic_entries(project)
        if not required:
            return True
        expected_rules = self._normalize_rule_references((project or {}).get("expected_rules") or [])
        if expected_rules and "design_note" in required and "design_note" not in covered:
            project_id = str((project or {}).get("id") or "")
            if project_id:
                rule_evidence = self.get_project_rule_evidence(project_id)
                if not list((rule_evidence or {}).get("missing_expected_rules") or []):
                    required = set(required)
                    required.discard("design_note")
        return required.issubset(covered)

    def _recompute_project_progress(self, project):
        required = int((project or {}).get("required_resources", {}).get("bricks", 0) or 0)
        staged = int((project or {}).get("staged_resources", {}).get("bricks", 0) or 0)
        staging_ratio = min(1.0, staged / max(1, required)) if required > 0 else 0.0
        build_steps = list((project or {}).get("build_steps") or [])
        completed_steps = sum(1 for step in build_steps if bool(step.get("completed")))
        physical_ratio = min(1.0, completed_steps / max(1, len(build_steps))) if build_steps else 0.0
        epistemic_workspace = dict((project or {}).get("epistemic_workspace") or {})
        entries = list(epistemic_workspace.get("entries") or [])
        epistemic_required = max(1, len(self._required_epistemic_entries(project)))
        epistemic_ratio = min(1.0, len({str(e.get("entry_type") or "") for e in entries if str(e.get("entry_type") or "")}) / epistemic_required)
        progress = max(0.0, min(1.0, (0.2 * staging_ratio) + (0.6 * physical_ratio) + (0.2 * epistemic_ratio)))
        (project or {})["progress"] = progress
        return progress

    def _site_has_capacity(self, site_id, exclude_project_id=None):
        """True when the site can hold one more project.

        ``exclude_project_id`` is for a project that already occupies a slot (it was created
        within capacity): it must not be counted against itself when it is started.
        """
        site = self.sites.get(site_id)
        if not site:
            return False
        occupied = [pid for pid in self._site_project_ids(site_id) if pid != exclude_project_id]
        return len(occupied) < site.capacity

    def _is_site_buildable(self, site_id):
        site_conf = self.site_definitions.get(site_id, {})
        required_bridge = site_conf.get("buildable_when_bridge_complete")
        if required_bridge:
            bridge = self.bridges.get(required_bridge)
            return bool(bridge and bridge.status == "complete")
        return bool(self.sites.get(site_id, ConstructionSite("", "", (0.0, 0.0), 1, False)).buildable)

    def _accessible_sites_from(self, site_id):
        adj = {
            "site_a": {"site_b"},
            "site_b": {"site_a"},
            "site_c": set(),
        }
        if self.bridges["bridge_bc"].status == "complete":
            adj["site_b"].add("site_c")
            adj["site_c"].add("site_b")
        seen = {site_id}
        frontier = [site_id]
        while frontier:
            cur = frontier.pop(0)
            for nxt in adj.get(cur, set()):
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append(nxt)
        return seen

    def can_transport(self, from_site_id, to_site_id):
        if from_site_id == to_site_id:
            return True
        if {from_site_id, to_site_id} == {"site_a", "site_b"}:
            return True
        if {from_site_id, to_site_id} == {"site_b", "site_c"}:
            return self.bridges["bridge_bc"].status == "complete"
        return False

    def reserve_transport(self, agent_name, from_site_id, to_site_id, quantity):
        if agent_name in self._active_transports:
            return False
        quantity = max(1, int(quantity or 1))
        carry = max(1, int(self.parameters["carry_capacity"]))
        if quantity > carry:
            return False
        if not self.can_transport(from_site_id, to_site_id):
            return False
        if self.site_resource_inventory.get(from_site_id, 0) < quantity:
            return False
        self.site_resource_inventory[from_site_id] -= quantity
        self._active_transports[agent_name] = {
            "from_site_id": from_site_id,
            "to_site_id": to_site_id,
            "quantity": quantity,
            "remaining": int(self.parameters["move_time_per_unit"]) * quantity,
        }
        return True

    def is_agent_transporting(self, agent_name):
        return agent_name in self._active_transports

    def _advance_transports(self):
        finished = []
        for agent_name, tx in self._active_transports.items():
            tx["remaining"] -= 1
            if tx["remaining"] <= 0:
                self.site_resource_inventory[tx["to_site_id"]] = self.site_resource_inventory.get(tx["to_site_id"], 0) + tx["quantity"]
                finished.append(agent_name)
        for agent_name in finished:
            self._active_transports.pop(agent_name, None)

    def _consume_resource_for_site(self, site_id, quantity):
        quantity = max(1, int(quantity))
        accessible = self._accessible_sites_from(site_id)
        for candidate_id in sorted(accessible):
            available = self.site_resource_inventory.get(candidate_id, 0)
            if available >= quantity:
                self.site_resource_inventory[candidate_id] -= quantity
                pile = self.resource_nodes.get("pile_a") if candidate_id == "site_a" else self.resource_nodes.get("pile_c") if candidate_id == "site_c" else None
                if pile:
                    pile.quantity = max(0, min(pile.max_quantity, self.site_resource_inventory[candidate_id]))
                return True
        return False

    def _sync_pile_quantity(self, pile):
        pile.quantity = max(0, min(pile.max_quantity, self.site_resource_inventory.get(pile.site_id, 0)))

    def take_from_pile(self, pile_id, quantity=1):
        """Committed pickup: bricks leave the pile when taken, so two agents cannot hold the same brick."""
        pile = self.resource_nodes.get(pile_id)
        quantity = max(1, int(quantity))
        if pile is None or not self.pile_accessible(pile_id):
            return False
        if self.site_resource_inventory.get(pile.site_id, 0) < quantity:
            self._sync_pile_quantity(pile)
            return False
        self.site_resource_inventory[pile.site_id] -= quantity
        self._sync_pile_quantity(pile)
        return True

    def return_to_pile(self, pile_id, quantity=1):
        pile = self.resource_nodes.get(pile_id)
        if pile is None:
            return False
        self.site_resource_inventory[pile.site_id] = self.site_resource_inventory.get(pile.site_id, 0) + max(1, int(quantity))
        self._sync_pile_quantity(pile)
        return True

    def update(self):
        self._advance_transports()
        self.sites["site_c"].buildable = self._is_site_buildable("site_c")
        for project in self.projects.values():
            self.ensure_validation_discussion(project.get("id"))
            prior_status = str(project.get("status") or "")
            self.derive_structural_validity(project)
            required = int(project["required_resources"].get("bricks", 0) or 0)
            delivered = int(project["delivered_resources"].get("bricks", 0) or 0)
            staged = int(project.get("staged_resources", {}).get("bricks", 0) or 0)
            site_bricks = self.site_stock_of(project.get("site_id"), "bricks") if hasattr(self, "site_stock") else 0
            # bricks already in the site's construction zone count: the builder takes them when building (shared by the site's projects)
            project["resource_complete"] = required > 0 and delivered + site_bricks >= required
            project["build_ready"] = required > 0 and staged + site_bricks >= required
            project["structurally_complete"] = self._project_physical_completeness(project)
            self.recompute_support_status(project.get("id"))
            self._recompute_project_progress(project)
            readiness = self.evaluate_project_validation_readiness(project.get("id"))
            project["epistemically_supported"] = bool(readiness.get("epistemic_ready", False))
            project["ready_for_validation"] = bool(readiness.get("validation_ready", False))
            transition_key = str(project.get("id") or "")
            prior_validation_ready = bool(project.get("_last_validation_ready", False))
            project["_last_validation_ready"] = bool(readiness.get("validation_ready", False))
            if prior_validation_ready != project["_last_validation_ready"]:
                self.LOGGER.info("project_validation_readiness_evaluated", extra={"readiness": readiness})
                self.LOGGER.info(
                    "project_validation_readiness_satisfied" if project["_last_validation_ready"] else "project_validation_readiness_blocked",
                    extra={"readiness": readiness},
                )
                if readiness.get("repair_options"):
                    self.LOGGER.info("project_validation_repair_options_identified", extra={"readiness": readiness})
            if not project.get("started"):
                project["status"] = "not_started"
                project["in_progress"] = False
            elif project["structurally_complete"] and project.get("validated_complete"):
                project["status"] = "complete"
                project["in_progress"] = False
            elif project["structurally_complete"] and not bool(project.get("correct", True)):
                project["status"] = "needs_repair"
                project["in_progress"] = True
                project["validated_complete"] = False
            elif readiness.get("validation_ready", False):
                project["status"] = "ready_for_validation"
                project["in_progress"] = True
                project["validated_complete"] = False
            else:
                project["status"] = "in_progress"
                project["in_progress"] = True
                project["validated_complete"] = False
            if project["status"] == "ready_for_validation":
                # A tentative owner hint only: it is cleared (and not re-created) if that agent never actually commits
                # to the closure (see decline_uncommitted_closure); an actual commitment goes through claim_project_closure.
                if not project.get("closure_owner") and not project.get("closure_assignment_declined"):
                    preferred_owner = project.get("last_actor")
                    if not preferred_owner:
                        builders = sorted(project.get("builders", []))
                        preferred_owner = builders[0] if builders else None
                    if preferred_owner:
                        project["closure_owner"] = preferred_owner
                        project["closure_status"] = "assigned"
                        if project.get("closure_started_at") is None:
                            project["closure_started_at"] = project.get("last_event_time")
                        self._closure_reservations[project["id"]] = {
                            "agent": preferred_owner,
                            "expires_at": float("inf"),
                        }
            elif prior_status == "ready_for_validation":
                project["closure_status"] = "idle"
                project["closure_owner"] = None
                project["closure_started_at"] = None
                project["closure_attempt_count"] = 0
                project["closure_assignment_declined"] = False
                self._closure_reservations.pop(project.get("id"), None)
            discussion = project.get("validation_discussion") or {}
            if isinstance(discussion, dict):
                if str(project.get("status")) == "ready_for_validation":
                    discussion["stagnation_count"] = int(discussion.get("stagnation_count", 0) or 0) + 1
                else:
                    discussion["stagnation_count"] = 0
                project["validation_discussion"] = discussion
            self._apply_support_deficit_state(project.get("id"), trigger="update")

    def get_active_projects(self):
        return [p for p in self.projects.values() if p.get("started") and p["status"] != "complete"]

    def start_project(self, project_id):
        resolved_id = self.resolve_project_id(project_id, create_if_missing=True)
        project = self.projects.get(resolved_id)
        if not project:
            return False, "project_not_found"
        site_id = project["site_id"]
        if not self._is_site_buildable(site_id):
            return False, "site_not_buildable"
        if not project.get("started"):
            if not self._site_has_capacity(site_id, exclude_project_id=resolved_id):
                return False, "site_capacity_reached"
            project["started"] = True
            if resolved_id not in self.sites[site_id].started_structures:
                self.sites[site_id].started_structures.append(resolved_id)
        self.update()
        self.update_project_provenance(resolved_id, event="project_started", sim_time=None)
        return True, "started"

# Resource delivery updates inventory readiness, but does not imply structural or epistemic completion.
    def deliver_resource(self, project_id, resource_type, quantity=1, from_carried=False, source_pile_id=None):
        resolved_id = self.resolve_project_id(project_id, create_if_missing=True)
        project = self.projects.get(resolved_id)
        if not project or resource_type != "bricks":
            return False
        started, _reason = self.start_project(resolved_id)
        if not started:
            return False
        if not from_carried and not self._consume_resource_for_site(project["site_id"], quantity):
            return False
        required = int(project["required_resources"].get(resource_type, 0) or 0)
        current = int(project["delivered_resources"].get(resource_type, 0) or 0)
        delivered_next = min(required, current + int(quantity))
        if from_carried and source_pile_id and current + int(quantity) > delivered_next:
            self.return_to_pile(source_pile_id, current + int(quantity) - delivered_next)  # the part of a load the project no longer needs
        project["delivered_resources"][resource_type] = delivered_next
        staged_state = dict(project.get("staged_resources") or {})
        staged_state[resource_type] = min(required, int(staged_state.get(resource_type, 0) or 0) + int(quantity))
        project["staged_resources"] = staged_state
        self.update()
        self.update_project_provenance(resolved_id, event="project_materials_staged", sim_time=None)
        return True


# Build steps change physical structure state and can deposit DIK artifacts used later in validation.
    def execute_build_step(self, project_id, *, actor=None, sim_time=None, requested_component=None, intended_option=None, realized_option=None, slipped=False, fidelity=None, episode=None):
        resolved_id = self.resolve_project_id(project_id, create_if_missing=True)
        project = self.projects.get(resolved_id)
        if not project:
            return False, "project_not_found", None
        started, reason = self.start_project(resolved_id)
        if not started:
            return False, reason, None
        if self._draw_bricks_for_project(project):
            self.update()
        if not bool(project.get("build_ready", False)):
            return False, "materials_not_staged", None
        steps = list(project.get("build_steps") or [])
        pending = [step for step in steps if not bool(step.get("completed"))]
        if not pending:
            return False, "already_physically_complete", None
        step = pending[0]
        if requested_component:
            matched = next((candidate for candidate in pending if str(candidate.get("component")) == str(requested_component)), None)
            if matched is not None:
                step = matched
        spec = self.specified_slot(project.get("type"), step.get("component"))
        if spec is not None:
            # A step that involves a specification choice cannot be built until a Pilot names an option; nothing fills it in.
            if intended_option is None:
                return False, "specification_required", None
            if str(intended_option) not in spec.options or (realized_option is not None and str(realized_option) not in spec.options):
                return False, "design_option_not_offered", None
        # Materials follow the INTENDED option (what was fetched); a slip changes how it is realized, not what was carried.
        if self._claim_step_materials(project, step.get("component"), None if intended_option is None else str(intended_option), slot_id=spec.slot_id if spec else None):
            self.update_project_provenance(resolved_id, event="project_materials_needed", actor=actor, sim_time=sim_time)
            return False, "materials_needed", None
        step["completed"] = True
        step["completed_at"] = sim_time
        step["completed_by"] = actor
        project["build_steps"] = steps
        if spec is not None:
            self.realize_specification(
                resolved_id, slot_id=spec.slot_id, intended=str(intended_option), realized=str(realized_option or intended_option), slipped=bool(slipped),
                fidelity=0.0 if fidelity is None else fidelity, actor=actor, sim_time=sim_time, episode=episode,
            )
        if "connector" in str(step.get("component") or ""):
            project.setdefault("connections", []).append(
                {
                    "connection_id": f"{resolved_id}:conn:{len(project.get('connections', []))+1}",
                    "component": step.get("component"),
                    "added_by": actor,
                    "added_at": sim_time,
                }
            )
        self.update()
        self._record_build_step_externalization(
            resolved_id,
            step_component=str(step.get("component") or ""),
            actor=actor,
            sim_time=sim_time,
        )
        self.update_project_provenance(resolved_id, event="project_build_step_completed", actor=actor, sim_time=sim_time)
        if self.layout is not None:
            self.layout.refresh_project(project, sim_time)
        return True, "build_step_completed", dict(step)

    def _record_build_step_externalization(self, project_id, *, step_component, actor=None, sim_time=None):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return
        provenance = dict(project.get("provenance") or {})
        held_rules = list(provenance.get("held_rule_ids_at_build") or [])
        expected_rules = list(project.get("expected_rules") or [])
        relevant_rules = sorted(
            {
                normalize_rule_token(rule_id)
                for rule_id in held_rules + expected_rules
                if normalize_rule_token(rule_id)
            }
        )[:4]
        rule_note = f" with rules {', '.join(relevant_rules)}" if relevant_rules else ""
        note = (
            f"{project.get('type')} build step '{step_component}' completed by {actor or 'unknown'}"
            f"{rule_note}."
        )
        self.record_project_epistemic_externalization(
            project_id,
            entry_type="design_note",
            note=note,
            references=relevant_rules,
            actor=actor,
            sim_time=sim_time,
        )

    def record_project_epistemic_externalization(self, project_id, *, entry_type, note=None, references=None, actor=None, sim_time=None):
        resolved_id = self.resolve_project_id(project_id, create_if_missing=True)
        project = self.projects.get(resolved_id)
        if not project:
            return False
        workspace = dict(project.get("epistemic_workspace") or {})
        entries = list(workspace.get("entries") or [])
        payload = {
            "entry_type": str(entry_type or "claim"),
            "note": str(note or "").strip(),
            "references": self._normalize_rule_references(references),
            "actor": actor,
            "time": sim_time,
        }
        entries.append(payload)
        workspace["entries"] = entries[-20:]
        if payload["entry_type"] == "claim" and payload["note"]:
            workspace["candidate_claim"] = payload["note"]
        if payload["entry_type"] == "uncertainty" and payload["note"]:
            uncertainties = list(workspace.get("uncertainties") or [])
            uncertainties.append(payload["note"])
            workspace["uncertainties"] = uncertainties[-10:]
        workspace["last_updated_at"] = sim_time
        workspace["last_updated_by"] = actor
        project["epistemic_workspace"] = workspace
        evt_map = {
            "claim": "validation_request_externalized",
            "evidence": "validation_support_externalized",
            "uncertainty": "validation_uncertainty_externalized",
            "design_note": "validation_support_externalized",
        }
        self.record_validation_dialogue_event(
            resolved_id,
            event_type=evt_map.get(str(entry_type or "").strip(), "validation_support_externalized"),
            actor=actor,
            payload={"note": payload.get("note"), "references": list(payload.get("references") or [])},
            sim_time=sim_time,
        )
        self.update()
        self.update_project_provenance(resolved_id, event="project_epistemic_externalization_updated", actor=actor, sim_time=sim_time)
        return True

# Validation marks lifecycle closure only after physical, epistemic, and support checks align.
    def record_build_quality(self, project_id, *, correct, actor=None, sim_time=None, cause="build_fidelity"):
        """A build action can introduce an error. Only the construction subsystem writes correctness."""
        project = self.projects.get(project_id)
        if not project or bool(correct):
            return False
        if project.get("correct", True) is False:
            return False
        project["correct"] = False
        self.update_project_provenance(project_id, event="build_error_introduced", actor=actor, sim_time=sim_time)
        project["last_build_error"] = {"actor": actor, "time": sim_time, "cause": cause}
        return True

    @staticmethod
    def observed_validation_failure(project):
        """True once a validation attempt on this project has actually failed and no repair has been applied since.

        This is the only correctness-related fact agents legitimately hold: it comes from an observed action outcome
        (``mark_validated(False)`` sets closure_status 'failed'), never from the hidden ``correct`` flag.
        """
        if not isinstance(project, dict) or project.get("validated_complete"):
            return False
        return str(project.get("closure_status") or "") == "failed" and bool(project.get("validation_attempted"))

    @classmethod
    def observable_status(cls, project):
        """Status as agents may know it. ``update()`` derives the truth status 'needs_repair' from the hidden ``correct``
        flag as soon as a build error is introduced; until a failed validation is observed the project reads as an ordinary
        one (validation-ready or in progress)."""
        status = str((project or {}).get("status") or "")
        if status == "needs_repair" and not cls.observed_validation_failure(project):
            return "ready_for_validation" if project.get("ready_for_validation") else "in_progress"
        return status

    def repair_project(self, project_id, *, actor=None, sim_time=None):
        """Apply a repair: clears a recorded build error. It does not validate the project."""
        project = self.projects.get(project_id)
        if not project or not project.get("started"):
            return False
        was_incorrect = project.get("correct", True) is False
        project["correct"] = True
        project["validated_complete"] = False
        if was_incorrect:
            project["repair_count"] = int(project.get("repair_count", 0) or 0) + 1
            project["awaiting_revalidation"] = True
        if str(project.get("closure_status") or "") == "failed":
            project["closure_status"] = "idle"  # the failed attempt is superseded; the outcome is only known on revalidation
            project["closure_owner"] = None
            self._closure_reservations.pop(project_id, None)
        self.update_project_provenance(project_id, event="repair_applied" if was_incorrect else "repair_noop", actor=actor, sim_time=sim_time)
        self.update()
        return was_incorrect

    def mark_validated(
        self,
        project_id,
        is_valid=True,
        *,
        actor=None,
        sim_time=None,
        held_data_ids=None,
        held_information_ids=None,
        held_rule_ids=None,
        team_rule_snapshot_ids=None,
        event=None,
    ):
        project = self.projects.get(project_id)
        if not project:
            return
        if not project.get("started"):
            return
        project["validation_attempted"] = True
        project["last_validation_attempt_time"] = sim_time
        project["last_validation_was_revalidation"] = bool(project.pop("awaiting_revalidation", False))
        if not is_valid:
            # Validation OBSERVES: a failed validation does not change the artifact's structural validity (see derive_structural_validity).
            project["validated_complete"] = False
            project["status"] = "needs_repair"
            project["in_progress"] = True
            project["closure_status"] = "failed"
            project["closure_owner"] = actor or project.get("closure_owner")
            self.update_project_provenance(
                project_id,
                event=str(event or "validation_failed"),
                actor=actor,
                sim_time=sim_time,
                held_data_ids=held_data_ids,
                held_information_ids=held_information_ids,
                held_rule_ids=held_rule_ids,
                team_rule_snapshot_ids=team_rule_snapshot_ids,
            )
            return
        support_ready = self.recompute_support_status(project_id)
        readiness = self.evaluate_project_validation_readiness(project_id, actor=actor)
        if bool(readiness.get("validation_ready", False)) and support_ready:
            project["validated_complete"] = True
            project["status"] = "complete"
            project["in_progress"] = False
            project["closure_status"] = "validated"
            project["closure_owner"] = actor or project.get("closure_owner")
            self._closure_reservations.pop(project_id, None)
        else:
            project["validated_complete"] = False
            project["status"] = "in_progress"
            project["in_progress"] = True
        self._apply_support_deficit_state(project_id, sim_time=sim_time, trigger="mark_validated")
        self.update_project_provenance(
            project_id,
            event=str(event or ("validation_passed" if is_valid else "validation_failed")),
            actor=actor,
            sim_time=sim_time,
            held_data_ids=held_data_ids,
            held_information_ids=held_information_ids,
            held_rule_ids=held_rule_ids,
            team_rule_snapshot_ids=team_rule_snapshot_ids,
        )

    def claim_project_closure(self, project_id, agent_name, *, now_ts=0.0, ttl_s=12.0):
        project_id = str(project_id or "")
        agent_name = str(agent_name or "")
        if not project_id or project_id not in self.projects or not agent_name:
            return False
        project = self.projects.get(project_id)
        if not isinstance(project, dict):
            return False
        reservation = self._closure_reservations.get(project_id)
        expires_at = float((reservation or {}).get("expires_at", -1.0) or -1.0)
        owner = (reservation or {}).get("agent")
        if reservation and owner != agent_name and expires_at > float(now_ts):
            return False
        if (
            project.get("closure_owner")
            and str(project.get("closure_owner")) != agent_name
            and str(project.get("status")) == "ready_for_validation"
            and str(project.get("closure_status")) in {"assigned", "in_progress"}
        ):
            return False
        self._closure_reservations[project_id] = {
            "agent": agent_name,
            "expires_at": float(now_ts) + max(1.0, float(ttl_s)),
        }
        if project.get("closure_owner") != agent_name:
            project["closure_owner"] = agent_name
            project["closure_started_at"] = float(now_ts)
            project["closure_attempt_count"] = 0
        project["closure_status"] = "in_progress"
        return True

    def decline_uncommitted_closure(self, project_id, *, agent_name):
        """Clear a tentative (status 'assigned') closure owner that never committed. Returns True if cleared."""
        project_id = str(project_id or "")
        project = self.projects.get(project_id)
        if not isinstance(project, dict):
            return False
        if str(project.get("closure_owner") or "") != str(agent_name) or str(project.get("closure_status") or "") != "assigned":
            return False
        self._closure_reservations.pop(project_id, None)
        project["closure_owner"] = None
        project["closure_started_at"] = None
        project["closure_status"] = "idle"
        project["closure_assignment_declined"] = True
        return True

    def release_project_closure(self, project_id, *, agent_name=None):
        project_id = str(project_id or "")
        if not project_id:
            return
        reservation = self._closure_reservations.get(project_id)
        if not reservation:
            return
        if agent_name is not None and str(reservation.get("agent")) != str(agent_name):
            return
        self._closure_reservations.pop(project_id, None)
        project = self.projects.get(project_id)
        if isinstance(project, dict):
            project["closure_owner"] = None
            project["closure_started_at"] = None
            project["closure_status"] = "idle"
            project["closure_assignment_declined"] = True  # a released closure is not silently re-assigned to someone uncommitted

    def project_closure_owner(self, project_id, *, now_ts=0.0):
        project_id = str(project_id or "")
        if not project_id:
            return None
        project = self.projects.get(project_id)
        reservation = self._closure_reservations.get(project_id)
        if not reservation:
            return project.get("closure_owner") if isinstance(project, dict) else None
        if float(reservation.get("expires_at", -1.0) or -1.0) <= float(now_ts):
            self._closure_reservations.pop(project_id, None)
            return None
        return reservation.get("agent")

    def note_project_closure_attempt(self, project_id, *, actor=None, sim_time=None):
        project = self.projects.get(project_id)
        if not isinstance(project, dict):
            return
        project["closure_attempt_count"] = int(project.get("closure_attempt_count", 0) or 0) + 1
        project["closure_status"] = "in_progress"
        if actor:
            project["closure_owner"] = actor
        if project.get("closure_started_at") is None:
            project["closure_started_at"] = sim_time

    def assign_builder(self, project_id, agent_name):
        resolved_id = self.resolve_project_id(project_id, create_if_missing=True)
        project = self.projects.get(resolved_id)
        if not project:
            return
        project["builders"].add(agent_name)
        self.start_project(resolved_id)
        self.update_project_provenance(resolved_id, event="builder_assigned", actor=agent_name, sim_time=None)

    def add_connector(self, from_project_id, to_project_id, connector_type="generic"):
        start_id = self.resolve_project_id(from_project_id, create_if_missing=False)
        end_id = self.resolve_project_id(to_project_id, create_if_missing=False)
        if not start_id or not end_id:
            return False, "unknown_structure_reference"
        start_project = self.projects.get(start_id)
        end_project = self.projects.get(end_id)
        if not start_project or not end_project:
            return False, "project_not_found"
        if start_project.get("site_id") != end_project.get("site_id"):
            return False, "cross_site_connectors_not_allowed"
        connector_id = f"connector_{len(self.connectors) + 1:03d}"
        self.connectors.append(
            {
                "connector_id": connector_id,
                "connector_type": str(connector_type or "generic"),
                "from_project_id": start_id,
                "to_project_id": end_id,
                "site_id": start_project.get("site_id"),
            }
        )
        return True, connector_id

    def _connector_endpoints_legal(self, support_type, type_a, type_b):
        """Direct-connection legality: one provider endpoint and one consumer endpoint of the right kinds.

        The kinds come from the task package support model (water: generator -> housing or greenhouse;
        food: greenhouse -> housing). Legality is about what may be physically connected; it deliberately says
        nothing about how many structures a provider can effectively serve (an overconnected provider is a
        representable, detectable design state, evaluated by modules/support_accounting.py).
        """
        from modules.support_accounting import load_support_model

        task_id = getattr(self.task_model, "task_id", None) or "mars_colony"
        if not hasattr(self, "_support_model_cache"):
            self._support_model_cache = {}
        if task_id not in self._support_model_cache:
            try:
                self._support_model_cache[task_id] = load_support_model(task_id)
            except FileNotFoundError:
                self._support_model_cache[task_id] = None
        model = getattr(self, "run_support_model", None) or self._support_model_cache[task_id]
        a, b = str(type_a or "").strip().lower(), str(type_b or "").strip().lower()
        if model is None:  # task package without a support model: previous endpoint rule
            expected_pair = {"house", "housing", "water_generator"} if support_type == "water" else {"house", "housing", "greenhouse"}
            return {a, b}.issubset(expected_pair) and bool({"house", "housing"} & {a, b})
        kind_of_type = {t: kind for kind, types in model["structure_types"].items() for t in types}
        rule = model["link_endpoints"][support_type]
        kinds = (kind_of_type.get(a), kind_of_type.get(b))
        return (kinds[0] == rule["provider"] and kinds[1] in rule["consumers"]) or (kinds[1] == rule["provider"] and kinds[0] in rule["consumers"])

    def attach_connector(self, connector_project_id, *, from_project_id, to_project_id, actor=None, sim_time=None):
        connector_id = str(connector_project_id or "")
        connector = self.projects.get(connector_id)
        if not isinstance(connector, dict):
            return False, "connector_project_not_found"
        connector_type = str(connector.get("type") or "").strip().lower()
        if connector_type not in {"food_connector", "water_connector"}:
            return False, "unsupported_connector_type"
        start_id = self.resolve_project_id(from_project_id, create_if_missing=False)
        end_id = self.resolve_project_id(to_project_id, create_if_missing=False)
        if not start_id or not end_id:
            return False, "unknown_structure_reference"
        start_project = self.projects.get(start_id)
        end_project = self.projects.get(end_id)
        if not isinstance(start_project, dict) or not isinstance(end_project, dict):
            return False, "project_not_found"
        support_type = "water" if connector_type == "water_connector" else "food"
        if not self._connector_endpoints_legal(support_type, start_project.get("type"), end_project.get("type")):
            return False, "invalid_connector_endpoint_types"
        if start_id == end_id:
            return False, "self_connection"
        pair = {start_id, end_id}
        if any(c.get("connection_type") == support_type and {c.get("from_project_id"), c.get("to_project_id")} == pair for c in self.connectors):
            return False, "already_connected"  # one physical direct connection counts once (it never inflates a house support count)
        run, run_blocker = self._plan_link_run(connector, start_id, end_id)
        if run_blocker:
            return False, run_blocker
        links = connector.setdefault("connections", [])
        link_payload = {
            "connection_id": f"{connector_id}:link:{len(links)+1}",
            "connection_type": support_type,
            "from_project_id": start_id,
            "to_project_id": end_id,
            # Telemetry only: connector spacing/site abstraction is unresolved in the human-task sources, so a connection
            # between structures at different sites is neither forbidden nor endorsed here.
            "cross_site_connection": str(start_project.get("site_id") or "") != str(end_project.get("site_id") or ""),
            "added_by": actor,
            "added_at": sim_time,
        }
        if run is not None:
            plan, material, colour, charged = run
            if charged:
                self._draw_run_material(material, plan["run_units"], [start_project.get("site_id"), end_project.get("site_id")])
                used = connector.setdefault("materials_used", {})
                used[material] = int(used.get(material, 0) or 0) + int(plan["run_units"])
            self.layout.commit_link(plan, link_id=link_payload["connection_id"], connector_project_id=connector_id, material=material, colour=colour, sim_time=sim_time)
            link_payload.update({"run_studs": plan["run_studs"], "run_units": plan["run_units"] if charged else 0, "run_material": material})
        links.append(link_payload)
        self.connectors.append({"connector_project_id": connector_id, **link_payload})
        start_project.setdefault("connections", []).append({"via_connector_project_id": connector_id, **link_payload})
        end_project.setdefault("connections", []).append({"via_connector_project_id": connector_id, **link_payload})
        for house_id in {start_id, end_id}:
            candidate = self.projects.get(house_id)
            if not isinstance(candidate, dict):
                continue
            if str(candidate.get("type") or "") not in {"house", "housing"}:
                continue
            counts = dict(candidate.get("support_counts") or {})
            counts[support_type] = int(counts.get(support_type, 0) or 0) + 1
            candidate["support_counts"] = counts
            self.recompute_support_status(house_id)
        self.update_project_provenance(connector_id, event="connector_attached", actor=actor, sim_time=sim_time)
        return True, "attached"

    def get_support_deficit_report(self):
        """Read-only observation of structures whose attached-link support requirements are unmet.

        Reports the condition and the legal direct-connection options that would address it. It never
        creates projects, builds connectors or attaches links: choosing to act is the Pilot's decision
        (via connect_structures); only the already-built options are listed, nothing is arranged for it.
        """
        options = self.list_connection_options()
        report = []
        for project in sorted((p for p in self.projects.values() if isinstance(p, dict)), key=lambda p: str(p.get("id") or "")):
            if str(project.get("type") or "").strip().lower() not in {"house", "housing"} or not project.get("structurally_complete"):
                continue
            counts = dict(project.get("support_counts") or {})
            missing = {
                str(k): int(v or 0) - int(counts.get(k, 0) or 0)
                for k, v in dict(project.get("support_requirements") or {}).items()
                if int(v or 0) - int(counts.get(k, 0) or 0) > 0
            }
            if not missing:
                continue
            pid = project.get("id")
            report.append(
                {
                    "structure_id": pid,
                    "structure_type": project.get("type"),
                    "missing_support": missing,
                    "legal_connect_options": [
                        o for o in options if pid in (o["from_project_id"], o["to_project_id"]) and o["connection_type"] in missing
                    ],
                }
            )
        return report

    def check_connection(self, connector_project_id, from_project_id, to_project_id):
        """Read-only legality of one direct connection: (legal, blockers). Never mutates the connector graph.

        Legality is about what may be physically connected now (structures exist and are built, connector kind
        matches the endpoint kinds, the pair is not already linked). It says nothing about whether a provider can
        effectively serve the link; over-connection stays a representable design state.
        """
        blockers = []
        connector = self.projects.get(str(connector_project_id or ""))
        if not isinstance(connector, dict):
            return False, ["connector_project_not_found"]
        connector_type = str(connector.get("type") or "").strip().lower()
        if connector_type not in {"food_connector", "water_connector"}:
            return False, ["unsupported_connector_type"]
        start_id = self.resolve_project_id(from_project_id, create_if_missing=False)
        end_id = self.resolve_project_id(to_project_id, create_if_missing=False)
        start_project = self.projects.get(start_id) if start_id else None
        end_project = self.projects.get(end_id) if end_id else None
        if not isinstance(start_project, dict) or not isinstance(end_project, dict):
            return False, ["unknown_structure_reference"]
        if start_id == end_id:
            blockers.append("self_connection")
        support_type = "water" if connector_type == "water_connector" else "food"
        if not self._connector_endpoints_legal(support_type, start_project.get("type"), end_project.get("type")):
            blockers.append("invalid_connector_endpoint_types")
        if not bool(connector.get("structurally_complete")):
            blockers.append("connector_not_structurally_complete")
        for endpoint in (start_project, end_project):
            if not bool(endpoint.get("structurally_complete")):
                blockers.append("endpoint_not_structurally_complete")
                break
        pair = {start_id, end_id}
        for link in self.connectors:
            if link.get("connection_type") == support_type and {link.get("from_project_id"), link.get("to_project_id")} == pair:
                blockers.append("already_connected")
                break
        if not blockers:
            _plan, run_blocker = self._plan_link_run(connector, start_id, end_id)
            if run_blocker:
                blockers.append(run_blocker)
        return not blockers, blockers

    CONNECTOR_TYPES = ("food_connector", "water_connector")

    def _plan_link_run(self, connector, start_id, end_id):
        """Read-only. ((plan, material, colour, charged) or None, blocker or None) for the connector run between two structures.

        The run is laid on the ground from an endpoint on one structure to an endpoint on the other (modules/build_space.py); it uses
        ceil(run studs / 4) units of the connector's material. Those come from the endpoints' site stock first, then from any reachable
        pile (fetching them is not modelled as separate cart trips). Charged only with the typed inventory (task package v2)."""
        if self.layout is None:
            return None, None
        plan, blocker = self.layout.plan_link(start_id, end_id)
        if plan is None:
            return None, blocker
        ctype = str(connector.get("type") or "").strip().lower()
        slot = "food_connector_colour" if ctype == "food_connector" else "water_connector_colour"
        from modules.build_space import DEFAULT_RUN_COLOUR, RUN_MATERIAL

        colour = ((connector.get("specification") or {}).get(slot) or {}).get("realized") or DEFAULT_RUN_COLOUR.get(ctype, "dark_blue")
        material = RUN_MATERIAL.get(colour, "bricks")
        charged = bool(self.typed_materials and self.layout.params.get("link_run_cost", True))
        if charged:
            sites = {self.projects[start_id].get("site_id"), self.projects[end_id].get("site_id")}
            have = sum(self.site_stock_of(s, material) for s in sites if s)
            have += sum(self.pile_holds(pid, material) for pid in self.resource_nodes if self.pile_accessible(pid))
            if have < plan["run_units"]:
                return None, "connector_run_materials_insufficient"
        return (plan, material, colour, charged), None

    def _draw_run_material(self, material, units, sites):
        left = int(units)
        for site in dict.fromkeys(s for s in sites if s):
            left -= self._draw_from_site(site, material, left)
        for pid in sorted(self.resource_nodes):
            if left <= 0:
                break
            take = min(left, self.pile_holds(pid, material)) if self.pile_accessible(pid) else 0
            if take > 0 and self.take_material_from_pile(pid, material, take):
                left -= take
        return int(units) - left

    def valid_connector_links(self, project):
        """The connector project's link entries that are real direct connections: both endpoint structures exist and the endpoint kinds are legal for this
        connector type (food: greenhouse -> housing; water: generator -> housing | greenhouse, per the task package). Build-step records have no endpoints
        and are not links. Read-only."""
        ptype = str((project or {}).get("type") or "").strip().lower()
        if ptype not in self.CONNECTOR_TYPES:
            return []
        support_type = "water" if ptype == "water_connector" else "food"
        out, seen = [], set()
        for entry in (project.get("connections") or []):
            if not isinstance(entry, dict) or not entry.get("from_project_id") or not entry.get("to_project_id"):
                continue
            a, b = self.projects.get(entry["from_project_id"]), self.projects.get(entry["to_project_id"])
            if not isinstance(a, dict) or not isinstance(b, dict) or entry["from_project_id"] == entry["to_project_id"]:
                continue
            if not self._connector_endpoints_legal(support_type, a.get("type"), b.get("type")):
                continue
            key = frozenset((entry["from_project_id"], entry["to_project_id"]))
            if key in seen:
                continue  # a duplicate link is the same direct connection
            seen.add(key)
            out.append(entry)
        return out

    def list_connection_options(self):
        """Read-only: every currently legal (connector, endpoint, endpoint) direct connection."""
        options = []
        projects = sorted((p for p in self.projects.values() if isinstance(p, dict)), key=lambda p: str(p.get("id") or ""))
        connectors = [p for p in projects if str(p.get("type") or "").strip().lower() in {"food_connector", "water_connector"} and p.get("structurally_complete")]
        structures = [p for p in projects if str(p.get("type") or "").strip().lower() in {"house", "housing", "greenhouse", "water_generator"} and p.get("structurally_complete")]
        for connector in connectors:
            support_type = "water" if str(connector.get("type")).strip().lower() == "water_connector" else "food"
            for i, a in enumerate(structures):
                for b in structures[i + 1:]:
                    if not self._connector_endpoints_legal(support_type, a.get("type"), b.get("type")):
                        continue
                    legal, _ = self.check_connection(connector["id"], a["id"], b["id"])
                    if legal:
                        options.append({"connector_project_id": connector["id"], "from_project_id": a["id"], "to_project_id": b["id"], "connection_type": support_type})
        return options

    def get_project_rule_evidence(self, project_id):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return {
                "project_id": str(project_id or ""),
                "expected_rules": [],
                "supported_rules": [],
                "missing_expected_rules": [],
                "evidence_by_rule": {},
            }
        expected_rules = self._normalize_rule_references(project.get("expected_rules") or [])
        evidence_by_rule = {}

        def add_evidence(rule_id, payload):
            rid = normalize_rule_token(rule_id)
            if not rid:
                return
            evidence_by_rule.setdefault(rid, []).append(payload)

        for rid in expected_rules:
            add_evidence(rid, {"source": "expected_rules", "project_expected": True})

        workspace = dict(project.get("epistemic_workspace") or {})
        for entry in list(workspace.get("entries") or []):
            refs = self._normalize_rule_references((entry or {}).get("references") or [])
            refs += self._normalize_rule_references((entry or {}).get("rules") or [])
            for rid in refs:
                add_evidence(
                    rid,
                    {
                        "source": "workspace",
                        "entry_type": str((entry or {}).get("entry_type") or ""),
                        "actor": (entry or {}).get("actor"),
                    },
                )

        provenance = dict(project.get("provenance") or {})
        for rid in self._normalize_rule_references(provenance.get("held_rule_ids_at_build") or []):
            add_evidence(rid, {"source": "provenance", "field": "held_rule_ids_at_build"})
        for rid in self._normalize_rule_references(provenance.get("team_rule_snapshot_ids") or []):
            add_evidence(rid, {"source": "provenance", "field": "team_rule_snapshot_ids"})

        discussion = dict(project.get("validation_discussion") or {})
        for item in list(discussion.get("support_items") or []):
            refs = self._normalize_rule_references((item or {}).get("references") or [])
            payload_refs = self._normalize_rule_references(((item or {}).get("payload") or {}).get("references") or [])
            for rid in sorted(set(refs + payload_refs)):
                add_evidence(rid, {"source": "validation_discussion_support", "event": (item or {}).get("event")})
        raw_candidate_claim = discussion.get("candidate_claim")
        candidate_claim = dict(raw_candidate_claim) if isinstance(raw_candidate_claim, dict) else {}
        for rid in self._normalize_rule_references(candidate_claim.get("references") or []):
            add_evidence(rid, {"source": "validation_discussion_candidate_claim", "actor": candidate_claim.get("actor")})

        for conn in list(project.get("connections") or []):
            refs = self._normalize_rule_references((conn or {}).get("references") or [])
            for rid in refs:
                add_evidence(rid, {"source": "connection_record", "connection_id": (conn or {}).get("connection_id")})
        connector_project_ids = {
            str((conn or {}).get("via_connector_project_id") or "")
            for conn in list(project.get("connections") or [])
            if str((conn or {}).get("via_connector_project_id") or "")
        }
        for connector in list(self.connectors or []):
            connector_project_id = str((connector or {}).get("connector_project_id") or "")
            if connector_project_id not in connector_project_ids:
                continue
            refs = self._normalize_rule_references((connector or {}).get("references") or [])
            for rid in refs:
                add_evidence(rid, {"source": "connector_registry", "connector_project_id": connector_project_id})

        supported_rules = sorted(evidence_by_rule.keys())
        missing_expected_rules = sorted(set(expected_rules) - set(supported_rules))
        return {
            "project_id": str(project.get("id") or project_id or ""),
            "expected_rules": expected_rules,
            "supported_rules": supported_rules,
            "missing_expected_rules": missing_expected_rules,
            "evidence_by_rule": evidence_by_rule,
        }

    def evaluate_project_validation_readiness(self, project_id, actor=None, agent_supported_rules=None):
        project = self.projects.get(str(project_id or ""))
        if not isinstance(project, dict):
            return {
                "project_id": str(project_id or ""),
                "physical_ready": False,
                "support_ready": False,
                "rule_ready": False,
                "epistemic_ready": False,
                "validation_ready": False,
                "missing_rules": [],
                "missing_epistemic_functions": ["claim", "evidence"],
                "blockers": ["project_not_found"],
                "repair_options": [{"action": "continue_construction", "reason": "project_not_found"}],
                "evidence_summary": {},
            }

        workspace = dict(project.get("epistemic_workspace") or {})
        discussion = dict(project.get("validation_discussion") or {})
        provenance = dict(project.get("provenance") or {})
        expected_rules = self._normalize_rule_references(project.get("expected_rules") or [])
        rule_evidence = self.get_project_rule_evidence(project.get("id"))

        supported_rules = set(rule_evidence.get("supported_rules") or [])
        if agent_supported_rules is not None:
            supported_rules.update(self._normalize_rule_references(agent_supported_rules))
        missing_rules = sorted(set(expected_rules) - supported_rules)

        physical_ready = bool(project.get("structurally_complete", False))
        is_connector = str(project.get("type") or "").strip().lower() in self.CONNECTOR_TYPES
        connector_link_ready = (not is_connector) or bool(self.valid_connector_links(project))
        support_missing = self.get_missing_support_requirements(project.get("id"))
        support_ready = bool(project.get("functional_support_complete", False)) or not bool(support_missing)
        rule_ready = not bool(missing_rules)

        entries = list(workspace.get("entries") or [])
        workspace_types = {str((e or {}).get("entry_type") or "").strip().lower() for e in entries}
        candidate_claim = str(workspace.get("candidate_claim") or "").strip()
        discussion_claim = dict(discussion.get("candidate_claim") or {}) if isinstance(discussion.get("candidate_claim"), dict) else {}
        claim_ready = bool("claim" in workspace_types or candidate_claim or str(discussion_claim.get("claim") or "").strip())

        support_items = [item for item in list(discussion.get("support_items") or []) if isinstance(item, dict)]
        meaningful_provenance_events = [
            e for e in list(provenance.get("events") or [])
            if str((e or {}).get("event") or "") in {"build_step_completed", "connector_attached", "validation_support_externalized", "epistemic_externalized"}
        ]
        rule_evidence_support = bool(expected_rules) and not bool(rule_evidence.get("missing_expected_rules"))
        connector_support_evidence = bool(project.get("functional_support_complete", False)) and bool(project.get("support_requirements"))
        evidence_ready = bool(
            "evidence" in workspace_types
            or support_items
            or rule_evidence_support
            or connector_support_evidence
            or meaningful_provenance_events
        )

        design_required = bool(expected_rules)
        design_ready = bool("design_note" in workspace_types) or any(
            str((e or {}).get("event") or "") in {"build_step_completed", "epistemic_externalized"}
            and str((e or {}).get("note") or "").strip()
            for e in meaningful_provenance_events
        )

        missing_epistemic_functions = []
        if not claim_ready:
            missing_epistemic_functions.append("claim")
        if not evidence_ready:
            missing_epistemic_functions.append("evidence")
        if design_required and not design_ready:
            missing_epistemic_functions.append("design_note")

        epistemic_ready = not bool(missing_epistemic_functions)
        validation_ready = bool(physical_ready and support_ready and rule_ready and epistemic_ready and connector_link_ready)

        blockers = []
        if not physical_ready:
            blockers.append("physical_incomplete")
        if not connector_link_ready:
            blockers.append("connector_has_no_valid_endpoint_link")  # a connector is a direct connection: with no endpoints it connects nothing, so it cannot be validated
        if not support_ready:
            blockers.append("missing_functional_support")
        blockers.extend([f"missing_expected_rule:{rid}" for rid in missing_rules])
        blockers.extend([f"missing_epistemic_function:{fn}" for fn in missing_epistemic_functions])
        if (not epistemic_ready) and "epistemic_sufficiency_low_for_validation" not in blockers:
            blockers.append("epistemic_sufficiency_low_for_validation")

        repair_options = []
        if not physical_ready:
            repair_options.append({"action": "continue_construction"})
        if not connector_link_ready:
            repair_options.append({"action": "connect_structures", "reason": "connector_has_no_valid_endpoint_link"})
        if not support_ready:
            for support_type, qty in sorted((support_missing or {}).items()):
                repair_options.append({"action": "build_or_attach_connector", "support_type": support_type, "quantity": int(qty or 0)})
        for rid in missing_rules:
            repair_options.extend([
                {"action": "inspect_role_source", "rule_id": rid},
                {"action": "ask_role_authority", "rule_id": rid},
                {"action": "externalize_rule_evidence", "rule_id": rid},
            ])
        if "claim" in missing_epistemic_functions:
            repair_options.append({"action": "externalize_claim"})
        if "evidence" in missing_epistemic_functions:
            repair_options.extend([
                {"action": "externalize_evidence"},
                {"action": "consult_artifact"},
                {"action": "ask_teammate_for_support"},
            ])
        if "design_note" in missing_epistemic_functions:
            repair_options.append({"action": "externalize_design_note"})

        return {
            "project_id": str(project.get("id") or project_id or ""),
            "physical_ready": physical_ready,
            "support_ready": support_ready,
            "rule_ready": rule_ready,
            "epistemic_ready": epistemic_ready,
            "connector_link_ready": connector_link_ready,
            "validation_ready": validation_ready,
            "missing_rules": missing_rules,
            "missing_epistemic_functions": missing_epistemic_functions,
            "blockers": sorted(set(blockers)),
            "repair_options": repair_options,
            "evidence_summary": {
                "actor": actor,
                "expected_rules": expected_rules,
                "supported_rules": sorted(supported_rules),
                "workspace_entry_types": sorted(workspace_types),
                "support_item_count": len(support_items),
                "provenance_event_count": len(list(provenance.get("events") or [])),
                "meaningful_provenance_event_count": len(meaningful_provenance_events),
                "support_missing": dict(support_missing),
                "rule_evidence_support": rule_evidence_support,
            },
        }

    def build_bridge_bc(self, quantity=1):
        bridge = self.bridges["bridge_bc"]
        if bridge.status == "complete":
            return True
        if not self._consume_resource_for_site("site_b", quantity):
            return False
        bridge.delivered_resources = min(bridge.required_resources, bridge.delivered_resources + int(quantity))
        bridge.status = "in_progress" if bridge.delivered_resources < bridge.required_resources else "complete"
        if self.layout is not None:
            self.layout.refresh_bridge("bridge_bc", bridge.delivered_resources, bridge.required_resources)
        self.update()
        return bridge.status == "complete"

    def get_visual_data(self):
        visuals = []
        for project in self.get_active_projects():
            visuals.append(
                {
                    "position": project["location"],
                    "radius": 0.34,
                    "progress": self._project_progress(project),
                    "border_color": "#444444",
                    "fill_color": "none",
                    "label": project["id"],
                }
            )
        return visuals

    def get_construction_scene_data(self):
        structures = []
        for project in self.projects.values():
            if not project.get("started"):
                continue
            provenance = project.get("provenance") or {}
            structure_type = str(project.get("type") or "").strip().lower()
            style = self.STRUCTURE_STYLE_MAP.get(structure_type, {"symbol": "square", "color": "#666666"})
            structures.append(
                {
                    "project_id": project.get("id"),
                    "name": project.get("name"),
                    "structure_type": structure_type,
                    "site_id": project.get("site_id"),
                    "progress": self._project_progress(project),
                    "status": project.get("status", "unknown"),
                    "correct": bool(project.get("correct", True)),
                    "resource_complete": bool(project.get("resource_complete", False)),
                    "validated_complete": bool(project.get("validated_complete", False)),
                    "closure_owner": project.get("closure_owner"),
                    "closure_started_at": project.get("closure_started_at"),
                    "closure_attempt_count": int(project.get("closure_attempt_count", 0) or 0),
                    "closure_status": project.get("closure_status", "idle"),
                    "builders": sorted(project.get("builders", [])),
                    "last_actor": project.get("last_actor") or provenance.get("last_actor"),
                    "last_event_time": project.get("last_event_time") or provenance.get("last_update_time"),
                    "provenance_summary": {
                        "held_rule_ids_at_build": list(provenance.get("held_rule_ids_at_build", [])),
                        "held_information_ids_at_build": list(provenance.get("held_information_ids_at_build", [])),
                        "held_data_ids_at_build": list(provenance.get("held_data_ids_at_build", [])),
                        "missing_expected_rules": list(provenance.get("missing_expected_rules", [])),
                        "held_expected_rules_locally": bool(provenance.get("held_expected_rules_locally", False)),
                        "team_rule_snapshot_ids": list(provenance.get("team_rule_snapshot_ids", [])),
                    },
                    "symbol": style["symbol"],
                    "color": style["color"],
                }
            )

        resource_piles = []
        for pile in self.resource_nodes.values():
            remaining = max(0, int(pile.quantity))
            max_qty = max(1, int(pile.max_quantity))
            resource_piles.append(
                {
                    "pile_id": pile.pile_id,
                    "site_id": pile.site_id,
                    "position": pile.position,
                    "remaining": remaining,
                    "max_quantity": max_qty,
                    "fill_fraction": max(0.0, min(1.0, remaining / max_qty)),
                }
            )

        bridges = [
            {
                "bridge_id": "bridge_ab",
                "start_site_id": "site_a",
                "end_site_id": "site_b",
                "start": self.sites["site_a"].position,
                "end": self.sites["site_b"].position,
                "status": "complete",
                "progress": 1.0,
            }
        ]
        bridge_bc = self.bridges["bridge_bc"]
        if bridge_bc.status in {"in_progress", "complete"}:
            bridges.append(
                {
                    "bridge_id": "bridge_bc",
                    "start_site_id": "site_b",
                    "end_site_id": "site_c",
                    "start": self.sites["site_b"].position,
                    "end": self.sites["site_c"].position,
                    "status": bridge_bc.status,
                    "progress": max(0.0, min(1.0, bridge_bc.delivered_resources / max(1, bridge_bc.required_resources))),
                }
            )

        return {
            "sites": [
                {
                    "site_id": site.site_id,
                    "position": site.position,
                    "label": site.label,
                    "capacity": site.capacity,
                    "buildable": site.buildable,
                }
                for site in self.sites.values()
            ],
            "resource_piles": resource_piles,
            "bridges": bridges,
            "structures": structures,
            "connectors": list(self.connectors),
        }

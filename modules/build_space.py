"""Bounded build space and a 3-D brick layout of the colony.

Each buildable site is one baseplate with a fixed size in studs. A structure gets a footprint on its site's plate when it is
started (first free spot, row by row, at least ``structure_spacing_studs`` from every other footprint, as in the Task Design's
"structures must be placed at least 6 studs away from other structures"). When no spot is left the site is full, whatever its
project-count capacity says. A connector link is a run of connector bricks on the ground from an endpoint on one structure to an
endpoint on the other. Endpoints on one structure are at least ``endpoint_spacing_studs`` apart (Task Design: 4 studs), so a
structure has a fixed number of connection ports (a 4x4 water generator has 4). A run of
L studs uses ceil(L / studs_per_line_unit) units of the connector's material, so distance costs bricks.

Every brick a build step, rework, link or bridge delivery puts down (or takes away) is recorded as a place / remove event with
sim time, project, part, material, colour and its box in grid coordinates:

    x, y   studs, on one colony-wide grid (site plates sit side by side with a ravine between them)
    z      plates above the baseplate (a brick is 3 plates high, a plate 1)
    sx, sy, sz   size in studs, studs, plates

The layout is a representation of what the construction model already decided (which options were realised, which links exist).
It does not choose anything. Read-only helpers (``find_spot``, ``plan_link``) never change state.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

BRICK = 3  # plates per brick layer
PLATE = 1

DEFAULTS = {
    "enabled": True,
    "structure_spacing_studs": 6,
    "endpoint_spacing_studs": 4,
    "studs_per_line_unit": 4,
    "link_run_cost": True,
    "ravine_studs": 16,
    # One 48x48 grey baseplate per site (Task Design figure 2). Origins place the plates left to right as the room does: C | B | A.
    "sites": {
        "site_c": {"origin": [0, 0], "width": 48, "depth": 48},
        "site_b": {"origin": [64, 0], "width": 48, "depth": 48},
        "site_a": {"origin": [128, 0], "width": 48, "depth": 48},
    },
    "bridges": {"bridge_bc": {"from": "site_c", "to": "site_b", "width": 4}},
}

FOOTPRINT_TYPES = ("house", "housing", "greenhouse", "water_generator")

# Connector colour option -> material the run uses (the construction model's material names; 'bricks' = structural bulk).
RUN_MATERIAL = {"dark_green": "food_line", "dark_blue": "water_line", "other_colour": "bricks"}
DEFAULT_RUN_COLOUR = {"food_connector": "dark_green", "water_connector": "dark_blue"}


def _tiles(n: int) -> Tuple[int, int]:
    n = max(1, int(n))
    a = math.ceil(math.sqrt(n))
    return a, math.ceil(n / a)


def footprint_size(structure_type: str, size_units: int = 1) -> Optional[Tuple[int, int]]:
    """(width, depth) in studs, or None for types without a footprint (connector projects are only their link runs).

    House: 2x2-stud floor tiles in a near-square block inside a 1-stud wall ring. Greenhouse: soil tiles with walls on the two
    x ends only (the breezeway runs along y). Water generator: a 4x4 foundation (a 2x2 block of 2x2 bricks)."""
    t = str(structure_type or "").strip().lower()
    if t in ("house", "housing"):
        a, b = _tiles(size_units)
        return 2 * a + 2, 2 * b + 2
    if t == "greenhouse":
        a, b = _tiles(size_units)
        return 2 * a + 2, 2 * b
    if t == "water_generator":
        return 4, 4
    return None


def _merge(base: dict, override: Optional[dict]) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _box(bid, pid, part, material, colour, x, y, z, sx, sy, sz):
    return {"brick_id": bid, "project_id": pid, "part": part, "material": material, "colour": colour,
            "x": int(x), "y": int(y), "z": int(z), "sx": int(sx), "sy": int(sy), "sz": int(sz)}


def _runs(cells: List[int], max_len: int, offset: int = 0) -> List[Tuple[int, int]]:
    """Split sorted integer cells into contiguous pieces of at most ``max_len`` (an optional short first piece staggers layers)."""
    out, run = [], []
    for c in sorted(cells):
        if run and c != run[-1] + 1:
            out.append(run); run = []
        run.append(c)
    if run:
        out.append(run)
    pieces = []
    for run in out:
        i, first = 0, (offset % max_len) or max_len
        while i < len(run):
            n = min(first if i == 0 else max_len, len(run) - i)
            pieces.append((run[i], n))
            i += n
    return pieces


def _tile_area(pid, part, material, colour, x0, y0, w, d, z, sz, cells=None):
    """Cover a w x d area with 2x2 pieces (1-wide pieces where a side is odd). ``cells`` limits to listed (x, y) tile origins."""
    bricks = []
    k = 0
    for yy in range(0, d, 2):
        for xx in range(0, w, 2):
            if cells is not None and (xx, yy) not in cells:
                continue
            bricks.append(_box(f"{pid}:{part}:{k}", pid, part, material, colour, x0 + xx, y0 + yy, z, min(2, w - xx), min(2, d - yy), sz))
            k += 1
    return bricks


def project_bricks(project: dict, fp: dict) -> List[dict]:
    """Every brick a project currently has, from its completed build steps and realised options. Pure function."""
    pid = str(project.get("id"))
    t = str(project.get("type") or "").strip().lower()
    done = {str(s.get("component")) for s in (project.get("build_steps") or []) if s.get("completed")}
    spec = {k: (v or {}).get("realized") for k, v in (project.get("specification") or {}).items()}
    x0, y0, w, d = fp["x"], fp["y"], fp["w"], fp["d"]
    n = int(project.get("size_units", 1) or 1)
    a, b = _tiles(n)
    tile_cells = [(2 * (i % a), 2 * (i // a)) for i in range(n)]
    out: List[dict] = []

    if t in ("house", "housing"):
        scheme = spec.get("floor_wall_colour") or "single_solid_floor_walls_differ"
        vip = bool(project.get("vip_floor"))
        floor_colour = "pink" if vip else "tan"
        wall_colour = floor_colour if scheme == "single_solid_floor_walls_same" else "white"
        if "place_housing_floor" in done:
            mat = "vip_floor" if vip else "bricks"
            for k, (cx, cy) in enumerate(tile_cells):
                colour = ("red" if (cx // 2 + cy // 2) % 2 else floor_colour) if scheme == "mixed_floor" else floor_colour
                out.append(_box(f"{pid}:floor:{k}", pid, "floor", mat, colour, x0 + 1 + cx, y0 + 1 + cy, 0, 2, 2, BRICK))
        walls = "place_housing_wall_or_ceiling" in done
        headroom = int(spec.get("headroom_bricks") or 0) if walls else 0
        if walls:
            opening = set()
            if "place_airlock" in done:
                width, height = {"one_brick_opening": (2, 1), "two_brick_opening": (4, 2)}.get(spec.get("airlock_opening"), (0, 0))
                mid = x0 + w // 2
                for layer in range(min(1, headroom), min(1, headroom) + height):
                    for x in range(mid - width // 2, mid - width // 2 + width):
                        opening.add((x, y0, layer))
            k = 0
            for layer in range(0, headroom + 1):
                for yy in (y0, y0 + d - 1):  # front and back walls carry the corners
                    for start, ln in _runs([x for x in range(x0, x0 + w) if (x, yy, layer) not in opening], 2, layer):
                        out.append(_box(f"{pid}:wall:{k}", pid, "wall", "bricks", wall_colour, start, yy, layer * BRICK, ln, 1, BRICK)); k += 1
                for xx in (x0, x0 + w - 1):
                    for start, ln in _runs([y for y in range(y0 + 1, y0 + d - 1)], 2, layer + 1):
                        out.append(_box(f"{pid}:wall:{k}", pid, "wall", "bricks", wall_colour, xx, start, layer * BRICK, 1, ln, BRICK)); k += 1
        if "place_housing_roof" in done and spec.get("roof", "roofed") == "roofed":
            out += _tile_area(pid, "roof", "bricks", wall_colour, x0, y0, w, d, (headroom + 1) * BRICK, BRICK)

    elif t == "greenhouse":
        soil = spec.get("soil_composition")
        ix = x0 + 1
        if "place_greenhouse_soil" in done:
            for k, (cx, cy) in enumerate(tile_cells):
                if soil in ("brown_dirt_and_green_plate", "brown_dirt_only", None):
                    out.append(_box(f"{pid}:soil:{k}", pid, "soil", "soil_dirt", "brown", ix + cx, y0 + cy, 0, 2, 2, BRICK))
                if soil in ("brown_dirt_and_green_plate", "green_plate_only", None):
                    z = BRICK if soil != "green_plate_only" else 0
                    out.append(_box(f"{pid}:grass:{k}", pid, "grass", "soil_grass", "light_green", ix + cx, y0 + cy, z, 2, 2, PLATE))
        if "place_greenhouse_cover" in done:
            k = 0
            for layer in range(0, 3):  # soil, grass plate and an air gap below the cover
                for xx in (x0, x0 + w - 1):
                    for start, ln in _runs(list(range(y0, y0 + d)), 2, layer):
                        out.append(_box(f"{pid}:wall:{k}", pid, "wall", "bricks", "white", xx, start, layer * BRICK, 1, ln, BRICK)); k += 1
            cover = spec.get("cover")
            if cover in ("clear_glass", "opaque_bricks"):
                out += _tile_area(pid, "cover", "glass" if cover == "clear_glass" else "bricks", "clear" if cover == "clear_glass" else "grey",
                                  x0, y0, w, d, 3 * BRICK, BRICK)
        if "place_food_connector" in done:
            colour = spec.get("food_connector_colour") or "dark_green"
            out.append(_box(f"{pid}:port:0", pid, "connector_port", RUN_MATERIAL.get(colour, "bricks"), colour, x0 + w // 2 - 1, y0 + d, 0, 2, 1, BRICK))

    elif t == "water_generator":
        base = 0
        found = spec.get("foundation")
        if "place_water_generator_foundation" in done and found != "no_foundation":
            out += _tile_area(pid, "foundation", "foundation" if found != "other_colour_blocks" else "bricks",
                              "grey" if found != "other_colour_blocks" else "orange", x0, y0, 4, 4, 0, BRICK)
            base = 1
        stack = spec.get("water_stack") or "two_by_two_translucent_blue_two_high"
        height = {"two_by_two_translucent_blue_one_high": 1, "two_by_two_translucent_blue_three_high": 3}.get(stack, 2)
        if "place_water_generator_body" in done:
            translucent = stack != "non_translucent"
            for layer in range(height):
                out += _tile_area(pid, f"water_{layer}", "water_body" if translucent else "bricks", "translucent_blue" if translucent else "white",
                                  x0, y0, 4, 4, (base + layer) * BRICK, BRICK)
        top = base + (height if "place_water_generator_body" in done else 0)
        if "cap_water_generator" in done and spec.get("cap", "capped") == "capped":
            out += [_box(f"{pid}:cap:{i}", pid, "cap", "bricks", "yellow", x0, y0 + 2 * i, top * BRICK, 4, 2, BRICK) for i in range(2)]
        if "place_water_connector" in done:
            colour = spec.get("water_connector_colour") or "dark_blue"
            out.append(_box(f"{pid}:port:0", pid, "connector_port", RUN_MATERIAL.get(colour, "bricks"), colour, x0 + 1, y0 + 4, 0, 2, 1, BRICK))
    return out


class ColonyLayout:
    """Footprints, link runs and bricks on the colony grid, with a place/remove event log."""

    def __init__(self, params: Optional[dict] = None, site_ids=None):
        self.params = _merge(DEFAULTS, params if isinstance(params, dict) else {})
        self.plates = {sid: {"site_id": sid, "x": int(p["origin"][0]), "y": int(p["origin"][1]), "w": int(p["width"]), "d": int(p["depth"])}
                       for sid, p in self.params["sites"].items() if site_ids is None or sid in site_ids}
        self.footprints: Dict[str, dict] = {}
        self.endpoints: Dict[str, List[Tuple[int, int]]] = {}
        self._ports: Dict[str, List[Tuple[int, int]]] = {}
        self._spot_cache: Dict[tuple, Optional[Tuple[int, int]]] = {}
        self.links: List[dict] = []
        self.bricks: Dict[str, dict] = {}
        self._by_project: Dict[str, set] = {}
        self.events: List[dict] = []
        self.now = 0.0

    # ---- space ------------------------------------------------------------------------------------------------------------
    def _clear(self, site_id, x, y, w, d, ignore=None):
        s = int(self.params["structure_spacing_studs"])
        for pid, fp in self.footprints.items():
            if pid == ignore or fp["site_id"] != site_id:
                continue
            if x < fp["x"] + fp["w"] + s and fp["x"] < x + w + s and y < fp["y"] + fp["d"] + s and fp["y"] < y + d + s:
                return False
        return True

    def find_spot(self, site_id, w, d) -> Optional[Tuple[int, int]]:
        """First free (x, y) on the site's plate for a w x d footprint, scanning row by row. Read-only."""
        plate = self.plates.get(site_id)
        if plate is None:
            return None
        key = (site_id, w, d, len(self.footprints))  # footprints are only ever added
        if key in self._spot_cache:
            return self._spot_cache[key]
        self._spot_cache[key] = spot = self._scan(plate, site_id, w, d)
        return spot

    def _scan(self, plate, site_id, w, d):
        m = 1  # keep one stud of plate around every footprint so connector ports stay on the plate
        for y in range(plate["y"] + m, plate["y"] + plate["d"] - d - m + 1):
            for x in range(plate["x"] + m, plate["x"] + plate["w"] - w - m + 1):
                if self._clear(site_id, x, y, w, d):
                    return x, y
        return None

    def bounded(self, site_id):
        return site_id in self.plates

    def reserve(self, project_id, site_id, structure_type, size_units) -> Optional[dict]:
        size = footprint_size(structure_type, size_units)
        if size is None or site_id not in self.plates:
            return None
        spot = self.find_spot(site_id, *size)
        if spot is None:
            return None
        fp = {"site_id": site_id, "x": spot[0], "y": spot[1], "w": size[0], "d": size[1]}
        self.footprints[str(project_id)] = fp
        self._event("footprint", project_id=str(project_id), **fp)
        return fp

    def largest_fitting_size(self, site_id, structure_type, wanted: int) -> int:
        """Largest size <= wanted whose footprint fits on the site now (0 = not even size 1). Read-only."""
        if site_id not in self.plates or footprint_size(structure_type, 1) is None:
            return max(1, int(wanted))
        for size in range(max(1, int(wanted)), 0, -1):
            if self.find_spot(site_id, *footprint_size(structure_type, size)) is not None:
                return size
        return 0

    def space_summary(self):
        out = []
        for sid, plate in self.plates.items():
            used = sum(fp["w"] * fp["d"] for fp in self.footprints.values() if fp["site_id"] == sid)
            out.append({"site_id": sid, "plate_studs": [plate["w"], plate["d"]], "footprint_studs_used": used,
                        "structures": sum(1 for fp in self.footprints.values() if fp["site_id"] == sid),
                        "room_for_smallest_house": self.find_spot(sid, *footprint_size("house", 1)) is not None,
                        "room_for_water_generator": self.find_spot(sid, *footprint_size("water_generator", 1)) is not None})
        return out

    # ---- links ------------------------------------------------------------------------------------------------------------
    def ports(self, pid):
        """Cells just outside a footprint where a connector run may meet it: walk the ring clockwise (corners excluded) and keep each cell
        at least ``endpoint_spacing_studs`` from the ones already kept. A 4x4 structure gets 4 ports; larger ones more."""
        fp = self.footprints.get(str(pid))
        if fp is None:
            return []
        cached = self._ports.get(str(pid))
        if cached is not None:
            return cached  # a footprint never moves, so its ports never change
        x0, y0, w, d = fp["x"], fp["y"], fp["w"], fp["d"]
        ring = [(x, y0 - 1) for x in range(x0, x0 + w)] + [(x0 + w, y) for y in range(y0, y0 + d)]
        ring += [(x, y0 + d) for x in range(x0 + w - 1, x0 - 1, -1)] + [(x0 - 1, y) for y in range(y0 + d - 1, y0 - 1, -1)]
        gap, kept = float(self.params["endpoint_spacing_studs"]), []
        for cell in ring:
            if all(math.hypot(cell[0] - k[0], cell[1] - k[1]) >= gap for k in kept):
                kept.append(cell)
        self._ports[str(pid)] = kept
        return kept

    def _endpoint(self, pid, toward):
        taken = set(self.endpoints.get(pid, []))
        free = [c for c in self.ports(pid) if c not in taken]
        return min(free, key=lambda c: (abs(c[0] - toward[0]) + abs(c[1] - toward[1]), c)) if free else None

    @staticmethod
    def _centre(fp):
        return fp["x"] + fp["w"] / 2.0, fp["y"] + fp["d"] / 2.0

    def plan_link(self, a_id, b_id):
        """Read-only: (plan, None) with the run's cells and length, or (None, blocker)."""
        fa, fb = self.footprints.get(str(a_id)), self.footprints.get(str(b_id))
        if fa is None or fb is None:
            return None, None  # an endpoint without a footprint (unbounded site): no run is modelled
        ea = self._endpoint(str(a_id), self._centre(fb))
        eb = self._endpoint(str(b_id), self._centre(fa)) if ea is not None else None
        if ea is None or eb is None:
            return None, "no_connector_endpoint_space"
        cells, (x, y) = [ea], ea
        while x != eb[0]:
            x += 1 if eb[0] > x else -1
            cells.append((x, y))
        while y != eb[1]:
            y += 1 if eb[1] > y else -1
            cells.append((x, y))
        units = math.ceil(len(cells) / max(1, int(self.params["studs_per_line_unit"])))
        return {"from_project_id": str(a_id), "to_project_id": str(b_id), "endpoints": [list(ea), list(eb)], "cells": [list(c) for c in cells],
                "run_studs": len(cells), "run_units": units}, None

    def commit_link(self, plan, *, link_id, connector_project_id, material, colour, sim_time=None):
        self.endpoints.setdefault(plan["from_project_id"], []).append(tuple(plan["endpoints"][0]))
        self.endpoints.setdefault(plan["to_project_id"], []).append(tuple(plan["endpoints"][1]))
        link = {**plan, "link_id": link_id, "connector_project_id": connector_project_id, "material": material, "colour": colour}
        self.links.append(link)
        bricks, cells, k = [], plan["cells"], 0
        # straight segments split into pieces of at most 4 studs (a 1x4 is one unit)
        y0 = cells[0][1]
        horizontal = [c for c in cells if c[1] == y0]  # the run goes along x first, then along y
        segs = [s for s in (horizontal, cells[len(horizontal):]) if s]
        for seg in segs:
            for i in range(0, len(seg), 4):
                piece = seg[i:i + 4]
                xs, ys = [c[0] for c in piece], [c[1] for c in piece]
                bricks.append(_box(f"{link_id}:run:{k}", connector_project_id, "connector_run", material, colour, min(xs), min(ys), 0,
                                   max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, BRICK)); k += 1
        self.set_bricks(f"link:{link_id}", bricks, sim_time)
        return link

    # ---- bricks -----------------------------------------------------------------------------------------------------------
    def set_bricks(self, key, bricks, sim_time=None):
        """Replace the brick set for ``key`` (a project, a link or a bridge); logs what was removed and placed."""
        t = self.now if sim_time is None else float(sim_time)
        new = {b["brick_id"]: b for b in bricks}
        old_ids = self._by_project.get(key, set())
        for bid in sorted(old_ids):
            if bid not in new or new[bid] != self.bricks.get(bid):
                self._event("remove", t=t, **self.bricks.pop(bid))
        for bid, b in new.items():
            if bid not in self.bricks:
                self.bricks[bid] = b
                self._event("place", t=t, **b)
        self._by_project[key] = set(new)

    def refresh_project(self, project, sim_time=None):
        fp = self.footprints.get(str(project.get("id")))
        if fp is not None:
            self.set_bricks(str(project.get("id")), project_bricks(project, fp), sim_time)

    def refresh_bridge(self, bridge_id, delivered, required, sim_time=None):
        conf = (self.params.get("bridges") or {}).get(bridge_id)
        if not conf or conf.get("from") not in self.plates or conf.get("to") not in self.plates:
            return
        a, b = self.plates[conf["from"]], self.plates[conf["to"]]
        x_start, x_end = a["x"] + a["w"], b["x"]
        width = int(conf.get("width", 4))
        y = a["y"] + a["d"] // 2 - width // 2
        pieces = max(1, (x_end - x_start) // 2)
        n = pieces if required <= 0 else min(pieces, math.ceil(pieces * max(0, delivered) / required))
        self.set_bricks(f"bridge:{bridge_id}", [_box(f"{bridge_id}:deck:{i}", bridge_id, "bridge_deck", "bricks", "orange", x_start + 2 * i, y, 0, 2, width, BRICK)
                                                for i in range(n)], sim_time)

    def _event(self, op, t=None, **payload):
        self.events.append({"t": round(self.now if t is None else float(t), 3), "op": op, **payload})

    def snapshot(self, projects: Optional[dict] = None):
        structures = []
        for pid, fp in sorted(self.footprints.items()):
            p = (projects or {}).get(pid) or {}
            structures.append({"project_id": pid, "type": p.get("type"), "size_units": p.get("size_units"), "footprint": fp,
                               "validated": bool(p.get("validated_complete")), "structurally_complete": bool(p.get("structurally_complete")),
                               "bricks": len(self._by_project.get(pid, ()))})
        totals: Dict[str, int] = {}
        for b in self.bricks.values():
            totals[b["material"]] = totals.get(b["material"], 0) + 1
        return {"schema": "colony_layout/1",
                "units": {"x_y": "studs", "z": "plates (brick = 3)", "brick_size": "sx, sy studs; sz plates"},
                "rules": {k: self.params[k] for k in ("structure_spacing_studs", "endpoint_spacing_studs", "studs_per_line_unit", "link_run_cost")},
                "plates": list(self.plates.values()), "structures": structures, "links": self.links,
                "bricks": sorted(self.bricks.values(), key=lambda b: b["brick_id"]), "brick_count_by_material": totals,
                "events": len(self.events)}

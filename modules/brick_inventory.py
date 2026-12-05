"""Typed brick inventory (task package v2): the Resource Split Printout as piles of material classes.

``brick_inventory.csv`` copies every non-cart row of the printout (Bin A = ``pile_a``, start side; Bin B = ``pile_c``, beyond the
bridge). ``brick_materials.csv`` maps (colour class, piece) to the functional material a build step consumes. Quantities are in
2x2-equivalent units (studs / 4: a 1x4 is 1, a 2x4 is 2, a 1x2 is 0.5), rounded down to whole units per pile and material, because
a build step consumes whole units. Read-only; nothing here decides anything.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

TASK_ROOT = Path(__file__).resolve().parents[1] / "config" / "tasks"
STRUCTURAL = "structural"


def _rows(task_id: str, name: str, base_path=None) -> List[Dict[str, str]]:
    path = Path(base_path) / name if base_path else TASK_ROOT / task_id / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def material_rules(task_id: str = "mars_colony", base_path=None) -> List[Dict[str, str]]:
    return _rows(task_id, "brick_materials.csv", base_path)


def material_of(brick_class: str, piece: str, rules: List[Dict[str, str]]) -> str:
    for rule in rules:
        if rule["brick_class"] in ("*", brick_class) and rule["piece"] in ("*", piece):
            return rule["material"]
    return STRUCTURAL


def load_typed_piles(task_id: str = "mars_colony", base_path=None) -> Optional[Dict[str, Dict[str, int]]]:
    """{pile_id: {material: whole 2x2-equivalent units}}, or None when the task package has no typed inventory."""
    rows = _rows(task_id, "brick_inventory.csv", base_path)
    if not rows:
        return None
    rules = material_rules(task_id, base_path)
    studs = defaultdict(int)
    for row in rows:
        material = material_of(row["brick_class"], row["piece"], rules)
        studs[(row["pile_id"], material)] += int(row["count"]) * int(row["studs_per_piece"])
    piles: Dict[str, Dict[str, int]] = defaultdict(dict)
    for (pile_id, material), total in sorted(studs.items()):
        piles[pile_id][material] = math.floor(total / 4)
    return {pid: dict(m) for pid, m in piles.items()}


def load_option_materials(task_id: str = "mars_colony", base_path=None) -> Dict[tuple, List[Dict]]:
    """{(structure_type, slot_id, option): [{material, units, per_size_unit}]}. Options absent here use structural bricks only."""
    table: Dict[tuple, List[Dict]] = defaultdict(list)
    for row in _rows(task_id, "option_materials.csv", base_path):
        key = (row["structure_type"].strip().lower(), row["slot_id"].strip(), row["option"].strip())
        table[key].append({"material": row["material"].strip(), "units": int(row["units"]), "per_size_unit": str(row["per_size_unit"]).strip().lower() == "true"})
    return dict(table)


def materials_for(table, structure_type: str, slot_id: str, option: str, size_units: int = 1) -> Dict[str, int]:
    need: Dict[str, int] = {}
    for row in table.get((str(structure_type or "").strip().lower(), slot_id, option), []):
        qty = row["units"] * (max(1, int(size_units)) if row["per_size_unit"] else 1)
        need[row["material"]] = need.get(row["material"], 0) + qty
    return need

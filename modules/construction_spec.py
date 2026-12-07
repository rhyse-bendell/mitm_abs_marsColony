"""Task-package construction specification: the design choices a build step involves and what makes each realized choice valid.

``config/tasks/<task_id>/construction_specs.csv`` lists, per structure type, the build components that involve a specification
choice (a *slot*), the closed set of options every agent is offered, which options satisfy the task requirement (``compliant``,
world truth held by the Environment only), and the DIK elements that state the requirement (``requirement_elements``). A task package
without this file has no specified slots and keeps the earlier construction semantics.

What a held element justifies (``partial_elements``): by default a requirement element states the WHOLE requirement, so holding it rules
out every non-compliant option. An element listed in ``partial_elements`` states only part of it and rules out only the options written
after it (``ELEMENT>opt|opt;ELEMENT2>``; nothing after ``>`` means it rules out nothing). The options a holder can justify are those that
no held element rules out (``SlotSpec.options_consistent_with``). A partial element never rules out a compliant option.

Three things stay separate (see Documentation/research/MITM_contracts.md):
* the INTENDED option, selected by a Pilot (informed by the DIK it holds, or by chance);
* the REALIZED option, which equals the intended one unless an execution slip occurred;
* structural validity, which the Environment derives from the realized options alone.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

SPEC_FILE = "construction_specs.csv"


@dataclass(frozen=True)
class SlotSpec:
    structure_type: str
    component: str
    slot_id: str
    label: str
    options: Tuple[str, ...]
    compliant: FrozenSet[str]
    requirement_elements: Tuple[str, ...]
    source: str
    partial_rules_out: Tuple[Tuple[str, FrozenSet[str]], ...] = ()

    def is_compliant(self, option: Optional[str]) -> bool:
        return option in self.compliant

    def ruled_out_by(self, element_id: str) -> FrozenSet[str]:
        """Options that holding this single element rules out (empty for an element that is not about this slot)."""
        if element_id not in self.requirement_elements:
            return frozenset()
        for eid, ruled_out in self.partial_rules_out:
            if eid == element_id:
                return ruled_out
        return frozenset(self.options) - self.compliant  # a fully specifying element

    def options_consistent_with(self, held_element_ids, belief_variants=None) -> Tuple[str, ...]:
        """Offered options not ruled out by any held element, in menu order (all options when nothing relevant is held).

        ``belief_variants`` ({element_id: variant}) marks held elements the holder holds a WRONG version of (modules/dik_error.py): such an
        element rules out every option except the non-compliant one it recalls. Empty/None (the default) = every held element is correct.
        Correct and wrong elements about the same slot can leave nothing consistent: the holder's own beliefs contradict each other."""
        ruled_out = set()
        variants = belief_variants or {}
        for eid in set(held_element_ids):
            if variants.get(eid):
                from modules.dik_error import slot_options_ruled_out

                ruled_out |= slot_options_ruled_out(self, eid, variants[eid])
            else:
                ruled_out |= self.ruled_out_by(eid)
        return tuple(o for o in self.options if o not in ruled_out)

    def requirement_justified(self, held_element_ids, belief_variants=None) -> bool:
        """True when the held elements, together, leave only compliant options."""
        consistent = self.options_consistent_with(held_element_ids, belief_variants)
        return bool(consistent) and set(consistent) <= self.compliant


def _split(value: str) -> List[str]:
    return [p.strip() for p in str(value or "").split("|") if p.strip()]


def _parse_partial(value: str, slot: str, options, compliant, requirement_elements) -> Tuple[Tuple[str, FrozenSet[str]], ...]:
    parsed = []
    for entry in str(value or "").split(";"):
        entry = entry.strip()
        if not entry:
            continue
        if ">" not in entry:
            raise ValueError(f"{SPEC_FILE}: partial_elements entry {entry!r} of {slot} must look like ELEMENT>opt|opt")
        eid, ruled = entry.split(">", 1)
        eid = eid.strip()
        ruled_out = frozenset(_split(ruled))
        if eid not in requirement_elements:
            raise ValueError(f"{SPEC_FILE}: partial element {eid} of {slot} is not one of its requirement_elements")
        if not ruled_out <= set(options):
            raise ValueError(f"{SPEC_FILE}: partial element {eid} of {slot} rules out an option that is not offered")
        if ruled_out & compliant:
            raise ValueError(f"{SPEC_FILE}: partial element {eid} of {slot} cannot rule out a compliant option")
        parsed.append((eid, ruled_out))
    return tuple(parsed)


def load_construction_specs(task_path) -> Dict[str, Dict[str, SlotSpec]]:
    """{structure_type: {component: SlotSpec}}; empty when the task package defines no specification."""
    path = Path(task_path) / SPEC_FILE if task_path is not None else None
    if path is None or not path.exists():
        return {}
    specs: Dict[str, Dict[str, SlotSpec]] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            options = tuple(_split(row["options"]))
            compliant = frozenset(_split(row["compliant"]))
            if not compliant or not compliant.issubset(options):
                raise ValueError(f"{SPEC_FILE}: compliant options of {row['structure_type']}.{row['slot_id']} must be a non-empty subset of options")
            requirement_elements = tuple(_split(row["requirement_elements"]))
            slot_name = f"{row['structure_type']}.{row['slot_id']}"
            spec = SlotSpec(
                structure_type=row["structure_type"].strip().lower(),
                component=row["component"].strip(),
                slot_id=row["slot_id"].strip(),
                label=row["label"].strip(),
                options=options,
                compliant=compliant,
                requirement_elements=requirement_elements,
                source=row["source"].strip(),
                partial_rules_out=_parse_partial(row.get("partial_elements"), slot_name, options, compliant, requirement_elements),
            )
            specs.setdefault(spec.structure_type, {})[spec.component] = spec
    return specs


def requirement_held(spec: SlotSpec, held_element_ids) -> bool:
    """True when the holder has ANY DIK element about this slot's requirement (own mental model only).

    This is exposure, not justification: a partial element counts here. Use ``SlotSpec.requirement_justified`` for "the held
    elements leave only compliant options" and ``SlotSpec.options_consistent_with`` for what a holder can justifiably choose."""
    held = set(held_element_ids)
    return any(eid in held for eid in spec.requirement_elements)

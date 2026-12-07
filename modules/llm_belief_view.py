"""What a generative (LLM) controller is shown about the agent's own DIK: its BELIEFS, not element ids and never world truth.

Two problems this module closes (audit, 2026-12-07):

1. Element ids carry content. Ids such as ``D_ENG_WATERGEN_TWO_2X2_STACKED_2_HIGH`` or ``D_BOT_SOIL_BROWN_2X2`` state a requirement in
   their name, and ids reach the prompt through gaps, "cannot provide" lists, blockers and action arguments, including ids of elements
   the agent never read. ``alias_ids`` replaces every task-package id in the prompt with an opaque, stable label (``D-3fa2c``) that the
   model can still use to refer to the same element, and ``dealias`` maps the labels back for argument checking.

2. A held element used to reach the prompt as an id plus, for knowledge, the canonical (true) text, so a WRONG version of an element
   (modules/dik_error.py) looked exactly like the right one and changed nothing an LLM could choose. ``build_belief_view`` renders each
   held element as what THIS agent believes it says:

   * an element that states a specification-slot requirement is rendered ONLY as the requirement the agent's held version states
     (``structure / choice: allowed options``). A correct version states the compliant option(s) (or, for a partial element, what it
     rules out); a wrong version states the one non-compliant option it recalls. Both use the same format, so nothing in the view
     says which beliefs are wrong.
   * any other element is rendered with its text (wrong versions of those carry no different content in this model version).
   * for each specification slot that the current action menu offers a choice for, ``design_beliefs`` lists the options the agent's
     held beliefs leave open (the same ``SlotSpec.options_consistent_with`` the Procedural Baseline uses), or says the beliefs
     conflict, or says the agent holds nothing about it. ``compliant`` (world truth) is never read for a correct/incorrect label.
   * a held element the agent itself doubts (``dik_belief_contested``: it noticed a contradiction or a failure) is marked ``doubted``.

Legacy ``Inferred rule for [tag]: ...`` knowledge strings concatenate the canonical text of everything held and are left out of the view.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from modules.task_model import normalize_rule_token

SCHEMA = "belief_view/1"

# Task-package element/rule ids: D_, I_, K_ (dik_elements.csv) and R_ (rule_definitions.csv), upper-case with digits/underscores.
_ID_RE = re.compile(r"(?<![A-Za-z0-9_\-])([DIKR]_[A-Z0-9][A-Z0-9_]*)(?![A-Za-z0-9_])")
_ALIAS_RE = re.compile(r"(?<![A-Za-z0-9_\-])([DIKR]-[0-9a-f]{5})(?![A-Za-z0-9_])")


def alias_for(element_id: str) -> str:
    """Opaque, stable label for a task-package id: same id -> same label in every prompt of every run; the label says nothing about content."""
    eid = str(element_id)
    return f"{eid[0]}-{hashlib.sha1(eid.encode('utf-8')).hexdigest()[:5]}"


def alias_ids(text: str) -> Tuple[str, Dict[str, str]]:
    """-> (text with every task-package id replaced by its alias, {alias: id} for the ids replaced)."""
    reverse: Dict[str, str] = {}

    def sub(m):
        a = alias_for(m.group(1))
        reverse[a] = m.group(1)
        return a

    return _ID_RE.sub(sub, str(text)), reverse


def dealias(value: Any, reverse: Dict[str, str]) -> Any:
    """Map aliases in a model-supplied value (str / list / dict) back to the ids they stand for."""
    if isinstance(value, str):
        return _ALIAS_RE.sub(lambda m: reverse.get(m.group(1), m.group(1)), value)
    if isinstance(value, list):
        return [dealias(v, reverse) for v in value]
    if isinstance(value, dict):
        return {k: dealias(v, reverse) for k, v in value.items()}
    return value


def _held(agent) -> Tuple[List[Tuple[str, str, str]], set]:
    """-> ([(element_id, element_type, text)], held id set) of what the agent holds, in a stable order."""
    rows: List[Tuple[str, str, str]] = []
    for kind in ("data", "information"):
        for item in agent.mental_model[kind]:
            eid = getattr(item, "id", None)
            if eid:
                rows.append((str(eid), kind, str(getattr(item, "content", "") or "")))
    for rule in agent.mental_model["knowledge"].rules:
        token = normalize_rule_token(rule)
        if token and _ID_RE.fullmatch(token):
            rows.append((token, "knowledge", ""))  # text filled from the task package below
    seen, out = set(), []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0])
            out.append(row)
    return sorted(out, key=lambda r: (r[1], r[0])), seen


def _slot_statement(spec, element_id: str, variant: int) -> Optional[Dict[str, Any]]:
    """The requirement this agent's held version of element_id states about one slot (None if it states nothing usable)."""
    if variant:
        from modules.dik_error import recalled_option

        pick = recalled_option(spec, element_id, variant)
        if pick is None:
            return None
        allowed = [pick]
    else:
        ruled_out = spec.ruled_out_by(element_id)
        allowed = [o for o in spec.options if o not in ruled_out]
        if len(allowed) == len(spec.options):
            return None  # a partial element that rules nothing out states nothing about this slot
    return {"structure": spec.structure_type, "choice": spec.label, "slot": spec.slot_id, "allowed": allowed}


def _offered_slots(affordances: Iterable[Dict[str, Any]], projects: Dict[str, Any]) -> List[Tuple[str, str]]:
    out = set()
    for aff in affordances or []:
        slot = aff.get("design_slot") or (aff.get("action_args") or {}).get("design_slot")
        target = aff.get("target_id")
        if not slot or not target:
            continue
        stype = str(((projects or {}).get(target) or {}).get("type") or "").strip().lower()
        if stype:
            out.add((stype, str(slot)))
    return sorted(out)


def build_belief_view(agent, environment, task_model=None, affordances: Iterable[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """The agent's held DIK as beliefs (see module docstring). Pure read of the agent's own state, the task package text and the slot menu."""
    construction = getattr(environment, "construction", None)
    specs: Dict[str, Dict[str, Any]] = dict(getattr(construction, "specs", {}) or {})
    all_specs = [spec for by_component in specs.values() for spec in by_component.values()]
    variants = dict(getattr(agent, "dik_belief_variants", {}) or {})
    elements = dict(getattr(task_model, "dik_elements", {}) or {}) if task_model is not None else {}
    rows, held_ids = _held(agent)
    contested = set(getattr(agent, "dik_belief_contested", {}) or {})

    beliefs: List[Dict[str, Any]] = []
    for eid, kind, text in rows:
        statements = [s for s in (_slot_statement(spec, eid, int(variants.get(eid, 0) or 0)) for spec in all_specs if eid in spec.requirement_elements) if s]
        entry: Dict[str, Any] = {"id": eid, "type": kind}
        if eid in contested:
            entry["doubted"] = True  # the agent itself has reason to doubt this one (a contradiction or failure it noticed), not a truth label
        if statements:
            entry["states"] = statements
        else:
            if not text and eid in elements:
                el = elements[eid]
                text = str(getattr(el, "description", "") or getattr(el, "label", "") or "")
            entry["says"] = text or "(no further detail)"
        beliefs.append(entry)

    design_beliefs: List[Dict[str, Any]] = []
    for stype, slot_id in _offered_slots(affordances, getattr(construction, "projects", {}) or {}):
        spec = next((s for s in (specs.get(stype) or {}).values() if s.slot_id == slot_id), None)
        if spec is None:
            continue
        relevant = sorted(e for e in held_ids if e in spec.requirement_elements)
        row: Dict[str, Any] = {"structure": stype, "slot": slot_id, "choice": spec.label}
        if not relevant:
            row["my_memory"] = "holds nothing about this choice"
        else:
            consistent = list(spec.options_consistent_with(held_ids, variants))
            row["based_on"] = relevant
            if consistent:
                row["options_my_memory_allows"] = consistent
            else:
                row["my_memory"] = "what I hold about this choice contradicts itself"
        design_beliefs.append(row)
    return {"schema": SCHEMA, "beliefs": beliefs, "design_beliefs": design_beliefs}

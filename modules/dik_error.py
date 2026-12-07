"""Run-level DIK error condition: how often agents come to hold a WRONG version of a data / information / knowledge element.

Until this module every held DIK element was a reference to the canonical (true) element, so an agent could lack an element or
forget it but never hold a wrong belief. That made accuracy and agreement the same thing and left nothing for knowledge repair
to repair. This module adds the four error routes the MITM design calls for, each a per-run rate that defaults to 0:

* ``source_misread_rate``: probability that reading an external artifact (a role/team brief or a team artifact) encodes a wrong
  version of an element.
* ``memory_corruption_rate_per_min``: per held element, the probability per minute that a correctly held element turns into a
  wrong version while it sits in memory.
* ``transmission_error_rate``: probability that a sender delivers a wrong version of an element it holds correctly.
* ``encoding_error_rate``: probability that a receiver encodes a wrong version of an element even though the delivered version
  was correct.

Forgetting is the existing ``memory_reliability`` constituent (per agent); it is not duplicated here.

What a wrong belief is. A wrong version of element E is a ``variant`` number (0 means the canonical, correct version). Its only
content is what it says about the task's specification slots: for each slot whose requirement E states, a wrong version of E
"recalls" the requirement as one specific NON-compliant option, so it rules out every other option (``slot_options_ruled_out``).
An element that states no slot requirement can still be held wrongly; that is logged and it spreads like any other belief, but it
changes no choice in this version (``affects_slots`` in the events says which kind an error is).

Determinism. Every draw comes from a per-agent stream ``Random(f"{seed}:{agent_id}:dik_error")`` that no other mechanism uses,
and nothing draws from it while every rate is 0, so a run at the default condition is identical to a run before this module.

Override shape (every key optional, unknown keys refused)::

    experimental_settings["dik_error"] = {"source_misread_rate": 0.05, "memory_corruption_rate_per_min": 0.01,
                                          "transmission_error_rate": 0.05, "encoding_error_rate": 0.05}
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, Optional

RATE_KEYS = ("source_misread_rate", "memory_corruption_rate_per_min", "transmission_error_rate", "encoding_error_rate")
SCHEMA = "dik_error/1"
VARIANT_SPACE = 3  # wrong versions are drawn from 1..VARIANT_SPACE, so two independent errors can coincide (agreement on a wrong belief)

ROUTES = (
    "source_misread",  # reading a brief or a team artifact
    "memory_corruption",  # while held
    "transmission_error",  # the sender delivered a wrong version it did not hold
    "encoding_error",  # the receiver encoded a wrong version of what was delivered
    "received_wrong_version",  # the sender held and delivered a wrong version; the receiver encoded it faithfully
    "artifact_wrong_version",  # a team artifact carried its author's wrong version; the reader encoded it faithfully
    "derived_from_wrong_input",  # a derivation used an input the agent held wrongly
)


class DikErrorConditionError(ValueError):
    pass


def resolve_dik_error_condition(overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Defaults (all 0) + run overrides. Rates must be in [0, 1]."""
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(RATE_KEYS))
    if unknown:
        raise DikErrorConditionError(f"unknown dik_error keys: {unknown}; expected some of {list(RATE_KEYS)}")
    rates = {}
    for key in RATE_KEYS:
        value = float(overrides.get(key, 0.0) or 0.0)
        if not 0.0 <= value <= 1.0:
            raise DikErrorConditionError(f"dik_error.{key} must be between 0 and 1 (got {value})")
        rates[key] = value
    return {"schema": SCHEMA, **rates, "enabled": any(v > 0.0 for v in rates.values()), "overridden": bool(overrides)}


def disabled_condition() -> Dict[str, Any]:
    return resolve_dik_error_condition(None)


def new_wrong_variant(rng, current: int = 0) -> int:
    """A wrong version different from ``current`` (which may itself be wrong)."""
    choices = [v for v in range(1, VARIANT_SPACE + 1) if v != int(current or 0)]
    return int(rng.choice(choices))


def per_interval_probability(rate_per_min: float, interval_s: float) -> float:
    rate = max(0.0, min(1.0, float(rate_per_min)))
    if rate <= 0.0:
        return 0.0
    return 1.0 - (1.0 - rate) ** (float(interval_s) / 60.0)


def _stable_index(*parts: str) -> int:
    return int(hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:8], 16)


def recalled_option(spec, element_id: str, variant: int) -> Optional[str]:
    """The non-compliant option a wrong version of ``element_id`` recalls as the requirement of ``spec`` (None if correct or unrelated)."""
    if not variant or element_id not in spec.requirement_elements:
        return None
    wrong = sorted(o for o in spec.options if o not in spec.compliant)
    if not wrong:
        return None
    return wrong[(int(variant) + _stable_index(element_id, spec.structure_type, spec.slot_id)) % len(wrong)]


def slot_options_ruled_out(spec, element_id: str, variant: int):
    """Options a held WRONG version rules out: everything except the option it recalls."""
    pick = recalled_option(spec, element_id, variant)
    if pick is None:
        return frozenset()
    return frozenset(o for o in spec.options if o != pick)


def slots_stated_by(specs: Dict[str, Dict[str, Any]], element_id: str) -> list:
    """``structure_type.slot_id`` of every specification slot whose requirement this element states."""
    out = []
    for stype, by_component in sorted((specs or {}).items()):
        for spec in by_component.values():
            if element_id in spec.requirement_elements:
                out.append(f"{stype}.{spec.slot_id}")
    return sorted(set(out))


def team_accuracy_and_agreement(agents: Iterable[Any]) -> Dict[str, Any]:
    """Accuracy (held element-instances that are the correct version) kept apart from agreement (elements held by 2+ agents whose
    holders all hold the same version), plus the cases where they come apart: agreement on a wrong version."""
    holders: Dict[str, Dict[str, int]] = {}
    held_total = wrong_total = 0
    for agent in agents:
        variants = getattr(agent, "dik_belief_variants", {}) or {}
        data_ids, info_ids, rule_ids = agent._held_dik_ids()
        for eid in sorted(set(data_ids) | set(info_ids) | set(rule_ids)):
            v = int(variants.get(eid, 0) or 0)
            holders.setdefault(eid, {})[agent.name] = v
            held_total += 1
            wrong_total += 1 if v else 0
    shared = {eid: h for eid, h in holders.items() if len(h) >= 2}
    agreed = {eid: h for eid, h in shared.items() if len(set(h.values())) == 1}
    agreed_wrong = sorted(eid for eid, h in agreed.items() if next(iter(h.values())))
    disagreed = sorted(eid for eid in shared if eid not in agreed)
    return {
        "held_element_instances": held_total,
        "wrong_element_instances": wrong_total,
        "accuracy": round(1.0 - wrong_total / held_total, 4) if held_total else None,
        "shared_elements": len(shared),
        "agreed_elements": len(agreed),
        "agreement": round(len(agreed) / len(shared), 4) if shared else None,
        "agreed_on_wrong_version": agreed_wrong,
        "disagreed_elements": disagreed,
    }

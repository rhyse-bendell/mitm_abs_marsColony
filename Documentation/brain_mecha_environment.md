# Brain–Mecha–Environment Architecture

## Brain / Pilot
Chooses strategy, action family and exact target from legitimately accessible context. Owns Pilot-specific decision policy and capability parameters. The supported per-agent controllers are Procedural Baseline and Local Ollama (see [generic contract](generic_brain_contract.md)). The experimental profile is separate from controller identity.

## Agent Mecha
Provides capacities, local memory containers, DIK interfaces, communication mechanics, action grounding/translation, legality checks and blocker reporting. May expose legal affordances, observed gaps and alternatives as information; must not silently choose a different substantive action, project or information source, create projects in probes, or award knowledge. A valid explicit Pilot choice stands or is blocked with a reason. Non-substantive regulation and compatibility paths must remain explicit and auditable; do not reintroduce strategy scaffolds.

## Environment
Owns world truth, task rules, resource/spatial constraints, construction state/correctness, validation and authoritative outcomes. No direct Pilot mutation; effects flow through committed actions. Keep task-specific rules in task configuration where feasible.

## Shared boundary
Both supported controllers select from the shared executable/blocked partition. Recheck legality at commit, report validation result separately from execution completion, and preserve selected vs executed action provenance. The Pilot cannot read hidden correctness, private sources of other roles, other agents' DIK or the live team-knowledge store. On the research branch, a Pilot-selected response, separate knowledge externalization and explicit design choices remain substantive actions, while construction correctness derives from realized features. See [research contract](research/MITM_contracts.md), [action system](action_system.md), [canonical task truth](../config/tasks/mars_colony/CANONICAL_TASK_TRUTH.md) and [latest checkpoint](checkpoints/2026-10-25_core_simulator_FINAL_READY.md).

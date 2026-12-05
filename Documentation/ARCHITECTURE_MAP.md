# Mars Colony ABS architecture and implementation map

**Applies to:** remote `research/mitm-construct-hardening` at `3ac77d5`. For frozen `main` (`aba5f04`), ignore research-only features and read the October 25 checkpoint. [Start at handoff](HANDOFF.md).

## Runtime ownership and flow

```text
Task package (CSV/JSON) + experimental profile / per-agent controller specs
          ↓
SimulationState / Environment: task truth, timing, world resources, sites
          ↓
BrainContextBuilder + controller_context: legal observations and candidate affordances
          ↓
PilotAdapter: Procedural Baseline or local Ollama picks a substantive action
          ↓
Action schema / catalog / ActionGate → translation in Agent → execution
          ↓
Construction / Knowledge / TeamKnowledge / RequestLedger state changes
          ↓
Event logs + controller traces + MetricsCollector + headless/GUI analysis
```

### Source-of-truth map

| Area | Current files | Contract |
|---|---|---|
| App/experiment entry | `interface.py`, `analysis_gui.py`, `modules/experiment_runner.py`, `modules/headless_runner.py` | GUI/headless routes use the same simulation engine; analysis does not own world truth |
| World and time | `modules/simulation.py`, `modules/environment.py`, `modules/phase_definitions.py` | Phase 1 / Phase 2, world seed, resource and terminal-state ownership |
| Agent action interface | `modules/agent.py`, `modules/action_schema.py`, `modules/action_catalog.py`, `modules/action_gate.py` | Explicit action identity and typed args; no secret retargeting or strategic substitutions |
| Per-agent controllers | `modules/controller_spec.py`, `modules/pilot_adapter.py`, `modules/procedural_baseline_pilot.py`, `modules/brain_provider.py` | Procedural (legacy RuleBrain) / local Ollama; separate from task truth |
| Local model transport | `modules/ollama_pilot.py`, `modules/ollama_client.py`, `modules/ollama_prompt.py`, `modules/resource_guard.py`, `modules/inference_governor.py` | Only loopback inference; model tag/preflight and inference waits recorded |
| Observable context | `modules/brain_context.py`, `modules/controller_context.py`, `modules/brain_contract.py` | Whitelist agent-owned DIK and observable affordances, not hidden world state |
| Individual DIK / memory | `modules/knowledge.py`, `modules/task_model.py`, `modules/agent.py` | Source access, transforms/derivations, retention, provenance |
| Request / response | `modules/request_ledger.py` and `modules/agent.py` | Received requests are not self-gaps; Pilot selects responses; provision ≠ uptake |
| Shared artifacts and plans | `modules/team_knowledge.py`, `modules/team_plan_lifecycle.py` | Explicit plan and knowledge externalization; consultation ≠ acquisition |
| Physical construction | `modules/construction.py`, `modules/construction_spec.py`, `modules/support_accounting.py` | Intended choice → possible slip → realized feature → structural validity, distinct from support |
| Experimental parameterization | `modules/experimental_profile.py`, `modules/construct_mapping.py`, `modules/experimental_config.py` | Gestalts, seven constituents, mechanism hooks, explicit override precedence |
| Measurement / analysis | `modules/metrics.py`, `modules/logging_tools.py`, `modules/interaction_graph.py`, `modules/teammate_model_metrics.py` | Read-only metrics must not leak ground truth into Pilot decisions |
| Task package | `config/tasks/mars_colony/` | Canonical runtime CSV/JSON for the version, checked against final human task sources |
| Tests | `tests/` | Existing system/authority/regression; research branch adds contract and specification tests |

### Current experimental constituents

`dik_push_propensity`, `dik_request_propensity`, `externalization_propensity`, `memory_reliability`, `coordination_propensity`, `backup_propensity`, `task_execution_efficiency`. The `compact_panel` freezes residual mechanisms at documented reference values. `memory_reliability` defaults to `1.0`. A neutral `task_execution_efficiency = 0.5` yields a duration multiplier of `1.0` **on the research branch only**.

The verified shared controller context is `controller_context/2` in `modules/controller_context.py`, with separately advertised `executable_actions` and `blocked_actions`; the latter are visible for reasoning but cannot be selected. The Ollama client currently permits read-only `GET /api/ps` in addition to version/tags and chat; its older header only lists the first three paths. See [experimental protocol](EXPERIMENTAL_PROTOCOL.md).

## Current action/knowledge contracts

For exact action argument semantics consult [action_system.md](action_system.md) and [research/MITM_contracts.md](research/MITM_contracts.md). The research branch includes:

- `request_assistance` / addressed `communicate` with a persistent response opportunity (subject to physical communication constraints);
- `externalize_plan` and distinct `externalize_knowledge` (`kind`, `element_id`, optional `project_id`);
- `start_construction` / `continue_construction` / `repair_or_correct_construction` with explicit `design_slot` and `design_option` for specified steps;
- `connect_structures` with explicit connector/endpoints.

A project can be physically complete yet invalid, structurally valid yet unsupported, or valid and supported yet not validated. Keep these separate in analyses. Specified action options are visible; which are compliant is **Environment truth**, not an affordance label.

## Integration warning: historical paths

`Documentation/generic_brain_contract.md` also describes an older plan-request/provider API retained for compatibility; the current experimental controller contract is **per-agent PilotAdapter**. `Documentation/DEVELOPMENT_STATE.md` and checkpoint files record older transitions. Do not substitute obsolete implementation paths into current runtime work.

## Extension procedure

Adding an action: enum/schema → catalog → task availability → affordances → controller adapters → ActionGate → grounded translation → world execution → telemetry → tests.

Adding a task: implement `config/tasks/<task_id>/` with required task files and validate with `python scripts/validate_task_package.py --task-id <task_id>`. Optional `construction_specs.csv` introduces task-specific specification-choice semantics; test both specified and unspecified package behavior.

Adding a controller: implement the same observe/choose interface, per-agent configuration and manifest, legitimate-source restrictions, failure policy, and authority tests; do not bypass the ActionGate.

Adding a measure: distinguish omniscient **analysis-only** access from Pilot-visible state; use immutable event provenance and no state mutation.

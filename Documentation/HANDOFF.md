# Developer handoff — Mars Colony MITM ABS

**Baseline audited:** `main` at `aba5f04ef2f583ded55caaf298b2ed84dbbd2e74` (2026-10-25). The handoff documentation PR is based on that source revision. Recheck the actual checkout before implementation.

## 1. Purpose and research scope

This is a scientific instrument for investigating the Macrocognition in Teams Model (MITM), not a colony optimization product. The model connects individual and team knowledge building, internalized knowledge, externalized representations and problem-solving outcomes. The expanded simulation blueprint additionally makes environmental DIK, agent taskwork and feedback through persistent artifacts explicit. Knowledge becomes actionable through acquisition, contextualization, integration, sharing, uptake and revision; availability is not uptake, agreement is not accuracy, and task completion is not evidence of sound cognition.

The research program should connect human Mars Colony teams, procedural teams and LLM-piloted or mixed teams through common process/outcome constructs, while preserving population and measurement provenance. Ultimately it should support theory-driven and exploratory team profiling, diagnosis of collaborative bottlenecks and tests of targeted team-level interventions. These are research directions, not claims of implemented human ingestion, calibrated personas, validated diagnostic thresholds or an operational intervention product.

Research materials to obtain from the research lead (not necessarily distributed in this public repository): Mars Colony Task Design, Experimenter Script, Team Shared Information and Architect/Botanist/Engineer briefs; Mars Colony variables inventory and theory/measurement notes; Bendell, Williams & Fiore, *Modeling Collaborative Problem Solving: Bridging Theory, Measurement, and Simulation with the Macrocognition in Teams Framework* (accepted manuscript, 2025); Bendell et al. (2024), *Individual and team profiling to support theory of mind in artificial social intelligence*, [DOI](https://doi.org/10.1038/s41598-024-63122-8); Bendell et al. (2021), *Supporting social interactions in human-AI teams: Profiling human teammates from sparse data*; the provisional team-diagnostic framework v0.1. Do not upload private research materials or participant data to the public repository.

## 2. Read in this order

1. [Root README](../readme.md), this file, and [latest checkpoint with addendum](checkpoints/2026-10-25_core_simulator_FINAL_READY.md).
2. [Brain–Mecha–Environment](brain_mecha_environment.md), [generic contract](generic_brain_contract.md), [action system](action_system.md), [procedural baseline](procedural_baseline_pilot.md).
3. [Task package architecture](task_package_architecture.md), [canonical task truth](../config/tasks/mars_colony/CANONICAL_TASK_TRUTH.md).
4. [Parameter layers](parameter_layers.md), [construct mapping](construct_mapping.md), [experimental protocol](EXPERIMENTAL_PROTOCOL.md).
5. [Historical MITM monograph](mitm_documentation.md) for theory, [development chronology](DEVELOPMENT_STATE.md) and dated checkpoints for decisions/evidence. [Documentation audit](DOCUMENTATION_AUDIT.md) explains supersession. [Orientation prompt](DEVELOPER_ORIENTATION_PROMPT.md) is a copyable assignment, not permission to alter code.

For implemented behavior, trace the code, resolved config and tests at the actual revision; historical prose and test expectations can be stale. For scientific intent, consult researcher-approved human materials and theory; config is not evidence that a task rule is scientifically correct. Disagreements require explicit resolution, not an automatic change to either layer.

## 3. Architecture: ownership boundaries

| Component | Authoritative responsibility | Main code |
|---|---|---|
| Pilot / Brain | Choose actions and exact targets using legitimately acquired context; prioritization and strategy | `controller_spec.py`, `pilot_adapter.py`, `procedural_baseline_pilot.py`, `brain_provider.py`, `ollama_pilot.py`, `ollama_prompt.py` |
| Agent Mecha | Provide capacities, local memory and DIK interfaces, observations, communications, action grounding, execution and blocker feedback; do not secretly make strategic choices | `agent.py`, `knowledge.py`, `brain_context.py`, `controller_context.py`, `action_gate.py`, `action_schema.py`, `action_catalog.py` |
| Environment / task | World truth, spatial constraints, resource accounting, construction correctness, phase timing, outcome evaluation | `simulation.py`, `environment.py`, `construction.py`, `support_accounting.py`, `support_reasoning.py`, `task_model.py`, `task_validation.py`; task CSV/JSON |
| External cognition | Persist artifacts and plan lifecycle; expose only the agent's acquired view, not the live store | `team_knowledge.py`, `team_plan_lifecycle.py` |
| Experimental control | Resolve profiles, independent seeds, conditions and per-agent controllers | `experimental_profile.py`, `construct_mapping.py`, `experimental_config.py`, `experiment_runner.py`, `headless_runner.py` |
| Observability | Authoritative event stream, manifests, metrics, episode records, replay and analysis | `logging_tools.py`, `metrics.py`, `aggregate_measures.py`, `observability.py`, `analysis_*.py`, `replay_engine.py` |

Runtime path: simulation tick → legitimate agent-local context and affordances → per-agent PilotAdapter → structured selected action → ActionGate and exact-target grounding → Mecha/environment execution → observed outcomes and event records → future agent context. Actions may be blocked; do not equate selection, execution completion, validation result and mission support. The shared executable/blocked partition is `controller_context.partition_affordances`; the gate rechecks at commit. Local Ollama selects one supplied affordance ID from `controller_context/2`, without direct world access.

### Non-negotiable invariants

- No hidden access to another role's private source, hidden correctness, another agent's DIK or the live shared-knowledge store. Public artifacts must be attended to; messages must carry content to convey it.
- No project creation during lookup or affordance generation; typed committed START is the creation path. Project-specific actions name exact projects. No strategic target swaps or state-creating substitutions by the Mecha; report blockers instead. Do not restore historical scaffolds.
- Resource conservation, lawful spatial access, and construction validity belong to the environment, not the Pilot. Physical completion, validation and effective support are different states.
- Connector START may be speculative; build, explicit CONNECT, then VALIDATE. A connector without a valid endpoint link cannot validate; generator overconnection is representable and service may be indeterminate. Do not implement an optimizer to hide it.
- Preserve controller identity, actual selected/executed action, decision episode, legitimate rejection, acquisition source and timing. Separate simulated time from host waits; no fallback controller for Local Ollama failures or resource throttling.
- Do not give a Pilot knowledge or actions simply because a manipulation should produce an effect. Keep task-specific rules in task config where feasible, and test changes against both controllers.

## 4. Where development stands

The October 25 final checkpoint completed a 12-run engineering diagnostic (pre-addendum), then a small controller-contract cleanup diagnostic. The addendum supersedes earlier claims that Procedural can select known-blocked validation/repair/inspect actions and that completed validation is described as succeeded even if incorrect. Core simulator was judged READY for larger characterization. Prior diagnostics are not all comparable after policy/RNG or context changes. Regression debt remains; the focused final set recorded 379 pass/35 fail with the same 35 on the pre-change tree. Do not label all failures fixed, or count a known failure as a new regression without matching test identities.

Remaining scientific/engineering limitations: LLM perseveration on failed validation despite clear feedback; legal speculative connector starts consuming site slots; truncation of held DIK/history/communications in model context; sparse request opportunities and noisy backup operationalization; uncertainty in scenario scoring and human equivalence. Host memory/resource waits are not simulation time. The human-participant testbed branch was paused at the checkpoint; do not merge, modify or resume it without explicit scope.

## 5. First developer assignment

Start with orientation and baseline reproduction, not new features:
- Verify branch, commit, clean/dirty state, dependencies and the actual controller entry paths. Preserve local changes and historical branches.
- Execute the preflight, static task validation, focused contract tests and seeded short Procedural run in [experimental protocol](EXPERIMENTAL_PROTOCOL.md). Record commands, environment, failure identities, output paths and seed. If local Ollama is available, run a small mixed/controller smoke condition; otherwise report it untested.
- Trace one successful and one blocked action through the canonical contract and one DIK acquisition/transfer/uptake or plan event. Confirm no hidden substitution, knowledge leak or world mutation in queries.
- Review the existing test failure set, unresolved task ambiguities and cleanup candidates. Prioritize verified defects that compromise experimental interpretation; preserve meaningful poor policy behavior. Discuss findings and proposed next changes before changing task truth, model prompts, mechanisms or coefficients.

The next research phase is characterization under frozen settings with meaningful replication, followed by deliberate theory-informed mechanism refinement and human comparison. This is not authorization to run a large LLM batch or redesign the simulator unilaterally.

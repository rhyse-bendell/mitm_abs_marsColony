# Documentation and cleanup audit — frozen-main historical baseline

**Audited source:** main, aba5f04ef2f583ded55caaf298b2ed84dbbd2e74 (October 25, 2026 checkpoint), tree e7807aff91aff0d8e11eec6ace65a4e428a870d4. Audit performed for the December 5, 2026 handoff.

> **Source-history notice.** This audit belongs to the other documentation thread's **October 25 frozen `main`** snapshot, not the current scientific-hardening runtime. It is retained because its per-file cleanup evidence and workflow checks are useful. The merged handoff authority is [Documentation index](README.md), [current cleanup inventory](CLEANUP_AUDIT.md), [research readiness](research/VALIDATION_STATUS.md) and [handoff](HANDOFF.md). Do not use its statement that the October 25 checkpoint is the "latest" status to override post-hardening changes.

## Scope and evidence

Reviewed the tracked recursive Git tree (302 entries including directories; complete, not truncated), documentation families, latest checkpoint/addendum, runtime and task configurations, Python module/entrypoint imports and selected test callers through GitHub at the pinned commit. Direct local clone/network access was unavailable in the audit environment; no simulator run, pytest suite, exhaustive dynamic reachability or full symbol-level dead-code analysis was performed. GitHub code search returned no results even for a confirmed existing symbol, so absence of search results is **not** deletion evidence. Static imports and name references establish some live connections, but absence is not proof of non-use. Do not mistake the audit for a clean runtime or deletion certification.

## Documentation dispositions

| File/family | Disposition |
|---|---|
| [readme.md](../readme.md) | Reconciled root entry point; Python setup, current per-agent controllers, neutral profile, durable sessions and known failure caveats. |
| [HANDOFF.md](HANDOFF.md), [DEVELOPER_ORIENTATION_PROMPT.md](DEVELOPER_ORIENTATION_PROMPT.md), [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) | New consolidated current entry point, orientation assignment and verification/research workflow. |
| [brain_mecha_environment.md](brain_mecha_environment.md), [generic_brain_contract.md](generic_brain_contract.md), [action_system.md](action_system.md), [procedural_baseline_pilot.md](procedural_baseline_pilot.md) | Current contracts reconciled: Local Ollama implemented, context/2, common executable/blocked partition, no silent fallback, exact target authority, connector lifecycle, validation outcome distinction. |
| [parameter_layers.md](parameter_layers.md), [construct_mapping.md](construct_mapping.md) | Current compact-panel vs legacy resolution; canonical config/experimental path, compatibility copies and explicit overrides. |
| [task_package_architecture.md](task_package_architecture.md), [CANONICAL_TASK_TRUTH.md](../config/tasks/mars_colony/CANONICAL_TASK_TRUTH.md) | Current task configuration and source ambiguities; five templates, timing, bridge, connector/support rules. No scientific config changes. |
| [mitm_documentation.md](mitm_documentation.md) | April 2026 design monograph retained in full as historical theory/specification. Banner supersedes outdated implementation, quickstart, fallback and roadmap. |
| [DEVELOPMENT_STATE.md](DEVELOPMENT_STATE.md) | Historical chronological log, not active queue; earlier local/pushed/xfail statuses may be superseded. |
| [brain_architecture_audit.md](brain_architecture_audit.md), [construction_epistemic_authority_delta.md](construction_epistemic_authority_delta.md), [epistemic_derivation_attempt_layer.md](epistemic_derivation_attempt_layer.md), [mars_colony_epistemic_audit.md](mars_colony_epistemic_audit.md) | Historical implementation/audit records labeled with current links. No rewriting historical findings. |
| [docs/experimental_mechanism_audit.md](../docs/experimental_mechanism_audit.md), [docs/profile_behavior_regime_calibration.md](../docs/profile_behavior_regime_calibration.md), [docs/profile_behavior_sanity_audit.md](../docs/profile_behavior_sanity_audit.md), [docs/runtime_plumbing_audit.md](../docs/runtime_plumbing_audit.md) | Historical reports labeled as such; retain referenced JSON evidence in artifacts/. |
| Dated checkpoints | Preserve immutable chronological evidence: October 15 validation/repair, October 16 coordination, October 17 controller-neutral guard, October 22 incomplete final diagnostic, [October 25 FINAL_READY with addendum](checkpoints/2026-10-25_core_simulator_FINAL_READY.md). The last is the current status authority, not a guarantee all historical defects are gone. |

Additional source discrepancies in code comments/config: the ollama_client.py module docstring lists only three endpoints but ALLOWED_PATHS and the read-only residency method also support /api/ps. The legacy task_manifest planner fallback defaults do not apply to the production Local Ollama ControllerSpec. These are documented; updating runtime comments/config should be an explicit follow-up, not a change in behavior hidden in this PR.

## Cleanup findings

This PR is documentation-focused. It does not delete runtime modules, scripts, tests, research logs or configurations. Proposed cleanup priorities below separate verified historical/duplicate artifacts from suspected dead code.

| Candidate | Evidence at audited commit | Disposition / acceptance gate |
|---|---|---|
| `archive/main.py` | Old hard-coded 15+15 minute launcher; imports nonexistent tracked modules `modules.logger` and `modules.visualizer`, calls old Agent/Environment methods. Not a usable current entrypoint. | Confirm no external dependency; remove archived launcher from active tree in cleanup PR (Git history retains it), or retain explicitly historical. Do not repair it into a parallel runtime. |
| `scripts/wip_diagnostics/patch_helper_ed.py` | Hard-coded D: developer path, direct text mutation helper; not a portable diagnostic. | High-priority removal candidate after reference check. No production role established. |
| `scripts/wip_diagnostics/validation_repair_diag.py` | Hard-coded developer path; monkeypatches private RuleBrain and Agent methods, uses a temporary run; historical one-off probe. | Retire or replace with maintained `scripts/repair_obligation_probe.py` if its needed evidence is covered. Verify no external workflow. |
| `tests/manual_replay_planner_request.py` | Manual script explicitly imports legacy OllamaLocalBrainProvider and defaults to /v1/chat/completions. Not a pytest-collected test or canonical Local Ollama replay. | Mark legacy; migrate only if replay still needed, preserving trace semantics; do not advertise it as current. |
| `config/constructs.csv`, `config/construct_to_mechanism.csv`, `config/mechanism_to_hook.csv` | All three are byte-identical to config/experimental counterparts (matching blob SHAs). Default mapper prefers config/experimental; test_construct_mapping.py explicitly calls ConstructMapper(config_dir="config") in two tests. Loader fallback still exists. | Duplicates are real, not safely deletable yet. Migrate direct callers/tests and compatibility fallback together; verify resolved-profile/hook and seed parity before removal. |
| `modules/data_definitions.py` | Header explicitly says reference list, not used directly during simulation; old IDs such as D001 coexist with task-package canonical DIK. | Candidate to archive as researcher reference or remove after checking all imports/tests/external scripts; do not let it become a second task-truth source. |
| `modules/grid_manager.py` | GridManager implementation (pathfinding package); no direct module import found in inspected current runtime entrypoints. | Suspected orphan; verify grouped/dynamic imports, all tests and pathfinding usage before deletion or dependency changes. |
| `modules/observability.py` | Standalone failure-category sets; no direct import found in inspected core modules. | Suspected orphan or unrealized extraction. Check consumers by symbol and test coverage; avoid removing event categories used by external analysis. |
| `modules/procedural_baseline_state.py` | Docstring explicitly calls dataclass an extraction target while Agent fields remain. No direct import found in inspected core modules. | Unconnected scaffold candidate; decide whether ownership extraction is still wanted; do not introduce a second state owner just to use the class. |
| `modules/llm_sanity.py` | Standalone legacy startup sanity implementation; inspected active simulation/Agent/provider source did not directly import it. Analysis and GUI mention historical sanity telemetry. | Verify legacy/stub/test path and historical output compatibility; distinguish code execution from reading old files. |
| `modules/parameter_layers.py` | Explicitly imported by test_parameter_layers.py; does not enumerate seven current constituents. | Test-supported helper, not evidence of live hooks; reconcile with current panel before removal or expansion. |
| `modules/aggregate_measures.py` | test_metrics_outputs.py imports aggregate_run_summaries; downstream research tool may consume it. | Retain until analysis caller audit. |
| `modules/data_browser.py` | interface.py imports and uses session_paths, discover_session_files, preview_file; test_data_tab.py exercises it. | Active. Do not remove based on missing simple import-pattern matches. |
| `OllamaLocalBrainProvider`, legacy async-planner/bootstrap/fallback code in brain_provider.py / agent.py / simulation.py | Canonical ControllerSpec routes Local Ollama elsewhere. tests/conftest.py intentionally reinstates old provider for marked legacy_async_planner_vehicle tests; test_planner_async_resilience.py uses marker; stubs retain old paths. | Compatibility/test debt, not proven dead. Audit and replace test vehicle, preserve stub semantics and distinguish regression from cleanup. |
| `ConstructionManager.find_or_create_connector_project`, `find_support_provider_project`, `add_connector` | Current construction.py defines them; no direct references found outside that file in inspected runtime paths. DEVELOPMENT_STATE notes former support scaffold removed, add_connector separate generic registry. | High-value symbol-level cleanup candidates. Check same-module calls, tests, initialization/fixtures and explicit CONNECT authority before removal. |
| Legacy `colony_support_capacity_proxy` | Checkpoint documents old metric retained; test_metrics_outputs.py explicitly asserts it. Current authoritative structural-support evaluator separate. | Deprecate/migrate consumers and historical schema deliberately; do not silently reinterpret or delete it. |
| `scripts/proof_matrix.py`, characterization scripts, repair probe, task validation/preflight, GUIs/launchers | Documented runnable tools; proof matrix, probe and runners import live modules. | Retain. Standalone tools need not be imported by production. Historical profile/bottleneck audit scripts are diagnostic, not necessarily current experimental protocols. |
| `docs/`, `Documentation/checkpoints/`, `artifacts/`, `Outputs/.gitkeep` | Historical audit/provenance and generated-output placeholder. | Retain. Do not delete research evidence based on absence of imports. |

## Follow-up cleanup verification (local checkout required)

Use a clean checkout/worktree, keep a baseline test inventory and preserve any local changes. From repository root:

```sh
git ls-files
git grep -n -E 'data_definitions|DATA_ELEMENTS|grid_manager|GridManager|procedural_baseline_state|ProceduralBaselineControllerState|modules\.observability|TRANSLATION_FAILURE_CATEGORIES|llm_sanity|StartupLLMSanityConfig|find_or_create_connector_project|find_support_provider_project|add_connector|patch_helper_ed|validation_repair_diag|archive/main.py|manual_replay_planner_request'
git grep -n -E 'ConstructMapper|default_experimental_config_dir|config_dir=|legacy_async_planner_vehicle|OllamaLocalBrainProvider|colony_support_capacity_proxy'
python -m compileall -q modules scripts
python -m pytest --collect-only -q
```

The compile/collection steps are not substitutes for execution. Trace dynamic imports, callbacks, entrypoints, external tools and configuration consumers. Classify each candidate as production, test-only, compatibility, research archive, incomplete design scaffold, or proven unreachable. Use a separate small cleanup PR per cohesive group, with exact deletion evidence, focused tests and same-seed before/after parity. Do not combine scientific/behavioral changes with deletion; record deliberate schema or RNG changes separately. Compare failure identities to baseline. Verify GUI and headless paths and local Ollama when available. No large characterization run is implied by cleanup.

## Handoff gate

Documentation reconciliation is ready for review; runtime certification and exhaustive cleanup remain pending a developer with a checkout. See [HANDOFF.md](HANDOFF.md) for the first assignment and [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) for test commands. Do not report all tests passing or all dead code removed.

# Repository cleanup audit — non-destructive handoff inventory

**Scope:** remote `research/mitm-construct-hardening` at `3ac77d5`, compared with `main = aba5f04`. This is a **read-only static/structural audit** of repository paths and selected code/imports, **not a proof of absence** of dynamically loaded or external callers. No runtime code, scripts, config, historical reports or research outputs were deleted in this PR.

## Strong findings

| Candidate | Evidence | Action |
|---|---|---|
| Three duplicate experimental config file pairs | `config/constructs.csv` vs `config/experimental/constructs.csv`; likewise `construct_to_mechanism.csv` and `mechanism_to_hook.csv` each have **identical Git blob SHA** | Identify canonical loader roots/compatibility callers; then optionally replace aliases with deprecation path in a **separate** tested PR |
| `archive/main.py` | Old absolute Windows location in header; imports `modules.logger` and `modules.visualizer` which do not exist in current tree; hard-coded obsolete 15+15-minute phases | Mark historical/non-runnable. Archive rather than making it an entry point; do not infer its old task timings are current |
| `scripts/wip_diagnostics/patch_helper_ed.py` | Hard-coded `D:\Post-doc Work\mitm_abs_marsColony`; helper directly rewrites files; no documented production invocation | High-priority **manual archive/removal candidate** after confirming no active workflow; do not run during cleanup |
| `scripts/wip_diagnostics/validation_repair_diag.py` | Hard-coded Windows path, monkeypatches `RuleBrain` and `Agent` methods to instrument a run | Historical diagnostic only; test on disposable copy before moving/removing, confirm no external scripts depend on it |
| `modules/data_definitions.py` | File explicitly says it is a reference list **not used directly during simulation**; data IDs do not establish the current task-package registry | Move to clearly labeled historical/reference area or retire after confirming research provenance; `config/tasks/mars_colony/dik_elements.csv` is runtime task data |
| Historical alternative roadmaps | Six `Documentation/ABS_roadmap_*.docx` variants, several checkpoints and old audit files | Label archival in index; preserve rather than silently discarding design provenance |
| Large binary source packets | Source DOCX files range from about 6–38 MiB each; essential participant/task source material | Preserve immutable originals; consider explicit Git LFS/release storage **only after approval** and with reproducible hashes/links |
| No automated workflows | Inspected tree contains no `.github/workflows/` | CI smoke/lint/targeted-test workflow is a future work item, not “already passing CI” |

## Plausible unconnected modules — REVIEW, do not delete

The following have **no direct `from modules.x` / `import modules.x` references in the selected production-source import inventory**, but that is insufficient to establish dead code. Prior to deletion, inspect `from modules import x`, reflection, UI callbacks, tests, external scripts, and direct CLI entrypoints:

| Module | Observation / risk |
|---|---|
| `modules/observability.py` | Constant taxonomy only; no direct production import identified. Check whether event categories are referenced elsewhere by string before retirement |
| `modules/parameter_layers.py` | Four parameter-layer taxonomy enums/sets; not proven wired into parameter resolution; could be research reference |
| `modules/procedural_baseline_state.py` | Dataclass describes an **extraction target** for legacy controller state; no direct active production import identified |
| `modules/grid_manager.py` | A* grid helper, no direct production import identified in reviewed runtime; check GUI/test/pathing use and replacement before removal |
| `modules/llm_sanity.py` | Startup sanity machinery with no direct production import identified; UI retains `enable_startup_llm_sanity` configuration keys, so inspect runtime call sites and feature flags before removal |
| `modules/aggregate_measures.py` | Standalone aggregation utility, no runtime import; has a `__main__` entrypoint. **Not dead merely because it is not imported** |
| `modules/teammate_model_metrics.py` | **Intentionally analysis-only**; must not be imported by agents (it reads teammate ground truth). Preserve |

### Confirmed *not* dead

`modules/data_browser.py` is imported by `interface.py` via `from modules import data_browser` and is tested in `tests/test_data_tab.py`. It was a false positive under a naive explicit-submodule import regex. Similarly, `analysis_gui.py` uses `modules/analysis_*` and `replay_engine.py`. **Do not remove these.**

## Static audit limitations

This review inspected the repository tree and sampled code paths/imports but did not run a complete Python AST import graph, reflection/CLI search, import-time tests, GUI traversal or packaging analysis on the user's local Windows environment. An unreferenced function/module may still be a supported command-line utility, diagnostic, external integration hook, or data-only asset. Do **not** interpret the table as authorization to delete files.

## Suggested safe cleanup sequence

1. Create a full local import/call/CLI reference graph (production, tests, `from modules import x`, explicit dynamic imports, subprocess invocations, documentation commands); classify each path as runtime, dev tool, analysis-only, historical or unresolved.
2. Validate task package on both target versions and run all appropriate tests with **before/after failure identity comparison**, not just totals.
3. Move verified historical tools into `archive/` with a minimal provenance README in a separate PR; leave git history and research reproducibility intact.
4. For duplicate config pairs, confirm the loader's active lookup and any compatibility fallback; avoid deleting either copy until a migration test proves safe.
5. For unused module removal, require no direct/dynamic/test references, no documented CLI use, no import-time feature registration and targeted runtime/GUI smoke tests.
6. Inventory actual disk usage of large packets, experiment outputs and artifacts before a storage cleanup. `Outputs/` is intentionally git-ignored; do not delete sole-copy experimental traces.
7. Only after scientific stakeholder review may old task-design, experimenter, participant packets or checkpoints be moved/renamed; these are evidence, not clutter.

## Documentation inconsistencies resolved in this PR

- Clarifies **main frozen engineering baseline** versus **research scientific-hardening branch**.
- Marks the 2026-10-14 `DEVELOPMENT_STATE.md` and older checkpoints as **historical**, not active status.
- Corrects the controller document's contradictory assertion that `local_ollama` is only a placeholder (the later section already documents it as implemented).
- Updates the action documentation that still claimed only START and CONNECT use structured `action_args`.
- Adds construction specifications, request lifecycle, knowledge-only externalization and model-version limits to current handoff maps.
- Marks Part A of the construct-hardening review as pre-implementation history, superseded by Part B.
- Avoids silently changing source protocol content or user-approved task semantics.

**Not claimed:** all dead code has been proven absent; all historic documents are current; all regression tests pass; the post-hardening model is empirically validated. These remain explicit handoff conditions.

## Additional findings from frozen-main audit PR #243

The parallel audit explicitly identified `tests/manual_replay_planner_request.py` as a non-pytest manual script using retired `OllamaLocalBrainProvider` HTTP behavior; preserve it as legacy until replay semantics are migrated. Its inspection also identified legacy provider, asynchronous planning, bootstrap/fallback and plan-stub paths guarded by `tests/conftest.py` / marked test vehicles: removal requires replacement tests, not import absence alone.

Potentially orphaned `ConstructionManager.find_or_create_connector_project`, `find_support_provider_project`, and `add_connector` must be traced at the **symbol** level, including within the class, reflection and tests. Deprecation of `colony_support_capacity_proxy` also requires downstream schema migration; structural support is the authoritative outcome family, and an older proxy is not human survival.

`modules/parameter_layers.py` and `modules/aggregate_measures.py` have explicit test/CLI roles reported by the audit; retain unless tests and external tools are migrated. `config/experimental/*.csv` is the preferred canonical config set, but legacy `config/*.csv` copies are used by compatibility/test consumers. An identical hash is not enough to delete either copy.

The older audit also identified a harmless source-comment discrepancy: `modules/ollama_client.py` lists three endpoints in its header while `ALLOWED_PATHS` includes the read-only `/api/ps` endpoint. Fixing documentation/source comments can be performed without changing networking behavior. See [historical documentation audit](DOCUMENTATION_AUDIT.md) for specific test dependencies and local `git grep`/pytest collection commands.

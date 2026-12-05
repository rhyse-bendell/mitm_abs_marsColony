# Mars Colony ABS — development handoff

**Handoff reference:** GitHub remote `research/mitm-construct-hardening` at `3ac77d5` (December 5, 2026 inspection). Frozen `main`: `aba5f04`. Review [documentation index](README.md) before modifying the engine. This record is a repository inspection, **not an executed acceptance test**.

## Project and model maturity

The Mars Colony Agent-Based Simulation is a testbed for Macrocognition in Teams (MITM), with distributed role DIK, embodied construction, shared artifacts, coordinated plans, observable knowledge acquisition and repair, and a controller-neutral agent/action interface. Its purpose is to **manipulate mechanisms and study causal/process consequences**, not optimize colony performance or claim the model reproduces human cognition. The MITM model is not empirically validated against human-team data.

**Version boundary:** `main` contains the Oct 25 functional core. The research branch changes model semantics: persistent request/reply ledgers; evidence-grounded teammate beliefs; independent knowledge externalization; specification choices; realized construction features and artifact-derived structural correctness; separation of structural validity, functional support, and validation; a single efficiency duration multiplier. Results from the two versions must not be pooled or compared as if they share a measurement instrument. The historical `Documentation/checkpoints/2026-10-25_core_simulator_FINAL_READY.md` refers to the **original** core.

The [developer orientation prompt](DEVELOPER_ORIENTATION_PROMPT.md) and [experimental/test protocol](EXPERIMENTAL_PROTOCOL.md) from a parallel audit are incorporated as handoff companions. Their October 25 examples remain useful, but the frozen checkpoint is **not** authoritative over the later hardening branch.

## Running the existing software

From the repository root with Python and dependencies available:

```bash
python -m pip install -r requirements.txt
python scripts/preflight_check.py
python scripts/validate_task_package.py --task-id mars_colony
python interface.py
python -m pytest -q
```

- Windows launcher: `launch_interface.bat`; Linux/macOS: `launch_interface.sh`.
- Headless single-condition entry: `python scripts/run_experiment.py --help` (delegates to `modules.experiment_runner`).
- Characterization batch: `python scripts/characterization_batch.py --list-conditions`; the historical default is a 19-condition, **600-s** procedural screening, not a pre-registered MITM outcome study.
- Analysis UI: `analysis_gui.py` / `launch_analysis_gui.bat`.
- For Ollama controllers, install/start a local Ollama service and the explicitly configured installed model tag; the preflight is local-only, model-specific. Procedural-only runs do not depend on Ollama.
- Use fresh `Outputs/<experiment>/` roots. `Outputs/*` is Git-ignored. Handoff **must include** selected raw outputs, manifests, configurations, scripts and hashes separately; a repository clone will not contain those research runs.

Do not infer a green test suite from these commands: the last **reported**, not independently rerun, comparison used 104 non-GUI test files with **103 failures / 1048 passes** on main and **102 failures / 1049 passes** on the research branch, plus **69 newly passing tests**, with no new failures by identity. There is no `.github/workflows/` CI pipeline in the inspected tree. Use baseline-comparison failure identities, not failure totals alone. Check local working tree and results before handoff.

## Design boundaries that must survive refactoring

- **Pilot/controller:** chooses substantive actions, target, design slot/option, knowledge externalization and response to a request. Implementations include `procedural_baseline` (legacy `rule_brain`) and `local_ollama`, assigned **per agent**. A separate unmerged human-participant testbed branch is not part of this handoff baseline.
- **Mecha/agent/middleware:** exposes legitimate DIK, affordances, blocker/rejection information, messaging and physical execution; it does **not** covertly select Pilot strategy, answer questions or replace substantive choices.
- **Environment/construction:** owns hidden truth, site/resource/connectivity/geometry constraints, realized artifact features, validation and support outcomes. A structurally valid but unsupported structure remains structurally valid.
- **Knowledge provenance:** private DIK never leaks into other agents' controller contexts. A received request is about the **requester's** need, not the recipient's known gap. Teammate-belief updates require observable evidence.
- **Externalization:** a plan proposal and an externalized claim/evidence/uncertainty/design note are different acts; consultation and actual DIK uptake are separate outcomes.
- **Construction:** a Pilot chooses an option from a task-defined menu without a correctness label. A stochastic slip can change the realized option; the Environment computes structural validity from realized features; validation does not write structural correctness.
- **Experimental controls:** `compact_panel` resolves seven constituents (DIK push/request, externalization, memory reliability, coordination, backup, execution efficiency); memory default is **1.0**, while several others are 0.5. Parameters are hypothesized—not calibrated human traits. Keep world seed, controller generation seed, controller mix, task config, prompt budget, host/governor effects and model tag explicit.
- **Scientific interpretation:** record proximal behavior, opportunity exposure, intermediate knowledge states, and downstream taskwork separately. Controller-composition conditions (P/A/B/C) conflate number of LLMs with replacement **roles**; they do not independently estimate an LLM-dose effect.

See [architecture map](ARCHITECTURE_MAP.md), [hardening contracts](research/MITM_contracts.md), [research status](research/VALIDATION_STATUS.md).

## Development workflow / acceptance checklist

1. Record branch, complete commit SHA, uncommitted/stashed state, environment and task package checksums **before** running or editing.
2. Preserve `main` as pre-hardening reference; start focused work from the intended branch; do not silently merge research or human-testbed work.
3. Specify whether a change is **docs/observability**, **bug repair**, **theory/behavioral change**, or **experimental analysis**. Treat even a one-line scoring, rule, duration or default change as a model-version change.
4. Trace each proposed new action through schema → task availability → affordance → controller → ActionGate → translation → Environment mutation → events → metrics → tests.
5. Keep tests for illegal access, authority leaks, explicit design choices, request fulfillment, observable validation feedback, supports, and no silent Pilot substitution.
6. Run targeted tests, then compare full feasible non-GUI regression by **failure identity** on main vs current research branch. Document unavailable GUI/host/LLM environments instead of claiming them tested.
7. Run representative seeded procedural and local-model smoke tests *when appropriate and resources permit*, with raw traces and rejection counts. Do not launch costly large batches as a routine cleanup check.
8. Run read-only dependency/entrypoint and documentation-link inventories before deleting modules or documents; evaluate dynamic imports, tests, archived tools and historical reproducibility requirements.
9. Keep an explicit model changelog and prevent mixing pre/post-hardening datasets. Record any unresolved source hierarchy questions for scientific adjudication.
10. PR for review; **do not merge automatically**. For a development handoff, provide clone URL, branch/SHA, runnable commands, environment, source/contract index, known failures, external output locations, open decisions, and next research gates.

**Human experiment vs implemented Phase 2:** the final Experimenter Script (Phase 2 video, item around paragraph 165) states **30 additional civilians and 20 VIPs**; current `phase_definitions.csv` is **40 civilians and 20 VIPs** for Phase 2. This changes experimental demand and should be adjudicated by the research lead in a **separate task-version change**. Other outstanding source assumptions: one-versus-two-brick housing headroom in older materials (the final Architect packet specifies one); connector spacing/site geometry; 100+100 pile brick defaults vs source-proven quantities; how civilian/VIP allocation and score are defined. Do not silently "fix" these.

**Headless raw data:** the one-condition `run_experiment.py` uses an auto-deleted temporary project directory without `--project-root`; `--out` alone persists only the returned summary. Include `--project-root Outputs/<new_run_name>` for reproducible run data and include exact runtime SHA and resolved manifest.

## Known research blockers / open decisions

- The Procedural design variant resolver uses an **any-of** requirement check against the task package's compliant-option set. An audit of local results reported four potentially over-granting compound slots (`floor_wall_colour`, `soil_composition`, `airlock_opening`, `water_stack`). **No correction is present in the inspected remote research branch**. Do not treat 100% informed compliant intent as independent reasoning evidence.
- The 0.5 build-action slip/fidelity default is uncalibrated; multiple required steps suppress final valid structures. Report intended choice, realized option, slip, defect observation and support separately.
- At 600 s, supported capacity is floor dominated; 3,000-s feasibility runs were **reported locally**, but their full six-run report and latest local commit were **not present on the GitHub remote** when inspected. Obtain the user/Claude local outputs before marking this gate complete or merging models.
- Procedural communication-response and externalization action weights are hypothesized; observed event rates are policy outputs, not human norms.
- Evidence-grounded teammate beliefs remain sparse (prior screening reported ~0.02 recall); role-based routing is not proof of learned transactive memory.
- The legacy test suite has many pre-existing failures. Verify identities and their causes, plus reproducibility and the human-participant workflow, before claiming production readiness.

## Immediate next development handoff

1. Reconcile latest **local**, potentially unpushed, feasibility commit/report and run artifacts with remote `research/mitm-construct-hardening`. Do **not** overwrite local work.
2. Correct the compound-slot knowledge over-grant in a **separate, reviewed behavioral PR** using explicitly justified partial-knowledge option constraints; re-run contract/epistemic tests and establish a new model SHA.
3. Verify whole-mission outcome sensitivity, water/support allocation and repair/perseveration without tuning to improve scores.
4. Only then schedule a second pre-specified, matched-seed construct-validation screen; distinguish programmed rules from emergent consequences.
5. See [cleanup audit](CLEANUP_AUDIT.md) for strictly separate, reversible code-removal candidates.

## Handoff provenance

Repository inspected by connected GitHub access; branch tree and selected files compared. No local runtime/GUI/Ollama execution was performed as part of this documentation PR. Earlier experiment/test figures are attributed to existing project reports and are **not** independently replicated here.

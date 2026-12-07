# Experimental and testing protocol

**Scope:** remote scientific-hardening implementation (reference 3ac77d5) together with the October 25 frozen baseline aba5f04 for historical comparisons; use exact current commit and resolved config. This is a research workflow, not a preregistered scientific study or an assertion of human validity. The original October 25 checkpoint is *not* the current hardening-branch contract; see [MITM contracts](research/MITM_contracts.md) and [validation status](research/VALIDATION_STATUS.md).

The hardened implementation adds independent request/reply ledgers, explicit knowledge externalization and construction specification choices. In addition to the general targeted tests below, include: `tests/test_construct_hardening.py`, `tests/test_request_response_lifecycle.py`, `tests/test_knowledge_externalization.py`, `tests/test_construction_specification.py`, and `tests/test_generative_pilot_shared_semantics.py`. The earlier test comparison reported 103 vs 102 non-GUI failures (no new failures by identity), **not** a green full suite. Obtain any later unpushed local feasibility tests before calling the branch current.

## Setup and verification

From repository root, use Python 3.11 where possible, a virtual environment and dependencies from requirements.txt; install pytest separately. See [README](../readme.md). Record git SHA, task/config provenance, platform, Python/dependencies, controller/model tags and settings. Check git status before modifying files; never reset another developer's changes.

```sh
python scripts/preflight_check.py
python scripts/validate_task_package.py
python -m pytest -q tests/test_controller_contract_cleanup.py tests/test_executable_vs_blocked_actions.py tests/test_source_target_authority.py tests/test_mecha_project_authority.py tests/test_structured_action_args_and_typed_start.py tests/test_project_addressed_taskwork.py tests/test_connector_semantics.py tests/test_support_accounting.py tests/test_team_plan_coordination_hardening.py tests/test_experimental_panel.py tests/test_resource_guard_end_to_end.py tests/test_session_artifacts.py
```

This is a suggested focused set, not an asserted passing result from the handoff audit. Then run the appropriate wider non-GUI and GUI suites in a suitable environment, documenting exact exclusions and failures. Compare failure **identities** to a clean base with identical settings, not just counts; some tests are stochastic or environmental. Do not mark failures xfail merely to obtain a green suite. The final checkpoint reports a different 45-file set (379 pass/35 fail, matching pre-change failures).

## First run and reproducibility

```sh
python scripts/run_experiment.py --seed 2 --duration 150 --profile-mode compact_panel --teamwork 0.5 --taskwork 0.5 --project-root Outputs/handoff_smoke
python scripts/run_experiment.py --seed 2 --duration 600 --profile-mode compact_panel --teamwork 0.5 --taskwork 0.5 --set memory_reliability=0.3 --project-root Outputs/handoff_memory
```

The first is a short engineering smoke run; the second is a manipulation example, not an experiment. Create unique output roots, retain sessions and avoid overwriting. Default `run_experiment.py` without `--project-root` uses a cleaned temporary directory; `--out` writes a summary but does not preserve raw sessions by itself. Output paths may also be controlled by `MITM_OUTPUTS_ROOT` / `outputs_root` in appropriate simulator entrypoints. Verify the manifest path.

Repeat the same seed, settings and source revision and compare resolved profiles, process sequences and outcomes (not timestamps or host latency). Compare different seeds for divergence. Seeded Procedural is stochastic but reproducible within a fixed version; the policy RNG and affordance family changes make earlier exact sequence hashes obsolete. Generative determinism is not guaranteed by a seed. Separate world seed and per-agent generation seeds.

## Profile controls

Canonical panel definition: [experimental_profile.json](../config/experimental/experimental_profile.json). All seven constituent mechanisms are independently overridable; high-level teamwork and taskwork are generators of defaults, not interchangeable with each mechanism or a validated latent factor.

| Constituent | Intended mechanism / immediate witness |
|---|---|
| DIK push | Unsolicited provision opportunities, attempts, success and acquired DIK |
| DIK request | Recognized gaps, routed requests, answerability and uptake |
| Externalization | Workspace-gap opportunities, proposals, distinct versions, no-ops, consultations and uptake |
| Memory reliability | Seeded retention of acquired data/information; forgetting, reacquisition and retained elements (not derived-rule forgetting; wrong beliefs are the separate DIK error rates below) |
| Coordination | Plan proposal, explicit support, commitment, legitimate adoption, assigned task-level progress and deviations |
| Backup | Legal other-role/shared-infrastructure work with observable need; current proxy is noisy and needs further validation |
| Task execution efficiency | Action-duration hooks; time per action, not knowledge or strategy quality |

## DIK errors (wrong beliefs)

Run-level rates in `experimental_settings["dik_error"]` (CLI `--dik-error '{...}'`), all 0 by default; at 0 a run is identical to one without the setting. Defined in [dik_error.py](../modules/dik_error.py).

| Rate | Route | Witness |
|---|---|---|
| `source_misread_rate` | Reading a brief or a team artifact encodes a wrong version | `dik_error_introduced` route `source_misread` |
| `memory_corruption_rate_per_min` | A correctly held element turns wrong while held (per element per minute) | route `memory_corruption` |
| `transmission_error_rate` | A sender delivers (or writes on an artifact) a wrong version of something it holds correctly | route `transmission_error` |
| `encoding_error_rate` | A receiver encodes a wrong version of a correct delivery | route `encoding_error` |

Wrong beliefs also spread without a new error (`received_wrong_version`, `artifact_wrong_version`, `derived_from_wrong_input`). Forgetting stays the per-agent `memory_reliability` constituent. A wrong version of a requirement element makes the holder choose, and judge at validation, by one non-compliant option it "recalls". Detection: a conflicting version received, contradictory beliefs about one slot, or disagreement with a teammate's validation observation (`dik_belief_conflict_detected`, `dik_belief_contested`); repair by re-reading a source, re-deriving, or adopting the owner role's version (`dik_belief_revised`, `dik_belief_contest_resolved`). `final_measures.json -> dik_error` reports team accuracy separately from team agreement, plus elements agreed on in a wrong version. Only the Procedural Pilot's design choice reads wrong beliefs; an LLM Pilot sees element ids only, so its choices are not yet affected (its validations and what it passes on are).

`broad_legacy` is the default; `compact_panel` freezes seven residual mechanisms at 0.5. Neutral comparison explicitly uses both gestalts at 0.5; memory default is 1.0, not 0.5. Values resolve once: defaults → gestalt generation → constituent overrides (replace) → explicit logged low-level compatibility overrides. All coefficients/hazards are hypothesized. Some choice effects are implemented in the Procedural policy rather than guaranteed behavior of an LLM controller: establish manipulation fidelity separately for each controller, do not assert equivalence.

## Controller conditions

Assign independently by agent/role in a condition JSON; unlisted agents remain Procedural in the default setup. Example file for a small mixed smoke run (requires a locally installed exact tag; change it only to a verified installed tag):

```json
{
  "profile_mode": "compact_panel",
  "constructs": {"teamwork_potential": 0.5, "taskwork_potential": 0.5},
  "constituent_overrides": {},
  "controller_assignments": {
    "Engineer": {"controller_type": "local_ollama", "settings": {"model": "qwen3.5:9b", "temperature": 0.5, "controller_generation_seed": 301}}
  }
}
```

Save the condition locally, e.g. `Outputs/handoff_mixed.json`, then use `python scripts/run_experiment.py --seed 2 --duration 90 --condition-json Outputs/handoff_mixed.json --project-root Outputs/handoff_mixed`. Check loopback availability and installed model first; never automatically pull/start a model. Use conservative concurrency, and preserve resource wait telemetry. Default controller error halts the run; explicit idle-and-log is a separate condition, not silent fallback. Model-specific prompt limits and host resource state are part of interpretation.

## Characterization

`scripts/characterization_batch.py` has a default 19-condition compact-panel design (A_neutral through S_memory_0.6). Inspect with `--list-conditions`. The October diagnostic P/A/B/C labels refer to a different controller composition matrix; do not confuse them with the default condition letters. Use `--conditions-file` for a new explicit design with per-agent controller assignments. Example **small** procedural characterization:

```sh
python scripts/characterization_batch.py --out Outputs/handoff_char --seeds 0 1 4 --duration 600 --workers 1 --only A_neutral
python scripts/characterization_report.py Outputs/handoff_char
```

Inspect script arguments and actual output first. Limit concurrency to available resources, especially local models. A 600-second run does not reach phase 2. Full mission requires clock-driven 30+20 minutes (3000 simulated seconds), and a complete phase-1 snapshot plus valid final support accounting for phase-aware analysis. The existing runner may stop at a shorter explicit diagnostic horizon; do not call its measures full mission survival.

Recommended sequence: verification of ownership and legality → opportunity-normalized manipulation checks → replicate fixed conditions → assess distributions, variability, interactions and failure modes → only then calibrate against human evidence or preregister hypothesis tests. Freeze the design and version, document exclusion/timeout policies, and retain negative/failed runs. Team composition and controller assignments are condition variables; do not compare aggregate counts across unequal exposure without appropriate normalization.

### Current scientific measurement limits

The 14 construction slots and their `compliant` option lists are Environment truth. Current Procedural Baseline design policy can over-grant compound requirements when it holds only partial DIK. **Report this as a model limitation** until separately corrected. Measure `choice intended → execution slip → feature realized → structural validity → support → validation` at each level; never count 14 slots as 14 independent fidelity exposures (the current policy is once per build action).

The current Phase 2 task-package manifest uses **+40 civilians and +20 VIPs** after 50 in Phase 1; the final Experimenter Script says **+30 civilians and +20 VIPs**. The source discrepancy is unresolved. Report the implemented rule and source separately; do not alter task truth as part of documentation or cleanup.

Use full 3,000-s sessions for mission-level feasibility. At 600 s, supported-capacity scores were largely floor-dominated; even longer local pilots showed potential early knowledge saturation and repair loops. Preserve the choice/repair/support time series and test opportunity-adjusted rates rather than automatically interpreting final score shifts as MITM effects.

## Data and measurement

Inspect session_manifest.json, final_measures.json, events.csv, controller_decisions.jsonl (LLM traces under logs/) and actual session folder contents. Characterization writes per-run summary JSON plus persistent raw sessions. Distinguish:
- selection / intent episode / execution tick / completed action / rejection / actual state mutation;
- acquisition, provision, request, communication success and uptake; externalized but unread vs acquired plan/artifact; agreement vs accuracy;
- material deliveries, core validated houses/greenhouses/generators, food/water connectors, valid links, structural support and bottleneck reasons;
- effective support ranges vs legacy all-types validated count and legacy capacity proxy. Civilian/VIP allocation remains unresolved, so do not present proxy or upper bound as actual supported population;
- simulated time, generation latency, queue waits and resource waits.

Read the latest checkpoint and `modules/metrics.py` / `modules/support_accounting.py` for current schema. Preserve identifiers and source provenance for eventual human/sim comparison; do not pool simulated and human norms. Use observed human measures for validation, not model parameters as direct human survey equivalents.

## Change gate

Every change must identify a demonstrated defect or approved scientific manipulation, explain affected ownership/constructs, include focused regression or manipulation verification, compare before/after at fixed seeds and document expected trajectory changes. Treat poor but legal behavior as data; do not implement a win script, world-truth leakage, unconditional message/backup/repair action, or score-targeted parameter tuning. Record results and outstanding limitations even when the patch works.

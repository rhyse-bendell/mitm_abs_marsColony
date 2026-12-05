# MITM computational validation status and evidence boundaries

**Handoff snapshot:** remote `research/mitm-construct-hardening` at `3ac77d5`, inspected December 5, 2026. This is a research-readiness ledger, **not a new experiment**. [Developer handoff](../HANDOFF.md).

| Criterion | Evidence | Classification |
|---|---|---|
| Engine runs, controller boundaries, task constraints and event traces | 12-run P/A/B/C diagnostic on frozen `main`; focused contract tests; reported regression comparison | Engineering-level verified for the frozen version; legacy failures remain |
| Seven-constituent manipulation fidelity | 45 completed Procedural Baseline 600-s runs, matched seeds 0/1/4, compact panel; run manifests isolated requested changes | Proximal manipulation screening, not theory validation |
| Information exchange/DIK diffusion | Reported role-private diffusion 7% / 38% / 89% at low/baseline/high push, plus source→recipient derivations | Plausible demonstrated computational pathway |
| Memory reliability | Dose-dependent forgetting/reacquisition in screening | Proximal mechanism evidence |
| Request/reply | Stale-gap contamination repaired; research branch introduced persistent ledger and Pilot-selected replies; 15-run probe reports legitimate request→gap-resolved chains in two of three high-request seeds | Mechanism instrumented; policy-dependent uptake, preliminary |
| Independent knowledge externalization | `externalize_knowledge` separate from plan; research probe reports 14.3 events and 3.7 workspace uptakes/run at high propensity | Mechanism instrumented; preliminary and policy-dependent |
| Knowledge→intended build→realized outcome | 14 specification slots; one action-level slip; environment-derived validity; research probe: informed intent 100%, uninformed 38%, informed slip 39% | Implemented pathway **contains a known partial-knowledge over-grant** |
| Supported colony performance | 600-s outcomes frequently floor dominated; full-mission local feasibility was incomplete in remote record | Not yet reliable for confirmatory MITM claims |
| Human-team correspondence / external validity | No held-out human-team comparison in remote code evidence | Not established |

## Study/run provenance

- `main = aba5f04` — frozen October 25 core diagnostic, controller-contract fixes and characterization. The original checkpoint's “READY” was **software characterization readiness**, not construct validity.
- First reported **45-run screening**: `Outputs/mitm_construct_validation_20261025_1155/`; 15 conditions × seeds 0/1/4 × 600 s, all Procedural, no Ollama; outputs are Git-ignored and are **not in the repository**.
- First hardening probe: `Outputs/mitm_hardening_probe_20261025/` (15 runs). First contract fixes also changed the neutral duration from ×0.875 to ×1.0, so model-version comparisons require care.
- Post-hardening 15-run probes and pivot audit: `Outputs/mitm_hardening_probe4_20261025/`, `Outputs/mitm_pivot_audit_20261025/`; refer to `MITM_construct_hardening_review.md` Part B for results, tests and limitations.
- A later **six-run, 3,000-s feasibility design** (N/PUSH_HIGH × seeds 0/1/4) was reported in a local Claude conversation as **only two runs analyzed** before a time limit. Its `Documentation/research/MITM_full_mission_feasibility.md` report and local head `dab6992` were **not present on the inspected GitHub remote**. Do not count those six runs as completed without locating/checking remaining data.
- 104 non-GUI test files: reported main 103 failed/1048 passed vs research branch 102 failed/1049 passed; 69 new tests passed; **not rerun for this documentation review**.

**Task-fidelity mismatch (confirmed from original Experimenter Script):** Phase 2 human protocol adds 30 civilians and 20 VIPs; the actual `phase_definitions.csv` adds 40 civilians and 20 VIPs. This is an unresolved research design decision, **not** a code fix to perform during handoff. Other source/protocol ambiguities include support/resource allocation, 100+100 brick defaults, spatial/connector abstractions and the operative task score.

## Essential construct-validity caveats

1. Parameter→proximal effect is not independent evidence of MITM theory; a programmed policy may produce exactly the behavior it was coded to produce.
2. Knowledge accuracy, knowledge similarity, distribution and coverage must be separated; overlap alone does not measure shared mental-model quality.
3. A role-based routing policy is not evidence that agents learned teammates' expertise.
4. The Procedural design resolver currently uses the task package's `compliant` set when **any** requirement-bearing DIK item is held, even where only partial knowledge exists. Four compound slots are implicated: `floor_wall_colour`, `soil_composition`, `airlock_opening` and `water_stack`. Correct in a **separate behavioral/model-version PR**, then replicate affected tests/contrasts.
5. The `0.5` build-action slip/fidelity default and its behavioral impact are uncalibrated; structure completion, validity, repair, functional water/food connections and support capacity are distinct outcomes.
6. LLM/controller-composition comparisons (P/A/B/C) confound replacement role with number of LLM agents; do not report a pure LLM-dose effect.
7. Probe results with 3 matched seeds are **descriptive**, not confirmatory, and do not validate human cognition.

## Next research gates

- Retrieve and verify all six 3,000-s feasibility runs, code/config/seed fingerprints, reconciliation of core vs connector structure counts, and capacity accounting. Do not mix local/unpushed data into the remote provenance record.
- Audit and repair epistemic over-grant; protect model-version boundary and compare relevant tests.
- Pre-specify opportunity-adjusted manipulation checks, process sequences, measures, paired-seed design and outcome sensitivity before a broad second screen.
- Run held-out human data comparisons using a shared behavioral ontology to evaluate external validity.

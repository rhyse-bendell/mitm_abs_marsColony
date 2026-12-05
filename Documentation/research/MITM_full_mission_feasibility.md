# Full-mission feasibility gate (PARTIAL: 2 of 6 runs analysed)

Branch `research/mitm-construct-hardening`, engine unchanged since `3ac77d5` (HEAD `dab6992` adds one test file). Data: `Outputs/mitm_full_mission_feasibility_20261026_0943/` (git-ignored).
The six-run pilot (N and PUSH_HIGH, seeds 0, 1, 4, 3000 s, compact_panel, Procedural) was still running when this was written. Only seed 0 of each condition had finished
(12 and 17 wall-minutes). Everything below is seed 0 only and descriptive.

## 1. Epistemic audit of `resolve_design_variant`
The rule is any-of: holding any one requirement element makes the Procedural Pilot intend a compliant option, read from the task package's answer key. This is a legitimate,
documented knowledge-application policy when the element states the whole requirement (10 of 14 slots: every element, or the bundle/K element). It over-grants in four compound
slots when only one half is held: `floor_wall_colour` (floor-single OR walls-differ alone), `soil_composition` (brown OR green alone), `airlock_opening`
(`D_ARCH_HOUSE_ENCLOSED` states no opening size), `water_stack` (`D_ENG_WATERGEN_BLUE_ON_GRAY` leaves height open). Alone, each leaves 1/2 to 1/3 of the licensed options
compliant, yet the rule picks 100% compliant. Slot table: `Outputs/mitm_epistemic_audit_20261026/analysis/slot_audit.md` (auditor's reading, not engine data).

Tests `tests/test_design_rule_epistemics.py` (49 pass): none -> whole menu; irrelevant -> identical to none; full -> compliant only; partial -> currently compliant only
(pinned as a characterization of the over-grant).

Prevalence: 2 of 930 choices in the 15 hardening-probe runs were partial-only (0.2%); 0 of 117 in the two pilot runs. I judged it non-blocking but real.
Smallest correction (not applied): add an explicit "rules out" set per insufficient element to `construction_specs.csv` and pick uniformly among options not ruled out.

## 2. Outcome decomposition
Existing events and project state suffice without engine change. Analysis-only additions (`scripts/analyze.py`): projects by class (not started, incomplete, complete-invalid,
valid-unvalidated, validated-unsupported, validated-supported), slots specified, intended vs realized, slips, defect cause and observed/unobserved, repair fixed/broke/left-defect,
validation attempts and outcomes, support and capacity range.

## 3. Seed 0 results (N | PUSH_HIGH)
* Both reach 3000 s with no controller error and enter Phase 2 (~2000 s).
* Projects started 24 | 24; validated and supported 19 | 19; incomplete 4 | 2; complete-invalid 0 | 0. Valid construction is common over 3000 s (1.0-2.3 validated at 600 s),
  but only through many failed validations: 105 | 98 failed vs 19 | 19 passes. Repair choices 182 | 149: 65 | 54 fixed a defect, 33 | 24 broke a compliant slot.
  Max failed validations on one project 15 | 18; 11 | 9 projects had 5 or more. All defects end repaired, so this is a costly cycle, not a permanent trap.
* Initial choices: intended compliant 42/61 | 48/56; slips 28 | 29; realized compliant 29 | 26. Failures are both knowledge-related (uninformed choices: 31 | 15 of the choices) and
  execution-related (slips).
* Plateau: construction stops about 1500 s. After ~2700 s, 70-96% of decisions are `wait` (PUSH_HIGH). Unstarted projects have 0-2 of 10 bricks: resource-bound.
* Capacity (supported civilians): range min 0, max 21 | 6. The minimum is 0 in both because water/food service is underdetermined (generators over-connected; 19 excess
  connections in N). Capacity is floor-dominated at the lower bound; the upper bound differs by one seed and is not interpretable.
* Knowledge: team coverage 0.95 by 500 s in both. Cross-role holding rises 0.29 -> 0.59 (PUSH_HIGH). Requests are few until Phase 2 (59 by 2750 s in PUSH_HIGH),
  provisions 2, uptakes 2, knowledge externalizations 43, consultations 205, artifact acquisitions 9. Knowledge is largely saturated early, so diffusion contrasts live in the first ~1000 s.
  Full series: `analysis/timeseries.csv`.

## 4. Interpretation classes
* Programmed consequences: compliant intended choice when a requirement element is held; ~50% slip rate; derived validity.
* Verified runtime responses: both runs complete; failed validations drive repairs; construction plateaus on bricks.
* Intermediate emergent effects: PUSH_HIGH shows more cross-role holding, requests and externalization (one seed).
* Plausible downstream: informed choices 41 vs 30 in PUSH_HIGH vs N. Suggestive only.
* Not supported: any final-performance difference (19 vs 19 validated); capacity contrasts at N=1.

## 5. Readiness (provisional)
PROCEED WITH RESTRICTED CLAIMS, if (a) the four remaining runs agree in kind, (b) the compound-slot over-grant is corrected or declared a known confound, and (c) knowledge
diffusion is analysed in an early window (<= 1000 s), since later time is saturated and idle. This is not a final decision: 4 of 6 runs are unanalysed.
The larger screen was not launched. Nothing merged. Human-participant branch, `stash@{0}` and `CLAUDE.md` untouched.

# Mars Colony ABS documentation index and authority

**Start here for handoff:** [Development handoff](HANDOFF.md) → [Developer orientation prompt](DEVELOPER_ORIENTATION_PROMPT.md) → [Experimental protocol](EXPERIMENTAL_PROTOCOL.md) → [Architecture and contracts](ARCHITECTURE_MAP.md) → [Research readiness](research/VALIDATION_STATUS.md) → [Cleanup audit](CLEANUP_AUDIT.md).

## Where this documentation applies

The default GitHub branch `main` is the frozen **pre-hardening** engineering baseline at `aba5f04`. The remote `research/mitm-construct-hardening` branch at `3ac77d5` is the **post-hardening** scientific implementation. This documentation update is proposed against the research branch, **not** against main. Do not treat these as interchangeable experiment versions. The original `main` checkpoint calls the original engine READY for characterization, not MITM construct-validated.

The repository contains historical checkpoints and source packets. A document's presence is not proof it is the current runtime contract.

## Source and evidence hierarchy

1. **Task fidelity:** final participant-facing Experimenter Protocol and role/team packets are the scientific source to adjudicate task-rule discrepancies; the older Task Design and roadmaps supply context. Known example: the final Architect brief specifies at least **one brick** of housing headroom; an earlier Task Design text says two. The hardening branch's `construction_specs.csv` implements the former.
2. **Actual executable runtime:** code, `config/tasks/mars_colony/*`, and tests on the **specific commit being executed** determine implemented behavior. If code and final task sources disagree, **report and adjudicate**; do not silently change either.
3. **Current implementation contracts:** [Architecture and contracts](ARCHITECTURE_MAP.md), [MITM contracts](research/MITM_contracts.md), [Action system](action_system.md), [Brain/controller contract](generic_brain_contract.md), [Task package architecture](task_package_architecture.md).
4. **Scientific results:** [Validation status](research/VALIDATION_STATUS.md), [construct hardening review](research/MITM_construct_hardening_review.md). The latter is chronological: **Part A is historical**; Part B supersedes its pending-proposal statements.
5. **Historical references:** `DEVELOPMENT_STATE.md`, `mitm_documentation.md`, `checkpoints/*`, `docs/*`, `ABS_roadmap_*.docx`. Preserve for provenance, do not use old “current status” claims as authority.

## Repository material classes

| Material | Location | Maintenance rule |
|---|---|---|
| Source protocols and theory | `Documentation/*.docx` | Preserve originals, adjudicate revisions explicitly |
| Current developer entry point | `readme.md` and `Documentation/HANDOFF.md` | Keep synchronized with branch/architecture |
| Runtime model and task data | `modules/` and `config/tasks/mars_colony/` | Versioned model; require tests on behavioral changes |
| Research evidence and checkpoints | `Documentation/research/` and `Documentation/checkpoints/` | Historical claims tied to run/commit; never silently rewrite results |
| Run artifacts | `Outputs/` | Git-ignored; must be copied separately for a full handoff |
| Historical auxiliary audits | `docs/`, `artifacts/`, `archive/` | Do not assume unused just because not in runtime imports |

### Documentation update rule

When a behavioral change is made, update the relevant contract, `readme.md`, the handoff/model-version note, and the relevant tests **in the same PR**. Record exact configuration, seed, model, output root, and commit for each research batch. Avoid describing observational probes as construct or human-subject validation.

## Complementary frozen-baseline audit

[October 25 documentation and cleanup audit](DOCUMENTATION_AUDIT.md) records the other thread's code-and-doc review of `main` and preserves its specific suspected legacy functions, test dependencies, and local verification commands. It is **historical**, whereas this index and the active handoff describe the research branch. Archives are labeled at [archive/readme.md](../archive/readme.md) and [scripts/wip_diagnostics/readme.md](../scripts/wip_diagnostics/readme.md).

# Pilot v1: agent-only runs

Two design files define the pilot's cells. Both run with the existing batch script. All settings live in the design file, so a cell can be rerun exactly.

| File | Cells | Controllers |
|---|---|---|
| `config/experimental/designs/pilot_v1_procedural.json` | sharing low / high / mixed x bricks scarce / abundant (6) | all Procedural |
| `config/experimental/designs/pilot_v1_llm.json` | sharing low / high, bricks abundant (2) | all local Ollama, `qwen3.5:9b` |

- **Sharing** sets DIK push, DIK request and externalization together: low 0.35, high 0.8, mixed Architect 0.35 / Engineer 0.5 / Botanist 0.8 (mean 0.55). Low was 0.2 until Dec 7, 2026; at 0.2 scarce-brick teams barely built, so it was raised to 0.35. Do not pool runs from the two settings.
- **Scarce** is the task package default. **Abundant** doubles every pile: structural bricks to 200 + 200 and every typed material x2.
- The LLM file names a model tag. Change it to the tag installed on the machine that runs it.

## Run

```sh
# Procedural arm: 6 cells x 10 seeds, full mission
python scripts/characterization_batch.py --out Outputs/pilot_v1_procedural \
  --conditions-file config/experimental/designs/pilot_v1_procedural.json \
  --seeds 0 1 2 3 4 5 6 7 8 9 --duration 3000 --workers 4

# LLM arm: one run at a time per machine; split seeds across machines
python scripts/characterization_batch.py --out Outputs/pilot_v1_llm_<machine> \
  --conditions-file config/experimental/designs/pilot_v1_llm.json \
  --seeds 0 1 --duration 3000 --workers 1

# One row per run, framework-construct columns
python scripts/extract_construct_features.py Outputs/pilot_v1_procedural --out Outputs/pilot_v1_procedural/features.csv
```

`--only <cell> ...` runs a subset. The feature table has a `batch_condition` column taken from the folder layout.

## Design-file keys

Each cell may set `constructs`, `constituent_overrides`, `controller_assignments`, and these run-level settings, passed unchanged to the simulator:

- `per_agent`: per-role `constructs` / `constituent_overrides`
- `task_condition`: phases, capacity, resources and typed-material stock (validated by `modules/task_condition.py`)
- `dik_error`: wrong-belief rates (`source_misread_rate`, `memory_corruption_rate_per_min`, `transmission_error_rate`, `encoding_error_rate`), all 0 when omitted
- `profile_mode`: `compact_panel` (default) or `broad_legacy`

`description`, `factor` and `level` are labels. Any other key stops the batch with an error instead of being ignored.

## Provenance

Every session manifest and `final_measures.json -> run` now carries `code_provenance`: git commit, branch, whether tracked files had uncommitted changes, and a hash of `modules/`. Do not pool runs whose commit or modules hash differ.

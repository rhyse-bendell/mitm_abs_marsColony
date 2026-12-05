# Construct → Mechanism → Hook Mapping

> **Current panel + legacy mapping layer.** The CSV-based construct→mechanism→hook machinery remains relevant to `broad_legacy` and residual mechanisms; it is not the whole current profile-resolution path. See [parameter layers](parameter_layers.md) and [experimental protocol](EXPERIMENTAL_PROTOCOL.md).

This simulator now supports a conservative mapping pipeline:

1. **Constructs** (researcher-facing manipulations)
2. **Mechanisms** (stable simulator-facing latent behavior variables)
3. **Hooks** (implementation-facing effect points in runtime logic)

## Concepts

- **Constructs** are values researchers set (e.g., `teamwork_potential`, `taskwork_potential`).
- **Mechanisms** are the resolved, per-agent behavioral profile (e.g., `communication_propensity`, `build_speed`, `rule_accuracy`).
- **Hooks** are where mechanisms influence live code paths (e.g., action utility bias, action durations, DIK fidelity, mismatch detection).

## Config files

- `config/experimental/constructs.csv`
  - Defines construct IDs, bounds, defaults, and whether each construct is enabled.
- `config/experimental/construct_to_mechanism.csv`
  - Defines enabled mapping rows from construct values to mechanism values via named transforms.
- `config/experimental/mechanism_to_hook.csv`
  - Defines enabled hook rows from mechanisms to runtime hook effects via named formulas.

## Runtime flow

At simulation initialization:

1. `ConstructMapper` loads and validates the three CSV files.
2. For each agent, the simulation resolves:
   - normalized construct profile
   - resolved mechanism profile
   - resolved hook effects
3. The agent receives these values as:
   - `agent.construct_values`
   - `agent.mechanism_profile`
   - `agent.hook_effects`

The resolved mechanism values are also assigned to existing mechanism-like agent fields for compatibility.

## Teamwork / Taskwork compatibility

The GUI still exposes **Teamwork Potential** and **Taskwork Potential** as before.

- GUI High/Low selections are converted to construct values:
  - High → `1.0`
  - Low → `0.0`
- Existing trait sliders are compatibility/debug **mechanism overrides** and must be explicitly enabled in the GUI. They can mask constituent manipulations; do not use them in a compact-panel comparison unless predeclared.

This preserves the Experiment tab workflow while routing internally through construct → mechanism → hook.

## Extending with a new construct

To add a new construct without changing core code:

1. Add a row to `config/experimental/constructs.csv` with bounds/default and `enabled=true`.
2. Add one or more rows in `config/experimental/construct_to_mechanism.csv` from that construct to mechanism IDs.
3. Ensure transforms are named from the transform registry (`linear`, `linear_centered`).
4. Optionally add mechanism hook rows in `config/experimental/mechanism_to_hook.csv` using supported formulas.
5. Enable rows (`enabled=true`) and run tests.

## Safety and interpretability

- No dynamic eval is used.
- CSV behavior is constrained to named transform/formula registries.
- Bounds are clamped at construct, mechanism, and hook levels.

## Current seven-constituent resolution

`modules/experimental_profile.py` and `config/experimental/experimental_profile.json` define the compact panel: constituent defaults → gestalt-generated values (clamped) → explicit constituent replacements → logged legacy low-level overrides. `compact_panel` freezes seven non-constituent residual mechanisms at 0.5; `broad_legacy` remains the bare-launch default. Memory reliability is independent of gestalts (default 1.0). All coefficients and hazard values are hypothesized, not human-calibrated. New mappings require a grounded mechanism, a reachable runtime hook and manipulation verification; a new CSV row alone does not establish a scientifically usable manipulation.

`modules/experimental_config.py::default_experimental_config_dir` prefers `config/experimental/`; the three root `config/*.csv` copies were byte-identical at the audited SHA and are compatibility inputs (tests explicitly use `config_dir="config"`). Do not edit both by guesswork; consolidate only after migrating callers and testing parity.

Research-branch model-version note: `task_execution_efficiency=0.5` maps to the authored duration (×1.0) after the double-scaling repair; earlier baseline outcomes are not directly comparable. See [validation status](research/VALIDATION_STATUS.md).

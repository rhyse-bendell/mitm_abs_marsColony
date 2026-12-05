# Parameter Layers

- **Pilot capability:** selection, prioritization and interpretation policy.
- **Mecha capability:** execution capacities and reliability (e.g., duration and retention hooks).
- **Environment/task:** world constraints, source distribution, resources, sites and phase timing.
- **Analysis only:** measures and logging fields that must not drive action or state.

`modules/parameter_layers.py` defines a legacy classification helper; do not assume it exhaustively enumerates all current constituents or proves every listed parameter has a runtime hook.

The high-level `teamwork_potential` and `taskwork_potential` generate constituent defaults rather than directly controlling runtime behavior. Current authoritative compact-panel config is [experimental_profile.json](../config/experimental/experimental_profile.json), resolved in modules/experimental_profile.py:
- DIK push, DIK request, externalization, coordination and backup propensity: Pilot choice mechanisms conditioned on actual opportunity; coordination also maps to goal alignment.
- Memory reliability: Mecha retention (seeded forgetting of data/information, not derived knowledge or rule accuracy), independent of both gestalts; defaults to 1.0.
- Task execution efficiency: Mecha action-duration hooks via build speed.

Resolution: constituent default → gestalt-generated value → explicit constituent replacement → logged legacy low-level override. `broad_legacy` default preserves residual construct effects; `compact_panel` freezes the seven residual mechanisms at 0.5. Do not silently use GUI debug overrides or interpret neutral simulated values as population averages. Mechanism choice hooks implemented for Procedural do not guarantee an identical effect for Local Ollama. See [construct mapping](construct_mapping.md), [experimental protocol](EXPERIMENTAL_PROTOCOL.md).

For construction in the scientific-hardening branch, distinguish Pilot-selected compliant intent, execution fidelity/slip, realized artifact validity, functional support and validation. `rule_accuracy` as a trait is not the same as possessing a specific task requirement; see [research contract](research/MITM_contracts.md).

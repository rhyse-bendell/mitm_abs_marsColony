# Procedural Baseline Pilot

Preferred name: **Procedural Baseline Pilot**. Internal controller ID: `procedural_baseline`. Legacy code name and backend alias: `RuleBrain` / `rule_brain`.

Coded hierarchical mode/method/step policy with seeded stochastic action selection (not an invariant sequence across revisions). `ProceduralBaselinePilotAdapter` in modules/procedural_baseline_pilot.py delegates to the provider in brain_provider.py. It chooses an action family then a variant so duplicating equivalent affordances does not inflate family probability. Both main selection and fallback select from `controller_context.partition_affordances` (October 25 cleanup). Blocked affordances remain information; the ActionGate rechecks at execution. Pilot-specific blocked-action recovery is not generic Mecha strategy.

Experimental profiles independently control seven constituents, plus residual legacy mechanisms such as communication propensity, consultation, teammate-model accuracy, rule accuracy and validation/readiness sensitivities. See [parameter layers](parameter_layers.md) and [experimental protocol](EXPERIMENTAL_PROTOCOL.md). Defaults and weights are hypotheses, not human-calibrated scores.

Compare with Local Ollama using the same Mecha, world rules and legitimate context. Never let an LLM agent silently use this Pilot as fallback. Poor baseline performance is a characterization observation, not a justification for hidden rescue or tuning to win.

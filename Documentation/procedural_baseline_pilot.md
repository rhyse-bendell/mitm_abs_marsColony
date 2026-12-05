# Procedural Baseline Pilot

- Preferred name: **Procedural Baseline Pilot**.
- Legacy code name: `RuleBrain`.
- Internal ID: `procedural_baseline`.
- Legacy alias: `rule_brain`.

Deterministic coded pilot with modes, methods, fallback policies, and scaffolds.
Experimentally manipulable pilot capabilities include:
- `communication_propensity`
- `help_tendency`
- `artifact_consultation_tendency` / `artifact_externalization_tendency`
- `validation_thoroughness`
- `build_readiness_sensitivity`
- `mismatch_detection_sensitivity`

Compared with LLM pilots: same mecha, same environment, different pilot reasoning/capability profile.
## Research-branch behavior and limitations

This controller is a programmed, seeded policy, not a human behavioral norm. In the scientific-hardening branch it sees the same legal affordances as the Ollama Pilot, receives explicit request-response opportunities, and can select `externalize_knowledge` independently of `externalize_plan`.

For specified construction slots, `resolve_design_variant()` currently selects among compliant options whenever the Pilot holds **any** associated requirement element; without one it selects uniformly among offered options. That makes intended compliance a **programmed rule**, not independent theory evidence, and over-grants complete correctness for certain partial/compound DIK requirements. See [research readiness](research/VALIDATION_STATUS.md). Do not tune the policy to improve colony outcomes before explicit model-version review.

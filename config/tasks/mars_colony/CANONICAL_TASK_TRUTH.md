# Mars Colony Canonical Task Truth

**Runtime configuration, not final human-task adjudication.** Runtime truth is encoded in this task package and enforced by the simulator. Source discrepancies require researcher approval rather than automatic config/prose reconciliation.

- `phase_definitions.csv`: phase 1 = 30 minutes, 50 civilians; phase 2 = 20 minutes, +40 civilians and +20 VIPs in the current package (additive). Phase 2 is clock-driven; `bridge_bc` gates Site C / second resource pile, not phase progression. `task_manifest.json` sets `end_on_resources_exhausted=false`.
- `construction_parameters.json`: piles A/C 100 bricks each; bridge cost 20; site capacities A=0, B=8, C=16. These are current simulator defaults, not established human-task quantities. The bridge unlocks Site C.
- `construction_templates.csv`: five enabled archetypes — house, greenhouse, water_generator (10 bricks each), food_connector, water_connector (4 bricks each). Sites are capacity-limited containers; each project consumes a site slot, including connectors. No automatic project seeding; typed committed START creates exactly the requested type. Project-specific actions target exact project IDs. Canonical build targets `Build_Site_A|B|C`; old `Build_Table_*` aliases are compatibility only.
- `support_model.json` and `modules/support_accounting.py`: direct food links greenhouse→housing; direct water links generator→housing or greenhouse. Connector order START/build→CONNECT→VALIDATE; endpoint-less connector projects may be built but cannot validate. Self, duplicate and wrong-kind connections are refused. Construction validity and functional support differ; a validated greenhouse without water cannot supply effective food. A third generator link may be physically present; the effective service allocation remains indeterminate under the source rules, represented by ranges, not arbitrary order-based selection.
- Rule IDs use canonical `R_*` references; source/DIK IDs and role-specific source access come from the task CSVs. World truth and hidden correctness are not agent knowledge.

## Unresolved scientific decisions — do not silently change

- Phase 2: +30 civilian in later Experimenter Protocol versus +40 in earlier Task Design/current task package; +20 VIP in both.
- Housing headroom: 1 vs 2 bricks; connector endpoint spacing/cross-site abstraction not resolved (cross-site links remain permitted/logged).
- Brick-budget provenance: 100 + 100 introduced in 45e7793; resource_nodes.csv lists 999; no documented human-source reconciliation. An abundant-resource override is a labeled architecture certification condition, not a default fix.
- Civilian/VIP allocation and mission scoring not specified. Do not implement an optimizer, assume VIP-compatible housing, add alternative capacity values together or treat legacy capacity proxy as observed survival.
- One floorspace/soil unit per project and site-level geometry are abstractions, not physical LEGO measurements.

See [action contract](../../../Documentation/action_system.md), [development chronology](../../../Documentation/DEVELOPMENT_STATE.md) and [current checkpoint](../../../Documentation/checkpoints/2026-10-25_core_simulator_FINAL_READY.md).

# Mars Colony Canonical Task Truth

- Runtime canon for Mars Colony lives in `config/tasks/mars_colony/*`.
- External prose docs can drift; update docs to match config (not vice versa).
- Canonical phase populations:
  - `phase1`: `{"civilians": 50, "VIPs": 0}`
  - `phase2`: `{"civilians": 30, "VIPs": 20}` (arrivals added in phase 2; task package v2 default, from the final Experimenter Script and the Experimenter Log needs 27/10/26/7)
- Phase populations, durations, capacities and pile quantities are defaults of the run-level **task condition** (`task_condition.json`, `modules/task_condition.py`) and can be overridden per run; the resolved condition is recorded in the session manifest.
- Canonical Site C construction/resource access unlock: runtime bridge state (`bridge_bc.status == "complete"`), with site-gating truth configured in `construction_parameters.json`.
- Rule references inside task config should use canonical `R_*` IDs (legacy aliases remain loader-compatible only).
- Construction sites are capacity-limited containers; they are not one-to-one structure templates.
- Site capacities are authoritative as configured (including `site_a_capacity = 0`).
- Construction projects are dynamically instantiated at runtime; mission startup does not auto-seed projects.
- `construction_templates.csv` defines structure archetypes (`house`, `greenhouse`, `water_generator`) that can be instantiated at any buildable site.
- Canonical build interaction targets are `Build_Site_A|B|C`; legacy `Build_Table_*` identifiers are deprecated compatibility aliases only.
## Implemented Mars package — explicit versioned reference values

As inspected on `research/mitm-construct-hardening` at `3ac77d5`:

- `phase_definitions.csv`: Phase 1 **30 minutes and 50 civilians**; Phase 2 **20 minutes and +40 civilians/+20 VIPs** (this note describes `3ac77d5`; task package v2 changes the default to **+30 civilians/+20 VIPs** to match the final Experimenter Script). Bridge to Site C is a world unlock, not the trigger for Phase 2.
- `construction_parameters.json`: 100 bricks in pile A and 100 in pile C; bridge cost 20; site capacities A=0, B=8, C=16. These are runtime defaults, not validated human-source quantities.
- `construction_templates.csv`: **five** enabled types: house, greenhouse, water generator (10 bricks each), and food/water connector (4 bricks each). Start → build → explicit connect → validate applies to connectors.
- `support_model.json`: direct food links from greenhouse to housing; direct water links from generator to housing/greenhouse; generator overconnections leave allocation underdetermined rather than silently choosing winning recipients. `vip_property_modeled=false`; one floorspace unit per house/soil unit per greenhouse is a simulator abstraction, not full LEGO geometry.
- `task_manifest.json`: `end_on_resources_exhausted=false`. Its historical planner fallback options do not override per-agent Local Ollama ControllerSpec semantics.

Do not substitute an unsupported capacity proxy for actual supported civilians/VIPs, and do not assume a formally compliant artifact alone supplies resources.

## Scientific source and branch-version caveat

The runtime configuration above describes the **implemented** truth for the checked-out model version. It is not permission to override final experimenter/participant instructions silently. The final Architect packet specifies **at least one brick of headroom**; an older Task Design source says two. Per Rhyse (task package v2 review), `construction_specs.csv` implements two bricks, and `D_ARCH_HEADROOM` states two.

On `research/mitm-construct-hardening`, `construction_specs.csv` supplies 14 required-choice slots across structure and connector types. Each build action must carry an explicit offered design choice when a slot is pending; the task package stores options and compliant sets for **world adjudication**, not for direct Pilot observation. A validation failure must not create a structural defect. Historical `main = aba5f04` does not include these semantics.

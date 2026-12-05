# MITM Mars Colony Agent-Based Simulation Testbed

An executable research testbed for the **Macrocognition in Teams Model (MITM)**, collaborative problem solving, distributed Data–Information–Knowledge (DIK), and the interaction of teamwork and taskwork.

Mars Colony is the current task package, not the scientific endpoint. Architect, Engineer and Botanist agents must acquire different knowledge, exchange and integrate it, coordinate resources and build a viable colony. The environment adjudicates outcomes; the Pilot chooses strategy. A poor colony can be a scientifically useful observation. The aim is not to maximize a game score or engineer guaranteed team success.

## Start here

- [Developer handoff](Documentation/HANDOFF.md): current architecture, ownership, repository map, priorities and reading order.
- [Developer orientation prompt](Documentation/DEVELOPER_ORIENTATION_PROMPT.md): copy into a new developer session.
- [Experimental and testing protocol](Documentation/EXPERIMENTAL_PROTOCOL.md): profile controls, reproducibility, smoke tests, characterization and metrics.
- [Documentation and cleanup audit](Documentation/DOCUMENTATION_AUDIT.md): status of every documentation family and cleanup candidates.
- [Final core checkpoint, October 25, 2026, including addendum](Documentation/checkpoints/2026-10-25_core_simulator_FINAL_READY.md): latest verified engineering baseline at the time of handoff.
- [Canonical task truth](config/tasks/mars_colony/CANONICAL_TASK_TRUTH.md): implemented scenario rules and unresolved human-task discrepancies.

The April 2026 [MITM design monograph](Documentation/mitm_documentation.md) and [development chronology](Documentation/DEVELOPMENT_STATE.md) retain useful theory and engineering provenance; they are not current execution instructions.

## Quickstart (from repository root)

Python 3.11 is recommended (the Windows launcher prefers it). Install in a virtual environment; Tk/Tcl support is needed for the GUI.

```sh
python -m venv .venv
# Activate .venv (Windows PowerShell: .venv\Scripts\Activate.ps1; POSIX: source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m pip install pytest
python scripts/preflight_check.py
python scripts/validate_task_package.py
python interface.py
```

GUI launch helpers: `launch_interface.bat`, `launch_interface.sh`. Analysis: `python analysis_gui.py` or `launch_analysis_gui.bat`.

A short headless baseline smoke run, with explicit neutral settings and durable raw session output:

```sh
python scripts/run_experiment.py --seed 2 --duration 150 --profile-mode compact_panel --teamwork 0.5 --taskwork 0.5 --project-root Outputs/handoff_smoke
python -m pytest -q tests/test_controller_contract_cleanup.py tests/test_structured_action_args_and_typed_start.py tests/test_connector_semantics.py tests/test_experimental_panel.py
```

Do not interpret a 150-second smoke run as a completed 50-minute mission. Without `--project-root`, the single-condition runner uses a temporary directory that it cleans up; retain raw session outputs for research. Use a fresh run directory for comparisons.

## Controllers and experimental control

- `procedural_baseline`: Procedural Baseline Pilot (legacy code name `RuleBrain`), seeded stochastic selection using coded methods and modes.
- `local_ollama`: per-agent local model through the canonical controller context and action contract. Requires a running loopback Ollama service and an exact installed tag. No cloud service or automatic model download. No silent fallback to another controller.
- Controller identity is assigned per agent, separately from the experimental profile; the same Mecha and world adjudicate both. Use `ControllerSpec`, not the retired legacy provider selection route.
- The seven-constituent compact panel enables controlled mechanism tests. The default broad legacy profile is not the neutral compact reference; explicitly select the intended profile mode and settings.

See [brain contract](Documentation/generic_brain_contract.md), [action system](Documentation/action_system.md) and [parameter layers](Documentation/parameter_layers.md).

## Current status

Core simulator marked READY for larger characterization in the October 25 checkpoint, at source commit [aba5f04](https://github.com/rhyse-bendell/mitm_abs_marsColony/commit/aba5f04ef2f583ded55caaf298b2ed84dbbd2e74). This is not a claim of calibrated human equivalence, all-green tests, or a finished human-participant application. The focused 45-file regression recorded 379 passing / 35 failing tests, with the same failures on the comparison tree (including a known stochastic flaky test). Re-establish the baseline on the actual checkout.

Known limitations include LLM revalidation perseveration, speculative connector proliferation, prompt-history truncation, opportunity-limited teamwork mechanisms, unsettled human-task scoring semantics, and host-resource waits. Do not tune away these observations just to increase colony outcomes.

## Repository map

| Path | Role |
|---|---|
| `interface.py`, `analysis_gui.py` | Interactive simulator and analysis entrypoints |
| `modules/` | Runtime, Pilot adapters, context/gate, DIK, construction, outputs and analysis |
| `config/tasks/mars_colony/` | Task truth, roles, DIK, phase and structure data |
| `config/experimental/` | Experimental profile resolution and mechanisms |
| `scripts/` | Preflight, task validation, experiment runners and diagnostics |
| `tests/` | Unit, integration, regression, GUI and legacy compatibility tests |
| `Documentation/` | Active handoff/contract docs and historical checkpoints |
| `docs/`, `artifacts/` | Historical audit evidence, not a source of current settings |
| `Outputs/` | Generated sessions and reports (ignored by Git except placeholder) |

See the handoff before making behavior-changing changes.

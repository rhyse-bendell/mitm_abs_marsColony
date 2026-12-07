# Build space, connector runs and the 3-D brick log

Added Dec 7, 2026. Code: `modules/build_space.py` (layout), `modules/colony_viewer.py` (viewer), hooks in `modules/construction.py`.

## Rules

| Rule | Source | Setting (`construction_parameters.json` → `build_space`) |
|---|---|---|
| Each buildable site is one 48 x 48 stud baseplate (C, B, A left to right, 16-stud ravine between plates) | Task Design figure 2 (grey baseplates) | `sites.<id>.width / depth / origin` |
| A started structure claims a footprint: first free spot, row by row, 1 stud in from the plate edge | placement is automatic, not a Pilot choice | |
| Footprints stay at least 6 studs apart | Task Design: "at least 6 studs away from other structures" | `structure_spacing_studs` |
| No spot left: the start is refused (`site_space_exhausted`). If only a smaller one fits, the structure is built at the largest size that fits (`size_clamped_by_space_from` on the project) | | |
| A connector link is a run of connector bricks on the ground between a port on each structure | Task Design: connectors must physically connect the structures | |
| Ports on one structure are at least 4 studs apart (a 4 x 4 water generator has 4 ports) | Task Design: "endpoints ... at least 4 studs away from each other" | `endpoint_spacing_studs` |
| A run of L studs uses ceil(L / 4) units of the connector's colour (dark green = `food_line`, dark blue = `water_line`, other = structural bricks). Taken from the endpoints' site stock first, then any reachable pile. Not enough: the link is not legal (`connector_run_materials_insufficient`) | 1 unit = a 1x4 = 4 studs, as in `brick_inventory.py` | `studs_per_line_unit`, `link_run_cost` |
| Size cap: houses and greenhouses at most 6 floor / soil units (was 12) | Rhyse, Dec 7, 2026 | `max_size_units` (task condition) |
| Connector stock 1.5x the printout: dark blue 24 + 12, dark green 12 | Rhyse, Dec 7, 2026 (runs cost bricks, so the printout stock ran out) | `default_material_stock` |

`"build_space": {"enabled": false}` turns all of this off and restores the earlier behaviour. Run cost is charged only with the typed inventory (task package v2).

## Footprints

| Structure | Footprint (studs) |
|---|---|
| House, n floor units | 2x2 floor tiles in a near-square block, inside a 1-stud wall ring: n=1 → 4x4, n=6 → 8x6 |
| Greenhouse, n soil units | soil tiles with walls on the two x ends (breezeway along y): n=1 → 4x2, n=6 → 8x4 |
| Water generator | 4x4 |
| Food / water connector project | none; only its runs |

## What is recorded per run

- `logs/brick_placements.jsonl`: one line per event. `footprint` (a plot claimed), `place` and `remove` (a brick put down or taken off in a rework). Each brick has `t` (sim seconds), `brick_id`, `project_id`, `part` (floor, wall, roof, soil, grass, cover, foundation, water_N, cap, connector_port, connector_run, bridge_deck), `material`, `colour`, and its box: `x, y` in studs on one colony-wide grid, `z` in plates (a brick is 3 plates), `sx, sy` in studs, `sz` in plates.
- `measures/colony_layout.json`: the final plates, footprints, links (ports, cells, studs, units, material) and bricks.
- `measures/final_measures.json` → `construction.build_space`: space used per site, bricks in place by material, links and run studs/units, sizes cut down by space.
- `colony_view.html` in the session folder: open it in a browser. Drag to orbit, wheel to zoom, the slider (or Play) replays the build by sim time. Dashed outlines are claimed plots.

Rebuild the viewer (and optionally a PNG) from a session folder: `python scripts/render_colony.py <session_folder> --png colony.png`.

## How bricks are derived

The brick layout represents what the construction model already decided; it does not change any decision. Each completed build step adds its part, using the realised option: floor colour scheme (pink for VIP; mixed floors alternate), wall height from the realised headroom, roof or open top, airlock gap 2 or 4 studs wide (none for `no_opening`), soil as brown bricks under a light-green plate, glass or opaque cover over a 2-brick air gap, generator foundation, 1 to 3 layers of translucent blue, cap. A rework replaces the part's bricks and logs the removals and placements.

## Known abstractions

- Placement is automatic. In the human task, where to build is a team decision.
- The structural brick cost of a structure is still the package formula (10 + 5 per extra size unit), not the count of bricks in the 3-D layout. The two can differ.
- Runs take the shortest L path; they may cross another footprint, and a cross-site run crosses the ravine directly rather than along the bridge.
- Run bricks for links are drawn without a separate cart trip.

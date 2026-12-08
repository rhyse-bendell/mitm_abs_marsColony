"""Rebuild a run's 3-D colony viewer (colony_view.html) from its session folder.

    python scripts/render_colony.py <session_folder> [--out path.html] [--png path.png]

Reads measures/colony_layout.json (plates, structures) and logs/brick_placements.jsonl (every brick place/remove with sim time and
grid box). --png also saves a screenshot through Playwright when it is installed.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.colony_viewer import write_viewer  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session_folder")
    ap.add_argument("--out")
    ap.add_argument("--png")
    args = ap.parse_args(argv)
    folder = Path(args.session_folder)
    snapshot = json.loads((folder / "measures" / "colony_layout.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (folder / "logs" / "brick_placements.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    out = write_viewer(snapshot, events, Path(args.out) if args.out else folder / "colony_view.html", title=folder.name)
    print(out)
    if args.png:
        script = ("const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1400,height:900}});"
                  f"await p.goto({json.dumps(out.resolve().as_uri())});await p.waitForTimeout(500);await p.screenshot({{path:{json.dumps(str(Path(args.png).resolve()))}}});await b.close();}})();")
        subprocess.run(["node", "-e", script], check=True)
        print(args.png)


if __name__ == "__main__":
    main()

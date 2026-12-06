"""Run the non-GUI test suite and compare failures by test identity.

The suite has pre-existing failures, so a raw pass/fail total says little.
This script fails only when a test that is NOT listed in
``tests/known_failures.txt`` (or ``tests/known_flaky.txt``) fails. It also
reports known failures that now pass, so the list can be trimmed.

Usage:
    python scripts/check_known_failures.py            # run pytest, then compare
    python scripts/check_known_failures.py --junit report.xml   # compare an existing report
    python scripts/check_known_failures.py --write    # rewrite known_failures.txt from this run

Extra pytest arguments can follow ``--``, e.g. ``-- -n 4``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
KNOWN = TESTS / "known_failures.txt"
FLAKY = TESTS / "known_flaky.txt"

# GUI/Tk test files need a display and are run separately.
GUI_MARKERS = ("gui", "interface", "tab_helper")


def _read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return ids


def _gui_ignores() -> list[str]:
    return [
        f"--ignore=tests/{p.name}"
        for p in sorted(TESTS.glob("test_*.py"))
        if any(marker in p.name for marker in GUI_MARKERS)
    ]


def _node_id(case: ET.Element) -> str:
    classname = case.get("classname", "")
    name = case.get("name", "")
    if not classname:  # collection error: name is the dotted module path
        return name.replace(".", "/") + ".py"
    file_attr = case.get("file")
    parts = classname.split(".")
    # classname is "tests.test_x" or "tests.test_x.TestClass"
    module_parts = []
    class_parts = []
    for i, part in enumerate(parts):
        module_parts.append(part)
        candidate = ROOT.joinpath(*module_parts).with_suffix(".py")
        if candidate.exists():
            class_parts = parts[i + 1:]
            break
    else:
        module_parts, class_parts = parts, []
    path = file_attr or "/".join(module_parts) + ".py"
    return "::".join([path] + class_parts + [name])


def _failures_from_junit(path: Path) -> tuple[set[str], set[str], int]:
    """Return (failed ids, ids not runnable in this environment, total cases)."""
    tree = ET.parse(path)
    failed: set[str] = set()
    env_skipped: set[str] = set()
    total = 0
    for case in tree.iter("testcase"):
        total += 1
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is None:
            continue
        node = _node_id(case)
        detail = (problem.get("message") or "") + (problem.text or "")
        if "No module named 'tkinter'" in detail or "No module named '_tkinter'" in detail:
            env_skipped.add(node)  # Tk is not installed here; not a code failure
        else:
            failed.add(node)
    return failed, env_skipped, total


def _run_pytest(junit: Path, extra: list[str]) -> int:
    cmd = [
        sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider",
        f"--junitxml={junit}", *_gui_ignores(), *extra,
    ]
    env = dict(os.environ, MPLBACKEND="Agg")
    print("Running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env=env)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        idx = argv.index("--")
        argv, extra = argv[:idx], argv[idx + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit", type=Path, help="compare an existing JUnit XML report instead of running pytest")
    parser.add_argument("--write", action="store_true", help="rewrite tests/known_failures.txt from this run")
    args = parser.parse_args(argv)

    if args.junit:
        junit = args.junit
    else:
        junit = Path(tempfile.mkdtemp()) / "junit.xml"
        _run_pytest(junit, extra)
    if not junit.exists():
        print("No JUnit report was produced; pytest did not run.", file=sys.stderr)
        return 2

    failed, env_skipped, total = _failures_from_junit(junit)
    known = _read_ids(KNOWN)
    flaky = _read_ids(FLAKY)

    if args.write:
        KNOWN.write_text("".join(f"{t}\n" for t in sorted(failed - flaky)), encoding="utf-8")
        print(f"Wrote {len(failed - flaky)} known failures to {KNOWN.relative_to(ROOT)}")
        return 0

    new = sorted(failed - known - flaky)
    fixed = sorted(known - failed - env_skipped)
    print(f"\n{total} tests, {len(failed)} failed; {len(known)} known failures, {len(flaky)} known flaky.")
    if env_skipped:
        print(f"{len(env_skipped)} test modules could not be imported because Tk is not installed (not counted):")
        for t in sorted(env_skipped):
            print("  ", t)
    if fixed:
        print(f"\n{len(fixed)} known failures now pass (remove them from tests/known_failures.txt):")
        for t in fixed:
            print("  ", t)
    if new:
        print(f"\n{len(new)} NEW failures (not in tests/known_failures.txt):")
        for t in new:
            print("  ", t)
        return 1
    print("\nNo new failures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

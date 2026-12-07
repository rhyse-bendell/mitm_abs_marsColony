"""Pilot readiness: batch designs carry per-role profiles, task conditions and wrong-belief rates;
every run records which code produced it."""
import json
from pathlib import Path

import pytest

from scripts import characterization_batch as cb

ROOT = Path(__file__).resolve().parents[1]


def test_design_pass_through_keys_reach_settings():
    spec = {
        "constituent_overrides": {"dik_push_propensity": 0.2},
        "per_agent": {"Engineer": {"constituent_overrides": {"dik_push_propensity": 0.8}}},
        "task_condition": {"resources": {"pile_a_quantity": 200}},
        "dik_error": {"source_misread_rate": 0.05},
    }
    cb.CONDITIONS["t_cond"] = cb._cond_from_design("t_cond", spec)
    try:
        s = cb._settings("t_cond")
    finally:
        cb.CONDITIONS.pop("t_cond", None)
    assert s["per_agent"]["Engineer"]["constituent_overrides"]["dik_push_propensity"] == 0.8
    assert s["task_condition"] == {"resources": {"pile_a_quantity": 200}}
    assert s["dik_error"] == {"source_misread_rate": 0.05}
    assert s["profile_mode"] == "compact_panel"


def test_design_rejects_unknown_keys():
    with pytest.raises(SystemExit):
        cb._cond_from_design("bad", {"constituent_overides": {}})


@pytest.mark.parametrize("name", ["pilot_v1_procedural.json", "pilot_v1_llm.json"])
def test_pilot_designs_load(name):
    design = json.loads((ROOT / "config" / "experimental" / "designs" / name).read_text(encoding="utf-8"))
    for cname, spec in design.items():
        cb._cond_from_design(cname, spec)


def test_code_provenance_recorded():
    from modules.simulation import SimulationState

    prov = SimulationState._code_provenance(object.__new__(SimulationState))
    assert set(prov) == {"git_sha", "git_branch", "git_dirty", "modules_sha1"}
    assert prov["modules_sha1"] and len(prov["modules_sha1"]) == 12


def test_sessions_started_in_the_same_second_get_separate_folders(tmp_path):
    from modules.logging_tools import OutputSessionManager

    a = OutputSessionManager("same", project_root=tmp_path, outputs_root=tmp_path / "out")
    b = OutputSessionManager("same", project_root=tmp_path, outputs_root=tmp_path / "out")
    assert a.session_folder != b.session_folder
    assert a.session_folder.is_dir() and b.session_folder.is_dir()


def test_an_explicit_timestamp_keeps_its_exact_folder(tmp_path):
    from modules.logging_tools import OutputSessionManager

    s = OutputSessionManager("dt", timestamp="20260101_000000", project_root=tmp_path, outputs_root=tmp_path / "out")
    assert s.session_folder.name == "dt_20260101_000000"

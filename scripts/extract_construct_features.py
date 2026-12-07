#!/usr/bin/env python3
"""Read-only: one row of framework-construct features per simulator session.

Walks a root folder for session folders (any folder holding session_manifest.json
or measures/final_measures.json) and writes a CSV with one row per session.
Columns are prefixed by the Team Diagnostic Framework construct they serve
(C01_, C02_, ... F04_). Early-window (<= --early s) versions are included for
the diffusion measures, because knowledge saturates early in full runs.

Never modifies anything under the root. Tolerates older schemas: a missing
field becomes an empty cell. Standard library only.

Usage:
  python scripts/extract_construct_features.py Outputs --out construct_features.csv
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:  # Windows: C long is 32-bit
    csv.field_size_limit(2**31 - 1)

ROLE_PREFIX = {"ARCH": "architect", "ENG": "engineer", "BOT": "botanist", "SHARED": "team"}
CHECKPOINTS = (300, 600, 1000, 1800, 3000)


def role_of(element_id):
    parts = str(element_id).split("_")
    return ROLE_PREFIX.get(parts[1], "?") if len(parts) > 1 else "?"


def load_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def find_sessions(root):
    for dirpath, dirnames, filenames in os.walk(root):
        if "session_manifest.json" in filenames or (
            os.path.basename(dirpath) == "measures" and "final_measures.json" in filenames
        ):
            yield dirpath if os.path.basename(dirpath) != "measures" else os.path.dirname(dirpath)
            dirnames[:] = []


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else None


def scan_events(path, early):
    s = Counter()
    held = defaultdict(set)  # agent -> element ids held (acquired, not forgotten)
    snapshots = {}
    pending_cp = list(CHECKPOINTS)
    phase2_time = None
    last_time = 0.0

    def snap(t):
        agents = sorted(held)
        pairs = [jaccard(held[a], held[b]) for i, a in enumerate(agents) for b in agents[i + 1:]]
        pairs = [p for p in pairs if p is not None]
        snapshots[t] = sum(pairs) / len(pairs) if pairs else None

    def add(agent, ids):
        for i in ids or []:
            if isinstance(i, str) and len(i) < 80:
                held[agent].add(i)

    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                t = float(row.get("time") or 0)
            except ValueError:
                t = last_time
            while pending_cp and t > pending_cp[0]:
                snap(pending_cp.pop(0))
            last_time = t
            et = row.get("event_type") or row.get("event") or ""
            s["n_events"] += 1
            if et not in INTERESTING:
                continue
            try:
                p = json.loads(row.get("payload") or "{}")
            except Exception:
                p = {}
            if not isinstance(p, dict):
                p = {}
            e = t <= early
            agent = p.get("agent") or p.get("agent_id")
            if et in ("dik_acquired_from_inspect", "shared_source_dik_acquired_agent"):
                add(agent, (p.get("new_data_ids") or []) + (p.get("new_information_ids") or []))
                s["C01_inspect_acquisitions"] += 1
            elif et == "dik_derivation_executed":
                s["C01_derivations_executed"] += 1
                add(agent, [p.get("output_element_id")])
                roles = {role_of(x) for x in p.get("required_inputs") or []} - {"team", "?"}
                if len(roles) > 1:
                    s["C03_cross_role_derivations"] += 1
                    s["C03_cross_role_derivations_early"] += e
                    if "C03_first_cross_role_time" not in s:
                        s["C03_first_cross_role_time"] = t
            elif et == "derivation_failed":
                s["C01_derivations_failed"] += 1
            elif et == "derivation_blocked_missing_prereq":
                s["C01_derivations_blocked_missing_prereq"] += 1
            elif et == "packet_absorption_failed":
                s["C01_absorption_failures"] += 1
            elif et == "communication_exchange":
                s["C02_messages"] += 1
                s["C02_messages_early"] += e
                provided = p.get("provided_element_ids") or []
                if provided:
                    s["C02_provisions"] += 1
                    s["C02_provisions_early"] += e
                    s["C02_elements_provided"] += len(provided)
                    if p.get("receiver_dik_changed"):
                        s["C02_provisions_taken_up"] += 1
                        s["C02_provisions_taken_up_early"] += e
                        add(p.get("receiver"), provided)
                    if any(role_of(x) not in ("team", role_of_agent(p.get("sender"))) for x in provided):
                        s["C02_role_unique_provisions"] += 1
                if p.get("receiver_gap_reduced"):
                    s["C02_gap_reduced"] += 1
                key = "B06_msg_%s_to_%s" % (p.get("sender"), p.get("receiver"))
                s[key] += 1
            elif et == "dik_request_received":
                s["C02_requests"] += 1
                s["C02_requests_early"] += e
                if (p.get("respondable_count") or 0) > 0:
                    s["C06_requests_routed_to_holder"] += 1
            elif et == "dik_request_closed":
                if p.get("provided_ids"):
                    s["C02_requests_answered"] += 1
                else:
                    s["C02_requests_unanswered"] += 1
            elif et == "knowledge_externalized":
                s["C04_knowledge_externalizations"] += 1
                s["C04_knowledge_externalizations_early"] += e
                s["C04_elements_externalized"] += len(p.get("element_ids") or [])
            elif et == "artifact_consulted":
                s["C04_artifact_consultations"] += 1
            elif et == "dik_acquired_from_artifact":
                s["C04_acquisitions_from_artifact"] += 1
                s["C04_acquisitions_from_artifact_early"] += e
                if p.get("author") and p.get("author") != agent:
                    s["C04_cross_author_artifact_uptake"] += 1
                add(agent, [p.get("information_id")])
            elif et == "rule_adopted":
                add(agent, [p.get("rule_id")])
            elif et == "teammate_model_updated":
                s["C06_teammate_model_updates"] += 1
            elif et == "construction_design_choice_made":
                s["C01_design_choices"] += 1
                s["C01_design_choices_informed"] += bool(p.get("actor_held_requirement"))
                s["C01_design_choices_intended_compliant"] += bool(p.get("intended_compliant"))
            elif et == "construction_execution_slip":
                s["A01_execution_slips"] += 1
            elif et == "construction_validated_incorrect":
                s["E01_validations_failed"] += 1
            elif et == "construction_validated_correct":
                s["E01_validations_passed"] += 1
            elif et == "construction_mismatch_detected":
                s["E01_mismatches_detected"] += 1
            elif et == "construction_repair_episode":
                s["E01_repair_episodes"] += 1
            elif et == "assistance_requested":
                s["D07_assistance_requests"] += 1
            elif et == "project_state_message_received":
                s["D06_project_state_messages"] += 1
            elif et == "support_deficit_recognized":
                s["D02_support_deficits_recognized"] += 1
            elif et == "team_plan_proposed":
                s["D04_plan_proposals"] += 1
                if "D04_first_plan_time" not in s:
                    s["D04_first_plan_time"] = t
            elif et == "team_plan_committed":
                s["D04_plan_commitments"] += 1
            elif et == "dik_error_introduced":
                s["C05_wrong_beliefs_introduced"] += 1
                s["C05_wrong_beliefs_introduced_via_%s" % p.get("route")] += 1
            elif et == "dik_belief_conflict_detected":
                s["E01_belief_conflicts_detected"] += 1
            elif et == "dik_belief_revised":
                s["E01_beliefs_revised"] += 1
            elif et in ("phase_transition", "phase_started", "phase_changed"):
                if phase2_time is None and t > 0:
                    phase2_time = t
    while pending_cp and last_time >= pending_cp[0]:
        snap(pending_cp.pop(0))
    snap("end")
    for cp, v in snapshots.items():
        s["C05_pairwise_dik_jaccard_%s" % cp] = None if v is None else round(v, 4)
    s["E03_phase2_entry_time"] = phase2_time
    s["sim_time_last_event"] = last_time
    return s


def role_of_agent(name):
    return {"Architect": "architect", "Engineer": "engineer", "Botanist": "botanist"}.get(name, "?")


INTERESTING = {
    "dik_acquired_from_inspect", "shared_source_dik_acquired_agent", "dik_derivation_executed",
    "derivation_failed", "derivation_blocked_missing_prereq", "packet_absorption_failed",
    "communication_exchange", "dik_request_received", "dik_request_closed", "knowledge_externalized",
    "artifact_consulted", "dik_acquired_from_artifact", "rule_adopted", "teammate_model_updated",
    "construction_design_choice_made", "construction_execution_slip", "construction_validated_incorrect",
    "construction_validated_correct", "construction_mismatch_detected", "construction_repair_episode",
    "assistance_requested", "project_state_message_received", "support_deficit_recognized",
    "team_plan_proposed", "team_plan_committed", "phase_transition", "phase_started", "phase_changed",
    "dik_error_introduced", "dik_belief_conflict_detected", "dik_belief_revised",
}


def session_row(folder, early):
    r = {"session_folder": folder}
    man = load_json(os.path.join(folder, "session_manifest.json")) or {}
    fm = load_json(os.path.join(folder, "measures", "final_measures.json")) or {}
    r["seed"] = man.get("seed", dig(fm, "run", "seed"))
    # characterization_batch.py layout: <out>/runs/<condition>/seed_<n>/Outputs/<session>
    parts = os.path.normpath(folder).split(os.sep)
    if "runs" in parts and len(parts) > parts.index("runs") + 2 and parts[parts.index("runs") + 2].startswith("seed_"):
        r["batch_condition"] = parts[parts.index("runs") + 1]
    prov = man.get("code_provenance") or dig(fm, "run", "code_provenance") or {}
    r["git_sha"] = prov.get("git_sha") or man.get("git_sha")
    r["git_dirty"] = prov.get("git_dirty")
    r["modules_sha1"] = prov.get("modules_sha1")
    tc = man.get("task_condition") or fm.get("task_condition") or {}
    r["task_condition_sha1"] = tc.get("sha1")
    r["task_condition_overridden"] = "|".join(tc.get("overridden") or []) or None
    r["composition"] = dig(man, "controller_assignments", "composition_id")
    r["local_model"] = man.get("local_model_name")
    r["fallback_count"] = man.get("fallback_count")
    r["sim_time_end"] = dig(fm, "run", "sim_time_end")
    r["terminal_state"] = dig(fm, "run", "terminal_state")
    r["phase_at_end"] = dig(fm, "run", "phase_at_end")
    r["phase2_civilians_in_package"] = dig(fm, "mission", "phase_targets", "Phase 2", "civilians")
    per_agent = dig(fm, "experimental", "per_agent") or {}
    cons = defaultdict(list)
    for role, d in per_agent.items():
        for k, v in (d.get("resolved_constituents") or {}).items():
            r["A_%s_%s" % (role, k)] = v
            cons[k].append(v)
        r["D07_backup_actions_%s" % role] = d.get("backup_actions")
        r["B06_taskwork_completed_%s" % role] = d.get("taskwork_completed")
    for k, vals in cons.items():
        m = sum(vals) / len(vals)
        r["B01_mean_%s" % k] = round(m, 4)
        r["B02_range_%s" % k] = round(max(vals) - min(vals), 4)
    team = dig(fm, "experimental", "team") or {}
    for k in ("provision_attempts", "provision_successes", "request_attempts", "request_successes",
              "knowledge_externalizations", "externalized_dik_elements", "dik_acquired", "dik_forgotten",
              "backup_actions", "repair_applications", "repair_successes", "validation_attempts",
              "validation_failures"):
        r["team_%s" % k] = team.get(k)
    tp = dig(fm, "team_plan_process") or {}
    for k in ("proposals", "committed_plans", "commitment_rate", "assignments_deviated",
              "deviation_or_block_rate", "taskwork_aligned_proportion", "mean_agents_aligned_while_any_plan_active"):
        r["D04_D05_%s" % k] = tp.get(k)
    ob = dig(fm, "construction", "outcome_breakdown") or {}
    for k in ("validated_houses", "validated_greenhouses", "validated_generators", "validated_food_connectors",
              "validated_water_connectors", "projects_started", "speculative_connector_projects",
              "connector_links_total"):
        r["F03_%s" % k] = ob.get(k)
    for k in ("supported_civilian_capacity", "supported_vip_capacity_if_vip_compatible"):
        rng = ob.get(k) or {}
        r["F01_%s_min" % k] = rng.get("min")
        r["F01_%s_max" % k] = rng.get("max")
    r["F01_mission_success"] = dig(fm, "mission", "mission_success")
    # Experimenter Log rubric (task package v2): counts against needs, at end of run and at each phase end
    rub = fm.get("experimenter_rubric") or {}
    snaps = [("end", rub.get("end_of_run") or {})]
    ph = rub.get("phase_end_snapshots") or {}
    snaps += list(ph.items()) if isinstance(ph, dict) else [(str(i), x) for i, x in enumerate(ph)]
    for label, snap in snaps:
        label = str(label).replace(" ", "")
        for k, v in (snap.get("counts") or {}).items():
            r["F01_rubric_%s_%s" % (label, k)] = v
            need = (snap.get("needs") or {}).get(k.replace("_built_connected", ""))
            if need:
                r["F01_rubric_%s_%s_share_of_need" % (label, k)] = round(min(1.0, (v or 0) / need), 4)
        conn = snap.get("resource_connections") or {}
        for res in ("water", "food"):
            r["F03_rubric_%s_%s_connections_built" % (label, res)] = dig(conn, res, "built")
            r["F03_rubric_%s_%s_connections_functional_min" % (label, res)] = dig(conn, res, "functional", "min")
            r["F03_rubric_%s_%s_connections_functional_max" % (label, res)] = dig(conn, res, "functional", "max")
        errs = snap.get("construction_errors") or {}
        for k in ("structures_with_errors", "near_miss_structures", "slot_errors_final", "errors_introduced", "errors_repaired",
                  "structures_with_detected_errors"):
            r["E01_rubric_%s_%s" % (label, k)] = errs.get(k)
        for cause, n in (errs.get("by_cause") or {}).items():
            r["E01_rubric_%s_slot_errors_cause_%s" % (label, cause)] = n
    # Wrong beliefs (PR 251): accuracy separately from agreement; scalar fields only
    de = fm.get("dik_error") or {}

    def flat(prefix, d, depth=0):
        for k, v in d.items():
            if isinstance(v, dict) and depth < 2:
                flat("%s_%s" % (prefix, k), v, depth + 1)
            elif isinstance(v, (int, float, str, bool)) or v is None:
                r["%s_%s" % (prefix, k)] = v
    flat("C05_dik_error", de)
    r["F02_bricks_to_projects"] = dig(fm, "construction", "bricks_delivered_to_projects")
    r["F02_resources_exhausted_time"] = dig(fm, "run", "resources_exhausted_time")
    ts = load_json(os.path.join(folder, "measures", "team_summary.json")) or {}
    r["C05_team_overlap_index_end"] = dig(ts, "team_knowledge", "team_knowledge_overlap_index")
    for code, n in (dig(ts, "communication_counts_by_type") or {}).items():
        r["comm_%s" % code] = n
    try:
        with open(os.path.join(folder, "measures", "agent_summary.csv"), newline="") as fh:
            for row in csv.DictReader(fh):
                for k, v in row.items():
                    if k.startswith("time_"):
                        r["F04_%s_%s" % (row.get("role") or row.get("agent"), k)] = v
    except OSError:
        pass
    ev = os.path.join(folder, "logs", "events.csv")
    if os.path.exists(ev):
        r.update(scan_events(ev, early))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default="construct_features.csv")
    ap.add_argument("--early", type=float, default=1000.0, help="early-window cutoff in sim seconds")
    a = ap.parse_args()
    rows = []
    for folder in sorted(set(find_sessions(a.root))):
        try:
            rows.append(session_row(folder, a.early))
            print("ok   ", folder, file=sys.stderr)
        except Exception as exc:  # keep going; report
            print("FAIL ", folder, repr(exc), file=sys.stderr)
            rows.append({"session_folder": folder, "error": repr(exc)})
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("wrote %d sessions x %d columns to %s" % (len(rows), len(cols), a.out), file=sys.stderr)


if __name__ == "__main__":
    main()

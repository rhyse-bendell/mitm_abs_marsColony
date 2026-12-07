# File: modules/agent.py

"""Agent cognition/execution bridge for the MITM Mars Colony simulator.

This module owns bounded teammate behavior. Each agent maintains private DIK
(Data->Information->Knowledge), local goals/plans, movement and transport state,
communication state, and construction/validation commitments. Planners (RuleBrain
or LLM backends) are advisory: they propose actions, while simulator checks remain
authoritative for legality and world truth.

For nontechnical readers: focus on Agent.__init__ for state ownership, the planner
request/translation methods for decision flow, and construction/validation helpers
for closure and repair dynamics. See Documentation/mitm_documentation.md and
Documentation/action_system.md for full model context.
"""


import hashlib
import math
import random
import json
import threading
import time
import uuid
from dataclasses import dataclass

try:
    import matplotlib.patches as patches
except ImportError:
    patches = None

from modules.knowledge import Data, Information, Knowledge, OrderedSet
from modules.action_schema import (
    BrainDecision,
    CommunicationIntent,
    ExecutableActionType,
    InternalEventType,
    LEGACY_COMMUNICATION_TYPE_MAP,
    decision_action_args,
    parse_cart_load,
    validate_brain_decision,
)
from modules.brain_contract import (
    AgentBrainRequest,
    AgentBrainResponse,
    AgentDIKIntegrationRequest,
    validate_agent_brain_response,
)
from modules.action_catalog import planner_expected_action_ids
from modules.goal_manager import GoalManager
from modules.goal_state import GOAL_SOURCES, GOAL_STATUSES
from modules.plan_state import PlanRecord
from modules.task_model import normalize_rule_token
from modules.request_ledger import ReceivedRequestLedger

DIK_LOG = []

ROLE_COLORS = {
    "Architect": "red",
    "Engineer": "blue",
    "Botanist": "green"
}

COMMUNICATION_RADIUS = 20  # how close agents must be to talk

# Communication types (based on your codebook)
MESSAGE_TYPES = {
    "TDP": "Team Data Provision",
    "TIP": "Team Information Provision",
    "TKP": "Team Knowledge Provision",
    "TGTO": "Team Goal/Task Objective",
    "TKRQ": "Team Knowledge Request",
    "TCR": "Team Correction or Repair"
}


def _observed_status(project):
    """Project status as agents may know it: the hidden build-correctness flag is not part of it (see
    ConstructionManager.observable_status)."""
    from modules.construction import ConstructionManager

    return ConstructionManager.observable_status(project)


@dataclass
class PlannerCadenceConfig:
    """Planner cadence and degraded-mode controls for one agent.

    These values govern when advisory planner calls are attempted, when fallbacks
    are used, and how the agent behaves after repeated backend failures.
    """
    planner_enabled: bool = True
    planner_interval_steps: int = 4
    planner_interval_time: float = 3.0
    planner_trigger_mask: set[str] | None = None
    planner_timeout_seconds: float = 1.5
    planner_fallback_backend: str = "rule_brain"
    planner_max_retries: int = 0
    explanation_mode: str = "never"
    explanation_every_n_calls: int = 5
    explanation_probability: float = 0.1
    degraded_consecutive_failures_threshold: int = 3
    degraded_cooldown_seconds: float = 12.0
    degraded_step_interval_multiplier: float = 2.0
    high_latency_local_llm_mode: bool = False
    unrestricted_local_qwen_mode: bool = False
    high_latency_stale_result_grace_s: float = 0.0
    sticky_backend_demotion_enabled: bool = False
    planner_blocks_sim_time: bool | None = None
    planner_request_policy: str = "cadence_with_dik_integration"
    split_mode_planning_interval_steps: int = 60
    split_mode_dik_integration_cooldown_steps: int = 12
    split_mode_dik_batch_threshold: int = 2

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload or {})
        mask = payload.get("planner_trigger_mask")
        if isinstance(mask, str):
            mask = {m.strip() for m in mask.split("|") if m.strip()}
        elif isinstance(mask, (list, tuple, set)):
            mask = {str(m) for m in mask if str(m).strip()}
        else:
            mask = None
        return cls(
            planner_enabled=bool(payload.get("planner_enabled", True)),
            planner_interval_steps=max(1, int(payload.get("planner_interval_steps", 4))),
            planner_interval_time=max(0.0, float(payload.get("planner_interval_time", 3.0))),
            planner_trigger_mask=mask,
            planner_timeout_seconds=max(0.1, float(payload.get("planner_timeout_seconds", 1.5))),
            planner_fallback_backend=str(payload.get("planner_fallback_backend", "rule_brain")),
            planner_max_retries=max(0, int(payload.get("planner_max_retries", 0))),
            explanation_mode=str(payload.get("explanation_mode", "never")).lower(),
            explanation_every_n_calls=max(1, int(payload.get("explanation_every_n_calls", 5))),
            explanation_probability=max(0.0, min(1.0, float(payload.get("explanation_probability", 0.1)))),
            degraded_consecutive_failures_threshold=max(1, int(payload.get("degraded_consecutive_failures_threshold", 3))),
            degraded_cooldown_seconds=max(0.0, float(payload.get("degraded_cooldown_seconds", 12.0))),
            degraded_step_interval_multiplier=max(1.0, float(payload.get("degraded_step_interval_multiplier", 2.0))),
            high_latency_local_llm_mode=bool(payload.get("high_latency_local_llm_mode", False)),
            unrestricted_local_qwen_mode=bool(payload.get("unrestricted_local_qwen_mode", False)),
            high_latency_stale_result_grace_s=max(0.0, float(payload.get("high_latency_stale_result_grace_s", 0.0))),
            sticky_backend_demotion_enabled=bool(
                payload.get(
                    "sticky_backend_demotion_enabled",
                    payload.get("allow_persistent_backend_demotion", False),
                )
            ),
            planner_blocks_sim_time=(
                bool(payload.get("planner_blocks_sim_time"))
                if payload.get("planner_blocks_sim_time") is not None
                else None
            ),
            planner_request_policy=str(payload.get("planner_request_policy", "cadence_with_dik_integration") or "cadence_with_dik_integration").lower(),
            split_mode_planning_interval_steps=max(1, int(payload.get("planning_interval_steps", payload.get("split_mode_planning_interval_steps", 60)) or 60)),
            split_mode_dik_integration_cooldown_steps=max(1, int(payload.get("dik_integration_cooldown_steps", payload.get("split_mode_dik_integration_cooldown_steps", 12)) or 12)),
            split_mode_dik_batch_threshold=max(1, int(payload.get("dik_integration_batch_threshold", payload.get("split_mode_dik_batch_threshold", 2)) or 2)),
        )


class Agent:
    """Bounded teammate that turns planner suggestions into simulator actions.

    The agent owns local state (DIK, goals, plans, transport commitments, and
    closure/repair loops) but does not own world truth. Execution legality is
    always checked against environment and construction managers.
    """
    def __init__(self, name, role, position=(0.0, 0.0), orientation=0.0, speed=1.0, planner_config=None, agent_id=None, display_name=None, agent_label=None, template_id=None, brain_config=None, communication_params=None, initial_goal_seeds=None):
        self.name = name
        self.role = role
        self.agent_id = agent_id or name
        self.display_name = display_name or name
        self.agent_label = agent_label
        self.template_id = template_id
        self.brain_config = dict(brain_config or {})
        self.communication_params = dict(communication_params or {})
        self.initial_goal_seeds = list(initial_goal_seeds or [])
        self.position = position
        self.orientation = orientation
        self.speed = speed
        self.active_actions = []  # List of {"type": ..., "duration": ..., "progress": ...}

        # Physiological state
        self.heart_rate = 70
        self.gsr = 0.01
        self.temperature = 98.6
        self.co2_output = 0.04

        # Taskwork-related state
        self.inventory = []
        self.activity_log = []
        self.goal_stack = []  # Legacy compatibility mirror of active/queued goals
        self.goal_registry = {}
        self.goal_order = []
        self.goal = None  # Synchronized with highest-priority active goal
        self.goal_status_history = []
        self.goal_transition_counter = 0
        self.goal_manager = GoalManager(self)
        self.target = None
        self.spawn_position = tuple(position)
        self.has_shared = False
        self.detour_target = None

        # Cognitive state
        self.data_memory = set()
        self.information_memory = set()
        self.knowledge_memory = set()
        self.known_gaps = set()
        self.communication_log = []
        self._last_received_dik_changed = False
        self.memory_seen_packets = set()
        self.source_inspection_state = {}
        self.source_exhaustion_state = {}
        self.source_memory_state = {}
        self.source_filter_event_state = {}
        self.inspect_stall_counts = {}
        self.current_inspect_target_id = None
        self.inspect_session = {
            "source_id": None,
            "target": None,
            "state": "idle",
            "started_at": None,
            "last_updated_at": None,
            "restarts": 0,
        }
        self.inspect_pursuit = {
            "action_type": None,
            "source_id": None,
            "slot_id": None,
            "target_position": None,
            "started_at": None,
            "expires_at": None,
            "blocked_attempts": 0,
            "no_progress_ticks": 0,
            "last_distance_to_target": None,
        }
        self.inspect_pursuit_lease_seconds = 10.0
        self.inspect_pursuit_no_progress_limit = 6
        self.inspect_pursuit_blocked_attempt_limit = 8
        self.source_access_state = {
            "source_id": None,
            "slot_id": None,
            "slot_position": None,
            "target_kind": None,
            "blocked_attempts": 0,
        }
        self.blocked_source_slot_state = {}
        self.blocked_zone_recovery = {
            "active_source_id": None,
            "active_slot_id": None,
            "active_target": None,
            "consecutive_failures": 0,
            "threshold": 3,
            "slot_cooldown_s": 10.0,
        }
        self.post_inspect_handoff = {
            "pending": False,
            "source_id": None,
            "dik_changed": False,
            "readiness_changed": False,
            "blockers": [],
            "blocker_category": None,
            "outcome": None,
            "expires_at": 0.0,
        }
        self.status_last_action = ""
        self.construction_validation_state = {"mismatch_last_ts": {}, "repair_last_ts": {}}
        self.project_closure_state = {
            "active": False,
            "project_id": None,
            "commit_until": 0.0,
            "attempt_count": 0,
            "blocked_count": 0,
            "repair_mode": False,
            "repair_blocker_signature": None,
            "repair_unchanged_count": 0,
            "repair_missing_rule_ids": [],
            "repair_retry_state": {},
            "source_pointer": {},
            "source_pointer_exhaustion": {},
            "last_blocker_relevant_refresh": {},
            "support_focus_state": {"last_signature": None, "unchanged_count": 0, "exhausted": False},
        }
        self.last_construction_state_check_time = 0.0
        self.last_observed_construction_signature = None

        # Team dynamics
        self.shared_knowledge = set()
        self.emotion_state = "neutral"
        self.current_action = None

        # Mental Model
        self.mental_model = {
            "data": OrderedSet(),
            "information": OrderedSet(),
            "knowledge": Knowledge()
        }

        # Theory of Mind (ToM) about teammates
        self.theory_of_mind = {}  # {agent_name: {"goals": [], "knowledge": set(), "last_seen": time}}
        self.request_ledger = ReceivedRequestLedger()  # teammates' information needs (persistent lifecycle record); NOT this agent's own known_gaps

        # ---------------------------------------------------------------------------
        # MECHA CORE STATE: embodied/cognitive-action state owned by the agent suit
        # ---------------------------------------------------------------------------
        # Brain-backed decision routing state
        self.current_plan = None
        self.plan_counter = 0
        self.plan_expiry_s = 12.0
        self.plan_review_interval_s = 3.0
        self.last_phase_name = None
        self.last_info_count = 0
        self.last_knowledge_count = 0
        self.last_build_readiness = 0
        self.last_team_update_count = 0
        self.last_replan_time = None
        self.last_phase_stage = "early"
        self.last_build_blockers = []
        self.inventory_resources = {"bricks": 0}
        self.transport_state = {
            "stage": "idle",
            "carrying": {"resource_type": None, "quantity": 0},
            "pickup_source_id": None,
            "bound_project_id": None,
        }
        self.history_compaction = {
            "recent_history_summary": "",
            "plan_evolution": [],
            "compaction_count": 0,
        }
        self.planner_cadence = PlannerCadenceConfig.from_dict(planner_config)
        self.sim_step_count = 0
        self.last_planner_step = -1
        self.last_planner_time = -1.0
        self.planner_call_count = 0
        self.loop_counters = {"action_signature": None, "action_repeats": 0, "plan_signature": None, "plan_repeats": 0, "target_failures": {}}
        self.selection_loop_guard = {"last_action": None, "consecutive_count": 0}
        # ---------------------------------------------------------------------------
        # PILOT-SPECIFIC STATE TO EXTRACT: Procedural Baseline / legacy RuleBrain
        # ---------------------------------------------------------------------------
        # TODO(architecture): This is Procedural Baseline Pilot controller state, retained temporarily on Agent for compatibility.
        # Move into ProceduralBaselineControllerState and access through PilotAdapter.
        self.control_state = {
            "mode": "BOOTSTRAP",
            "previous_mode": None,
            "mode_entered_step": 0,
            "mode_dwell_steps": 0,
            "last_transition_reason": "agent_initialized",
            "last_transition_features": {},
            "mode_history": [{"step": 0, "mode": "BOOTSTRAP", "reason": "agent_initialized"}],
            "transition_history": [],
            "recovery_active": False,
            "last_policy_snapshot": {},
        }
        # TODO(architecture): This is Procedural Baseline Pilot controller state, retained temporarily on Agent for compatibility.
        # Move into ProceduralBaselineControllerState and access through PilotAdapter.
        # Durable fallback method/step state (simulator authoritative; bounded history).
        self.active_method_id = None
        self.active_method_instance = None
        self.active_method_step = None
        self.method_started_tick = None
        self.step_started_tick = None
        self.step_retry_count = 0
        self.recent_step_outcomes = []
        self.method_history = []
        self.method_transition_history = []
        self.abandoned_methods = []
        self.method_cooldowns = {}
        self.source_cooldowns = {}
        self.source_exhaustion = {}
        self.last_method_switch_reason = None
        self._planner_request_seq = 0
        self.planner_state = {
            "status": "idle",
            "request_id": None,
            "request_tick": None,
            "requested_at": None,
            "requested_wallclock_at": None,
            "completed_at": None,
            "error": None,
            "last_latency_s": None,
            "last_result": None,
            "last_result_request_id": None,
            "degraded_mode": False,
            "cooldown_until": 0.0,
            "consecutive_failures": 0,
            "total_started": 0,
            "total_completed": 0,
            "total_timed_out": 0,
            "total_failed": 0,
            "total_skipped_inflight": 0,
            "consecutive_inflight_skips": 0,
            "total_skipped_cooldown": 0,
            "total_stale_discarded": 0,
            "stale_plan_reuse_count": 0,
            "ui_safe_fallback_count": 0,
            "degraded_mode_episodes": 0,
            "consecutive_failure_sum": 0,
            "consecutive_failure_samples": 0,
            "requests_completed_with_llm": 0,
            "requests_completed_with_fallback": 0,
            "deterministic_rulebrain_decision_count": 0,
            "llm_success_count": 0,
            "llm_timeout_count": 0,
            "llm_invalid_count": 0,
            "llm_transport_error_count": 0,
            "fallback_generated_count": 0,
            "fallback_adopted_count": 0,
            "fallback_rejected_count": 0,
            "productive_fallback_action_count": 0,
            "idle_fallback_action_count": 0,
            "fallback_only_ticks": 0,
            "startup_target_resolution_failures": 0,
            "startup_movement_blockers": 0,
            "startup_plan_invalidations": 0,
            "blocking_sim_barrier": False,
            "barrier_reason": None,
        }
        self._planner_future = None
        self._planner_future_lock = threading.Lock()
        self._timed_out_request_ids = set()
        self.dik_integration_state = {
            "status": "idle",
            "request_id": None,
            "trigger_reason": None,
            "request_payload": None,
            "last_completed_step": -1,
            "total_started": 0,
            "total_completed": 0,
            "total_rejected": 0,
            "last_result": None,
            "accepted_updates": {"information": [], "knowledge": [], "rules": []},
            "recent_candidates": {"information": [], "knowledge": [], "rules": []},
            "last_sent_held_count": 0,
            "last_sent_comm_count": 0,
            "last_sent_artifact_count": 0,
        }
        self._dik_future = None
        self._dik_future_lock = threading.Lock()
        self.startup_state = {
            "initial_goal_selected": False,
            "initial_plan_selected": False,
            "first_productive_action_started": False,
            "first_movement_started": False,
            "left_spawn": False,
            "initial_goal_time": None,
            "initial_plan_time": None,
            "first_productive_action_time": None,
            "first_movement_time": None,
            "left_spawn_time": None,
        }
        # ---------------------------------------------------------------------------
        # PROCEDURAL BASELINE SCAFFOLD TO EXTRACT: legacy RuleBrain support
        # ---------------------------------------------------------------------------
        # TODO(architecture): This is Procedural Baseline scaffold behavior, not general Agent Mecha execution.
        self.fallback_bootstrap = {
            "active": False,
            "required_sources": [],
            "stage": "shared",
            "activation_reason": None,
            "activated_at": None,
            "completed_at": None,
            "runtime_fallback_triggers": 0,
            "last_forced_action": None,
        }
        self.navigation = {
            "path_mode": str((planner_config or {}).get("path_mode", "grid_astar") or "grid_astar"),
            "ignore_agent_collision": bool((planner_config or {}).get("ignore_agent_collision", True)),
            "active_path": [],
            "path_target": None,
            "path_index": 0,
            "retry_count": 0,
            "last_blocker_category": None,
            "last_position": tuple(position),
            "last_target": None,
            "last_arrival_position": tuple(position),
        }


        # Experiment-facing trait defaults
        self.communication_propensity = 0.5
        self.goal_alignment = 0.5
        self.help_tendency = 0.5
        self.build_speed = 0.5
        # First-pass experimental constituents (resolved per agent by modules/experimental_profile.py; neutral defaults here).
        self.dik_push_propensity = 0.5
        self.dik_request_propensity = 0.5
        self.coordination_propensity = 0.5
        self.backup_propensity = 0.5
        self.memory_reliability = 1.0  # retention only; 1.0 = no ordinary decay
        self.experimental_profile = {}
        self.dik_ledger = {}  # element id -> acquisition / reinforcement / forgetting bookkeeping (data + information)
        self._memory_rng_cache = None
        # DIK errors (modules/dik_error.py): run-level rates, all 0 by default. dik_belief_variants holds ONLY the held elements this
        # agent holds a wrong version of (element id or normalized rule id -> variant); dik_belief_contested the held elements whose
        # version it has reason to doubt and is re-verifying. Both stay empty while every rate is 0.
        from modules.dik_error import disabled_condition

        self.dik_error_condition = disabled_condition()
        self.dik_belief_variants = {}
        self.dik_belief_contested = {}
        self.dik_error_metrics = {}
        self._dik_error_rng_cache = None
        self._last_belief_check_time = 0.0
        self._validation_feedback_seen = {}
        self._belief_verified_at = {}
        self.last_memory_update_time = 0.0
        self.outstanding_dik_requests = {}  # requested element id -> request time (for request-success bookkeeping)
        self.received_dik_from = {}  # teammate name -> count of DIK elements they provided to this agent
        self.experimental_metrics = {
            "provision_attempts": 0, "provision_successes": 0, "unsolicited_provision_attempts": 0,
            "request_attempts": 0, "request_successes": 0,
            "externalization_episodes": 0, "team_plan_proposals": 0, "knowledge_externalizations": 0, "externalized_dik_elements": 0, "uncertainties_externalized": 0, "shared_artifact_contributions": 0,
            "dik_acquired": 0, "dik_forgotten": 0, "dik_reacquired": 0,
            "taskwork_actions": 0, "taskwork_completed": 0, "taskwork_seconds": 0.0, "backup_actions": 0, "shared_infrastructure_actions": 0,
            "taskwork_by_kind": {},
            "duration_seconds_by_action": {}, "duration_count_by_action": {},
            "externalization_noop_duplicates": 0,
            "validation_attempts": 0, "validation_failures": 0, "revalidations": 0,
            "repair_selections": 0, "repair_decision_episodes": 0, "repair_applications": 0, "repair_successes": 0, "repair_blocked": 0,
        }
        self.event_tallies = {}
        self._derived_gap_tokens = set()  # known_gaps entries recognized from the agent's own task-method requirements
        self.rule_accuracy = 0.5

        self.construct_values = {}
        self.mechanism_profile = {}
        self.hook_effects = {}

        self.last_dik_change_time = -1.0
        self.executed_derivations = set()
        self.derivation_events = []
        self.derivation_attempt_counts = {}
        self._construction_attempted_projects = set()
        self.support_goal_activation_state = {}
        self.support_goal_nonexec_counts = {}
        self.recent_action_outcomes = []
        self.action_failure_counts = {}
        self._rng = random  # replaced by a per-agent random.Random when the run is seeded
        self.run_seed = None
        self.support_goal_update_interval_s = 4.0
        self.last_support_goal_update_time = -999.0
        self.rulebrain_recalc_interval_s = 1.6
        self.next_rulebrain_recalc_time = -1.0
        self.active_intent = {
            "intent_id": None,
            "target": None,
            "started_at": 0.0,
            "min_commit_until": 0.0,
            "success_condition": None,
            "abort_conditions": [],
            "blocker_count": 0,
            "last_meaningful_progress_time": 0.0,
            "category": None,
        }
        self.post_acquisition_stabilization_until = 0.0
        self.communication_state = {
            "last_exchange_tick": -1,
            "no_effect_streak": 0,
            "last_signature": None,
            "last_meaningful_exchange_time": -1.0,
            "last_meaningful_exchange_with": None,
            "last_exchange_effects": {},
            "last_received_epistemic_time": -1.0,
            "last_received_epistemic_types": [],
            "preferred_recipient": None,
            "closure_recheck_pending": {},
        }
        self.team_plan_state = {
            "last_adopted_plan_id": None,
            "last_adopted_plan_event_time": 0.0,
            "last_adopted_at": 0.0,
            "last_assignment_signature": None,
            "last_assignment_ack_signature": None,
            "last_response_signature_by_plan": {},
            "adoption_reasons": {},
            "team_plan_commit_until": 0.0,
            "team_plan_assignment_commit_until": 0.0,
            "assignment": None,
            "assignment_target": None,
            "pending_outbound_plan_responses": [],
            "pending_outbound_messages": [],
            "commitment_expired_emitted": False,
            "known_plans": {},  # plan_id -> {summary as READ/RECEIVED, read_at, via}: the only plan content a Pilot may be shown
        }
        self.pilot_episode = None  # the open Pilot decision episode (one chosen intent, however many ticks it takes)
        self.pilot_episode_stats = {"selections": 0, "episodes": 0, "continued": 0, "completed": 0, "blocked": 0, "invalidated": 0, "ticks": 0}
        self.artifact_consult_memory = {}  # artifact_id -> what was read (version signature, context, DIK gained)
        self.artifact_consult_sig_memory = {}  # content signature -> context when it was last read (a re-posted identical plan is not new)
        self.artifact_coordination_state = {
            "last_consulted_artifact_id": None,
            "last_consulted_time": -1.0,
            "last_consulted_signature": None,
            "consecutive_same_artifact_consults": 0,
            "last_externalized_plan_signature": None,
            "last_externalized_time": -1.0,
            "last_context_signature": None,
            "repeated_suppressed_artifact_action_count": 0,
            "last_suppressed_artifact_id": None,
            "last_suppressed_time": -1.0,
            "last_non_artifact_progress_time": -1.0,
            "escape_hatch_pending": False,
        }
        self.progress_tracker = {
            "last_progress_time": -1.0,
            "last_progress_kind": None,
            "no_progress_streak": 0,
            "recent_events": [],
            "counts": {},
            "cooldowns": {},
            "forced_pivot": None,
            "forced_pivot_until": 0.0,
            "last_action_signature": None,
            "last_target_signature": None,
            "target_arrival_no_effect": {},
            "project_no_progress": {},
            "source_no_progress": {},
            "communication_no_effect": 0,
            "observe_no_effect": 0,
        }
        self.metacognitive_state = {
            "mode": "MONITOR",
            "focus_target": None,
            "mode_entered_at": 0.0,
            "mode_entered_tick": 0,
            "mode_dwell_ticks": 0,
            "mode_min_dwell_ticks": 3,
            "last_mode_change_reason": "init",
            "last_mode_override_reason": None,
            "stagnation_counters": {"epistemic": 0, "support": 0, "closure": 0, "wait": 0},
            "last_meaningful_epistemic_change_tick": 0,
            "last_meaningful_execution_change_tick": 0,
            "budgets": {"deliberation": 3, "support": 3, "closure": 2},
            "regulation_profile": "discussion_heavy",
            "execution_window_until": 0.0,
            "execution_window_origin": None,
            "execution_window_project_id": None,
            "deferred_projects": {},
            "last_readiness_unlock_tick": -1,
            "project_commitment": {
                "project_id": None,
                "focus_started_tick": 0,
                "phase": "epistemic_grounding",
                "last_progress_tick": 0,
                "role": "helper",
            },
            "project_progress_ticks": {},
        }
        self.execution_lock_state = {
            "execution_lock_active": False,
            "locked_project_id": None,
            "lock_started_tick": -1,
            "lock_reason": None,
            "lock_target_site_or_zone": None,
            "lock_progress_baseline": 0,
            "lock_last_progress_tick": -1,
            "lock_step_count": 0,
            "lock_interrupt_reason": None,
            "move_to_site_started": False,
        }
        self.task_model = None


    ACTION_FAILURE_EVENTS = frozenset({
        "construction_transport_blocked",
        "construction_validation_blocked",
        "construction_progress_blocked",
        "construction_repair_blocked",
        "action_translation_failed",
        "mecha_action_blocked",
        "pilot_reroute_blocked",
    })
    REPEATED_FAILURE_MILESTONES = (3, 10, 30, 100, 300)

    @staticmethod
    def _compact_id(value, limit=60):
        """Keep ids readable and bounded in event payloads (inferred-rule ids embed their full text)."""
        text = str(value)
        return text if len(text) <= limit else f"{text[:limit - 12]}…[len={len(text)}]"

    TALLIED_EVENTS = frozenset(
        {
            "team_plan_commitment_started", "team_plan_adopted_locally", "team_plan_agreed", "team_plan_assignment_accepted",
            "team_plan_assignment_applied", "team_plan_proposed", "artifact_consulted",
        }
    )

    # ---- DIK ledger, retention-only memory, process measures (first-pass experimental panel)
    def _memory_random(self):
        if self._memory_rng_cache is None:
            self._memory_rng_cache = random.Random(f"{self.run_seed}:{self.agent_id}:memory") if self.run_seed is not None else random.Random()
        return self._memory_rng_cache

    def _held_dik_objects(self):
        return {**{d.id: ("data", d) for d in self.mental_model["data"]}, **{i.id: ("information", i) for i in self.mental_model["information"]}}

    def _sync_dik_ledger(self, sim_state):
        """Record acquisitions/reacquisitions of data and information elements (cheap diff; no per-acquisition-site hooks)."""
        now = float(getattr(sim_state, "time", 0.0))
        held = self._held_dik_objects()
        for eid in sorted(held):
            kind, obj = held[eid]
            entry = self.dik_ledger.get(eid)
            if entry is None:
                mode = (getattr(obj, "acquired_by", {}) or {}).get(self.name, {})
                self.dik_ledger[eid] = {"kind": kind, "acquired_at": now, "last_reinforced_at": now, "mode": str(mode.get("mode", "unknown")), "source": str(mode.get("from", getattr(obj, "source_id", "")) or ""), "forgotten_at": None, "forgotten_count": 0, "reacquired_count": 0}
                self.experimental_metrics["dik_acquired"] += 1
                entry = self.dik_ledger[eid]
            elif entry["forgotten_at"] is not None:
                entry.update({"forgotten_at": None, "last_reinforced_at": now, "mode": "reacquired"})
                entry["reacquired_count"] += 1
                self.experimental_metrics["dik_reacquired"] += 1
                self._emit_event(sim_state, "dik_reacquired", {"element_id": eid, "kind": kind})
            if eid in self.outstanding_dik_requests and eid not in self.dik_belief_contested:
                asked_at = self.outstanding_dik_requests.pop(eid)
                self.experimental_metrics["request_successes"] += 1
                self._emit_event(sim_state, "dik_request_gap_resolved", {"element_id": eid, "kind": kind, "requested_at": asked_at, "mode": self.dik_ledger[eid].get("mode"), "source": self.dik_ledger[eid].get("source")})

    def _held_tokens(self):
        """Canonical data:/information:/rule: tokens this agent actually holds right now (own mental model only)."""
        tokens = {f"data:{d.id}" for d in self.mental_model["data"]} | {f"information:{i.id}" for i in self.mental_model["information"]}
        tokens |= {f"rule:{normalize_rule_token(r)}" for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        return tokens

    def _expire_received_requests(self, sim_state):
        for record in self.request_ledger.expire(float(getattr(sim_state, "time", 0.0))):
            self._emit_event(sim_state, "dik_request_closed", {"request_id": record["request_id"], "requester": record["requester"], "reason": "expired", "provided_ids": sorted(record["delivered"]), "unprovided_ids": sorted(self.request_ledger.outstanding_ids(record))})

    def response_opportunities(self, now=None):
        """Actionable received requests: requester, the requested elements this agent holds and has not provided, and those it lacks.
        Read-only; a Pilot may respond, defer or ignore."""
        held = self._held_tokens()
        rows = []
        for record in self.request_ledger.open_records():
            have, lack = self.request_ledger.actionable(record["requester"], held)
            rows.append({
                "request_id": record["request_id"], "requester": record["requester"], "can_provide": have, "cannot_provide": lack,
                "age_s": None if now is None else round(float(now) - record["requested_at"], 1), "status": self.request_ledger.status(record),
            })
        return rows

    def _reconcile_known_gaps(self, sim_state=None):
        """Drop recognized gaps for DIK elements this agent now genuinely holds.

        known_gaps tokens that name a DIK element (data:/information:/rule:/missing_expected_rule:) are resolved the moment
        the element is held, whatever the acquisition route (inspection, derivation, communication, artifact, reacquisition).
        Tokens that name a standing construction/repair dependency (e.g. missing_validation_rule_knowledge) and elements
        not held stay open. Nothing is granted: this only reads the agent's own mental model. Acquisition provenance stays
        in dik_ledger / acquired_by; each closure is logged as ``dik_gap_resolved`` with the ledger's acquisition mode.
        """
        if not self.known_gaps:
            return
        held = {f"data:{d.id}" for d in self.mental_model["data"]} | {f"information:{i.id}" for i in self.mental_model["information"]}
        held_rules = {f"rule:{normalize_rule_token(r)}" for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        resolved = []
        for token in sorted(str(g) for g in self.known_gaps):
            kind, _, ident = token.partition(":")
            if kind in {"data", "information"}:
                is_held = token in held
            elif kind in {"rule", "missing_expected_rule"}:
                is_held = f"rule:{normalize_rule_token(ident)}" in held_rules
            else:
                continue
            if is_held and (normalize_rule_token(ident) if kind in {"rule", "missing_expected_rule"} else ident) in self.dik_belief_contested:
                is_held = False  # a doubted element stays a gap until it is verified
            if is_held:
                resolved.append(token)
        for token in resolved:
            self.known_gaps.discard(token)
            self._derived_gap_tokens.discard(token)
        if resolved:
            self.experimental_metrics["gaps_resolved"] = int(self.experimental_metrics.get("gaps_resolved", 0)) + len(resolved)
            modes = {t: str((self.dik_ledger.get(t.partition(":")[2]) or {}).get("mode", "unknown")) for t in resolved}
            self._emit_event(sim_state, "dik_gap_resolved", {"gap_tokens": resolved, "acquisition_modes": modes})

    def _update_recognized_gaps(self, sim_state):
        """Recognize DIK gaps from the agent's OWN task-method requirements (no world truth, no peeking at teammates).

        A task method belonging to this agent's role names the information/data it needs. Elements it does not hold and
        that another role's brief owns cannot be inspected by this agent, so they are recognized gaps it can ask about
        (elements from its own brief or the team brief it simply inspects). Tokens use the existing known_gaps format and
        clear when the element is acquired.
        """
        if not getattr(self, "task_model", None):
            return
        phase = (getattr(sim_state, "environment", None) and sim_state.environment.get_current_phase() or {}).get("name", "default")
        elements = self.task_model.dik_elements
        role = str(self.role or "").lower()
        wanted = set()
        for status in self._task_method_status(phase):
            if role not in status.get("role_scope", []):
                continue  # only the methods that belong to THIS role define its own task requirements
            for kind in ("information", "data"):
                for eid in status["missing"][kind]:
                    element = elements.get(eid)
                    owner = str(getattr(element, "role_scope", "") or "").lower()
                    if element is not None and owner not in {"", "all", "team", role}:
                        wanted.add(f"{kind}:{eid}")
        for token in self._derived_gap_tokens - wanted:
            self.known_gaps.discard(token)
        new = wanted - self._derived_gap_tokens
        self.known_gaps.update(wanted)
        self._derived_gap_tokens = wanted
        if new:
            self._emit_event(sim_state, "dik_gap_recognized_from_method", {"gap_tokens": sorted(new)})

    def _update_memory(self, sim_state):
        """Seeded periodic forgetting of acquired data/information (retention reliability only).

        No false memories, corruption, interference or confidence. World truth and externalized artifacts are untouched,
        and a forgotten element can be legitimately reacquired (re-inspection, communication, artifact consult).
        """
        from modules.experimental_profile import load_experimental_profile_config

        cfg = load_experimental_profile_config()["memory"]
        now = float(getattr(sim_state, "time", 0.0))
        interval = float(cfg["update_interval_s"])
        if now - self.last_memory_update_time < interval:
            return
        self.last_memory_update_time = now
        self._update_dik_corruption(sim_state, now, interval)  # inert (no draws) while every DIK error rate is 0
        reliability = max(0.0, min(1.0, float(self.memory_reliability)))
        if reliability >= 1.0:
            return
        p_forget = min(1.0, (1.0 - reliability) * float(cfg["base_hazard_per_s"]) * interval)
        rng = self._memory_random()
        held = self._held_dik_objects()
        for eid in sorted(held):
            entry = self.dik_ledger.get(eid)
            if entry is None or entry["forgotten_at"] is not None or now - entry["last_reinforced_at"] < float(cfg["grace_s"]):
                continue
            if rng.random() >= p_forget:
                continue
            kind, obj = held[eid]
            self.mental_model[kind].discard(obj)
            self._drop_belief_state(eid)
            entry["forgotten_at"] = now
            entry["forgotten_count"] += 1
            self.experimental_metrics["dik_forgotten"] += 1
            self._reopen_sources_for_forgotten(eid)
            self._emit_event(sim_state, "dik_forgotten", {"element_id": eid, "kind": kind, "held_for_s": round(now - entry["acquired_at"], 1)})

    def _reopen_sources_for_forgotten(self, element_id):
        """A source whose content was (partly) forgotten can be inspected again; nothing else about the world changes."""
        tm = getattr(self, "task_model", None)
        env_map = getattr(getattr(self, "_env_ref", None), "source_packet_name_map", None)
        if not tm:
            return
        for row in getattr(tm, "source_contents", []) or []:
            if getattr(row, "element_id", None) != element_id:
                continue
            source_id = getattr(row, "source_id", None)
            packet = (env_map or {}).get(source_id, source_id)
            if packet in self.source_inspection_state:
                self.source_inspection_state[packet] = "unseen"
                mem = self.source_memory_state.get(packet)
                if isinstance(mem, dict):
                    mem["exhausted"] = False
                    mem["exhausted_for_acquisition"] = False
                exhaustion = self.source_exhaustion_state.get(packet)  # the refresh re-derives the flags above from this record
                if isinstance(exhaustion, dict):
                    exhaustion["exhausted"] = False
                    exhaustion["exhausted_for_acquisition"] = False
                    exhaustion["exhausted_content_signature"] = None

    # ---- DIK errors: wrong versions, the routes that create them, detection and repair (modules/dik_error.py) ----
    BELIEF_REVERIFY_AFTER_S = 120.0  # an element just verified is not doubted again for this long by a standing slot contradiction
    def _dik_errors_active(self):
        """True when a DIK error rate is non-zero for this run or this agent still holds/doubts a wrong version. While False none of the
        error machinery runs and nothing draws from the error stream, so the default run is unchanged."""
        return bool(self.dik_error_condition.get("enabled")) or bool(self.dik_belief_variants) or bool(self.dik_belief_contested)

    def _dik_error_random(self):
        if self._dik_error_rng_cache is None:
            self._dik_error_rng_cache = random.Random(f"{self.run_seed}:{self.agent_id}:dik_error") if self.run_seed is not None else random.Random()
        return self._dik_error_rng_cache

    def _dik_error_draw(self, key):
        rate = float(self.dik_error_condition.get(key, 0.0) or 0.0)
        return rate > 0.0 and self._dik_error_random().random() < rate

    def _dik_count(self, name, n=1):
        self.dik_error_metrics[name] = int(self.dik_error_metrics.get(name, 0)) + int(n)

    def _spec_slots(self):
        cache = getattr(self, "_spec_slot_cache", None)
        if cache is None:
            from pathlib import Path
            from modules.construction_spec import load_construction_specs

            task_id = getattr(getattr(self, "task_model", None), "task_id", None) or "mars_colony"
            cache = load_construction_specs(Path(__file__).resolve().parents[1] / "config" / "tasks" / str(task_id))
            self._spec_slot_cache = cache
        return cache

    def _held_element_kind(self, eid):
        if any(d.id == eid for d in self.mental_model["data"]):
            return "data"
        if any(i.id == eid for i in self.mental_model["information"]):
            return "information"
        if any(normalize_rule_token(r) == eid for r in self.mental_model["knowledge"].rules):
            return "rule"
        return None

    def _element_owner_role(self, eid):
        element = (getattr(getattr(self, "task_model", None), "dik_elements", {}) or {}).get(eid)
        return str(getattr(element, "role_scope", "") or "").lower()

    @staticmethod
    def _agent_role_by_name(sim_state, name):
        for other in getattr(sim_state, "agents", None) or []:
            if getattr(other, "name", None) == name:
                return str(getattr(other, "role", "") or "").lower()
        return ""

    def _log_dik_error(self, eid, variant, route, sim_state, *, via, source=None, kind=None, detail=None):
        from modules.dik_error import slots_stated_by

        self._dik_count(f"errors_{route}")
        payload = {"element_id": eid, "kind": kind or self._held_element_kind(eid), "route": route, "via": via, "from": source, "variant": int(variant),
                   "affects_slots": slots_stated_by(self._spec_slots(), eid)}
        payload.update(detail or {})
        self._emit_event(sim_state, "dik_error_introduced", payload)

    def _encode_dik_version(self, eid, delivered, sim_state, *, via, source=None, source_role=None, newly_acquired, transmission_error=False):
        """Encode one element arriving through ``via`` ('source' = a brief, 'artifact' = a team artifact, 'communication' = a message).

        ``delivered`` is the version that arrived (0 = correct). A new element can be encoded wrongly (misread / encoding error). For an
        element already held, a different version is a detected CONFLICT: the agent adopts the incoming version when it comes from an
        authoritative place (re-reading the element's own source, or a teammate whose role owns the element); otherwise it keeps its
        version, marks it contested and goes to verify it. Draws happen only for new or contested elements."""
        from modules.dik_error import new_wrong_variant

        delivered = int(delivered or 0)
        encoded, route = delivered, None
        if delivered:
            route = "transmission_error" if transmission_error else {"communication": "received_wrong_version", "artifact": "artifact_wrong_version"}.get(via, "source_misread")
        if newly_acquired or eid in self.dik_belief_contested:
            if self._dik_error_draw("encoding_error_rate" if via == "communication" else "source_misread_rate"):
                encoded = new_wrong_variant(self._dik_error_random(), delivered)
                route = "encoding_error" if via == "communication" else "source_misread"
        held = int(self.dik_belief_variants.get(eid, 0) or 0)
        detail = {"delivered_variant": delivered}
        if newly_acquired:
            if encoded:
                self.dik_belief_variants[eid] = encoded
                self._log_dik_error(eid, encoded, route, sim_state, via=via, source=source, detail=detail)
            else:
                self.dik_belief_variants.pop(eid, None)
            return
        if encoded == held:
            if eid in self.dik_belief_contested:
                self._resolve_belief_contest(eid, sim_state, outcome="corroborated", via=via, source=source)
            return
        owner = self._element_owner_role(eid)
        authoritative = via == "source" or bool(source_role and owner and source_role == owner)
        if not authoritative and eid in self.dik_belief_contested:
            return  # already doubted and being verified; a further non-authoritative disagreement adds nothing new
        self._dik_count("conflicts_detected")
        self._emit_event(sim_state, "dik_belief_conflict_detected", {"element_id": eid, "kind": self._held_element_kind(eid), "via": via, "from": source,
                                                                     "held_variant": held, "incoming_variant": encoded, "held_correct": not held, "incoming_correct": not encoded})
        if not authoritative:
            self._contest_belief(eid, "conflicting_version_received", sim_state, detail={"via": via, "from": source})
            return
        if encoded:
            self._log_dik_error(eid, encoded, route, sim_state, via=via, source=source, detail=detail)
        self._revise_belief(eid, held, encoded, sim_state, via=via, source=source)

    def _revise_belief(self, eid, previous, new, sim_state, *, via, source=None):
        if new:
            self.dik_belief_variants[eid] = int(new)
        else:
            self.dik_belief_variants.pop(eid, None)
        outcome = "repaired" if previous and not new else ("corrupted" if new and not previous else "changed_wrong_version")
        self._dik_count(f"revisions_{outcome}")
        self._emit_event(sim_state, "dik_belief_revised", {"element_id": eid, "kind": self._held_element_kind(eid), "via": via, "from": source,
                                                           "previous_variant": int(previous or 0), "new_variant": int(new or 0), "outcome": outcome})
        self.last_dik_change_time = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)) or 0.0)
        if eid in self.dik_belief_contested:
            self._resolve_belief_contest(eid, sim_state, outcome="revised", via=via, source=source)

    def _belief_gap_token(self, eid):
        kind = self._held_element_kind(eid)
        return f"{kind}:{eid}" if kind else None

    def _contest_belief(self, eid, reason, sim_state, detail=None):
        """Doubt a held element: re-open its source for re-reading and treat it as a gap the agent can ask about. Nothing is changed in
        the belief itself until a re-read or an authoritative teammate's version arrives."""
        if eid in self.dik_belief_contested or self._held_element_kind(eid) is None:
            return
        now = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)) or 0.0)
        verified_at = self._belief_verified_at.get(eid)
        if reason != "conflicting_version_received" and verified_at is not None and now - verified_at < self.BELIEF_REVERIFY_AFTER_S:
            return  # just checked this one; a standing contradiction points at the slot's other, unverified elements
        self.dik_belief_contested[eid] = {"since": now, "reason": reason}
        self._dik_count(f"contested_{reason}")
        self._emit_event(sim_state, "dik_belief_contested", {"element_id": eid, "kind": self._held_element_kind(eid), "reason": reason,
                                                             "held_correct": not self.dik_belief_variants.get(eid), **dict(detail or {})})
        route = self._belief_verification_route(eid)
        self.dik_belief_contested[eid]["route"] = route
        if route == "reread":
            self._reopen_sources_for_forgotten(eid)  # the source becomes informative to re-inspect again
        # "rederive" is checked every memory interval (_reverify_by_derivation)
        token = self._belief_gap_token(eid)
        if token:
            self.known_gaps.add(token)  # a recognized gap the Pilot can act on (re-inspect or request; requests are routed by role ownership)

    def _belief_verification_route(self, eid):
        """How this agent can check a doubted element itself: re-read a source it may inspect, re-derive it from inputs it holds, or
        else ask a teammate (the request is routed by role ownership)."""
        tm = getattr(self, "task_model", None)
        env = getattr(self, "_env_ref", None)
        env_map = getattr(env, "source_packet_name_map", None) or {}
        for row in getattr(tm, "source_contents", []) or []:
            if getattr(row, "element_id", None) == eid and env is not None:
                packet = env_map.get(row.source_id, row.source_id)
                if not self.source_access_blocker(packet, env):
                    return "reread"
        if self._derivation_inputs_for(eid) is not None:
            return "rederive"
        return "ask"

    def _derivation_inputs_for(self, eid):
        tm = getattr(self, "task_model", None)
        for derivation in (getattr(tm, "derivations", {}) or {}).values():
            if getattr(derivation, "output_element_id", None) == eid and getattr(derivation, "enabled", True):
                return list(derivation.required_inputs)
        for rule, inputs in (self.mental_model["knowledge"].built_from or {}).items():
            if normalize_rule_token(rule) == eid and inputs and not str(rule).startswith(("K_", "R_")):
                return list(inputs)  # legacy tag-inferred rule: its own recorded inputs
        return None

    def _reverify_by_derivation(self, sim_state):
        """A doubted derived element whose inputs are all held and none held wrongly or doubted is re-derived correctly; with a wrong
        input it is re-derived wrongly again (and stays doubted until that input is fixed)."""
        data_ids, info_ids, rule_ids = self._held_dik_ids()
        held = set(data_ids) | set(info_ids) | set(rule_ids)
        for eid in sorted(self.dik_belief_contested):
            if self.dik_belief_contested[eid].get("route") != "rederive":
                continue
            inputs = [normalize_rule_token(i) if str(i).startswith(("K_", "R_", "rule:")) else str(i) for i in (self._derivation_inputs_for(eid) or [])]
            if not inputs or not set(inputs) <= held or any(i in self.dik_belief_contested for i in inputs):
                continue
            wrong = sorted(i for i in inputs if self.dik_belief_variants.get(i))
            new = int(self.dik_belief_variants[wrong[0]]) if wrong else 0
            previous = int(self.dik_belief_variants.get(eid, 0) or 0)
            if new == previous:
                self._resolve_belief_contest(eid, sim_state, outcome="corroborated", via="rederivation", source=self.name)
            else:
                self._revise_belief(eid, previous, new, sim_state, via="rederivation", source=self.name)

    def _resolve_belief_contest(self, eid, sim_state, *, outcome, via=None, source=None):
        record = self.dik_belief_contested.pop(eid, None)
        if record is None:
            return
        self._belief_verified_at[eid] = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)) or 0.0)
        token = self._belief_gap_token(eid)
        if token:
            self.known_gaps.discard(token)
        now = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)) or 0.0)
        self._dik_count(f"contests_{outcome}")
        self._emit_event(sim_state, "dik_belief_contest_resolved", {"element_id": eid, "outcome": outcome, "via": via, "from": source, "reason": record["reason"],
                                                                    "open_s": round(now - float(record["since"]), 1), "held_correct": not self.dik_belief_variants.get(eid)})

    def _drop_belief_state(self, eid):
        """A forgotten element takes its version and any doubt about it with it (a later re-acquisition is encoded afresh)."""
        self.dik_belief_variants.pop(eid, None)
        if self.dik_belief_contested.pop(eid, None) is not None:
            for kind in ("data", "information", "rule"):
                self.known_gaps.discard(f"{kind}:{eid}")

    def _inherit_wrong_inputs(self, output_id, input_ids, sim_state, *, via="derivation"):
        """An element derived from an input the agent holds wrongly is itself wrong (faulty inference from a wrong premise)."""
        if not self.dik_belief_variants:
            return
        wrong = sorted({normalize_rule_token(i) if str(i).startswith(("K_", "R_", "rule:")) else str(i) for i in (input_ids or [])} & set(self.dik_belief_variants))
        if not wrong:
            return
        oid = normalize_rule_token(output_id) if str(output_id).startswith(("K_", "R_", "rule:")) else str(output_id)
        variant = int(self.dik_belief_variants[wrong[0]])
        self.dik_belief_variants[oid] = variant
        self._log_dik_error(oid, variant, "derived_from_wrong_input", sim_state, via=via, source=self.name, detail={"wrong_inputs": wrong})

    def _stamp_transmitted_versions(self, msg, sim_state):
        """The versions a DIK message (TDP/TIP/TKP) actually delivers: the sender's own version of each element, or, with the
        transmission error rate, a wrong version of one it holds correctly. Returns the message unchanged when nothing is wrong."""
        from modules.dik_error import new_wrong_variant

        mtype = LEGACY_COMMUNICATION_TYPE_MAP.get(msg.get("type"), msg.get("type"))
        if mtype not in {"TDP", "TIP", "TKP"}:
            return msg
        ids = [normalize_rule_token(c) for c in msg.get("content") or []] if mtype == "TKP" else [getattr(c, "id", None) for c in msg.get("content") or []]
        variants, errors = {}, []
        for eid in ids:
            if eid is None:
                continue
            v = int(self.dik_belief_variants.get(eid, 0) or 0)
            if not v and self._dik_error_draw("transmission_error_rate"):
                v = new_wrong_variant(self._dik_error_random(), 0)
                errors.append(eid)
            if v:
                variants[eid] = v
        if not variants:
            return msg
        out = {**msg, "variants": variants}
        if errors:
            out["transmission_errors"] = errors
        return out

    def _stamp_artifact_versions(self, artifact, element_ids, sim_state):
        """Externalizing writes the author's own version on the artifact; with the transmission error rate the author writes a wrong
        version of one it holds correctly."""
        from modules.dik_error import new_wrong_variant

        if artifact is None or not self._dik_errors_active():
            return
        stamped = dict(getattr(artifact, "carried_variants", None) or {})
        for eid in element_ids or []:
            eid = str(eid)
            v = int(self.dik_belief_variants.get(eid, 0) or 0)
            if not v and self._dik_error_draw("transmission_error_rate"):
                v = new_wrong_variant(self._dik_error_random(), 0)
                self._log_dik_error(eid, v, "transmission_error", sim_state, via="artifact_write", source=self.name, detail={"artifact_id": getattr(artifact, "artifact_id", None)})
            if v:
                stamped[eid] = v
            else:
                stamped.pop(eid, None)
        artifact.carried_variants = stamped

    def _update_dik_corruption(self, sim_state, now, interval):
        """Seeded corruption of correctly held elements while they sit in memory, then the periodic detection checks."""
        from modules.dik_error import new_wrong_variant, per_interval_probability

        if not self._dik_errors_active():
            return
        p = per_interval_probability(self.dik_error_condition.get("memory_corruption_rate_per_min", 0.0), interval)
        if p > 0.0:
            rng = self._dik_error_random()
            data_ids, info_ids, rule_ids = self._held_dik_ids()
            for eid in sorted(set(data_ids) | set(info_ids) | set(rule_ids)):
                if self.dik_belief_variants.get(eid):
                    continue
                if rng.random() < p:
                    variant = new_wrong_variant(rng, 0)
                    self.dik_belief_variants[eid] = variant
                    self._log_dik_error(eid, variant, "memory_corruption", sim_state, via="memory")
        self._check_belief_consistency(sim_state)
        if self.dik_belief_contested:
            self._reverify_by_derivation(sim_state)

    def _check_belief_consistency(self, sim_state):
        """Two ways an agent can notice that a belief may be wrong, from what it can itself see:
        (a) its own beliefs about one specification slot leave no option standing (they contradict each other);
        (b) a teammate's validation observation of a built slot disagrees with the agent's own decisive judgment of that slot.
        Each contests the agent's held requirement elements for that slot (it cannot tell which one is wrong)."""
        specs = self._spec_slots()
        if not specs:
            return
        data_ids, info_ids, rule_ids = self._held_dik_ids()
        held = set(data_ids) | set(info_ids) | set(rule_ids)
        variants = self.dik_belief_variants
        seen = set()
        for stype, by_component in sorted(specs.items()):
            for spec in by_component.values():
                if (stype, spec.slot_id) in seen:
                    continue
                seen.add((stype, spec.slot_id))
                mine = [e for e in spec.requirement_elements if e in held]
                if mine and any(variants.get(e) for e in mine) and not spec.options_consistent_with(held, variants):
                    for e in mine:
                        self._contest_belief(e, "internal_inconsistency", sim_state, detail={"slot": f"{stype}.{spec.slot_id}"})
        construction = getattr(getattr(sim_state, "environment", None), "construction", None)
        if construction is None:
            return
        for pid, project in sorted(construction.projects.items()):
            feedback = project.get("observed_validation_feedback") if isinstance(project, dict) else None
            if not isinstance(feedback, dict) or feedback.get("validator") == self.name:
                continue
            stamp = (feedback.get("validator"), feedback.get("time"))
            if self._validation_feedback_seen.get(pid) == stamp:
                continue
            self._validation_feedback_seen[pid] = stamp
            realized = project.get("specification") or {}
            for _step, spec in construction.project_slots(project):
                entry = realized.get(spec.slot_id)
                mine = [e for e in spec.requirement_elements if e in held]
                if entry is None or not mine:
                    continue
                consistent = spec.options_consistent_with(held, variants)
                if not consistent:
                    continue  # handled by (a)
                i_see_violation = entry.get("realized") not in consistent
                i_see_ok = len(consistent) == 1 and not i_see_violation
                they_see_violation = spec.slot_id in (feedback.get("observed_violations") or [])
                they_see_ok = not they_see_violation and spec.slot_id not in (feedback.get("cannot_assess") or [])
                if (i_see_violation and they_see_ok) or (i_see_ok and they_see_violation):
                    for e in mine:
                        self._contest_belief(e, "validation_disagreement", sim_state, detail={"project_id": pid, "slot": f"{spec.structure_type}.{spec.slot_id}", "validator": feedback.get("validator")})

    def dik_error_snapshot(self):
        return {"wrong_versions_held": dict(sorted(self.dik_belief_variants.items())), "contested": sorted(self.dik_belief_contested), "counts": dict(sorted(self.dik_error_metrics.items()))}

    def experimental_metrics_snapshot(self):
        retained = [e for e in self.dik_ledger.values() if e["forgotten_at"] is None]
        return {**{k: (dict(v) if isinstance(v, dict) else v) for k, v in self.experimental_metrics.items()}, "dik_retained": len(retained), "event_tallies": dict(self.event_tallies), "pilot_decision": dict(self.pilot_episode_stats)}

    def _structure_owner_role(self, structure_type):
        """Role a structure type belongs to per the task package's methods ('shared' for connectors), else None."""
        stype = str(structure_type or "").lower()
        if stype.endswith("_connector"):
            return "shared"
        for method in (getattr(getattr(self, "task_model", None), "plan_methods", {}) or {}).values():
            bound = (method.action_bindings or {}).get("start_construction", {}).get("structure_type")
            if bound and bound.lower() == stype and method.role_scope:
                return method.role_scope[0]
        return None

    def _note_taskwork(self, project_id, kind, sim_state=None, duration=None):
        metrics = self.experimental_metrics
        metrics["taskwork_actions"] += 1
        by_kind = metrics["taskwork_by_kind"]
        by_kind[kind] = int(by_kind.get(kind, 0)) + 1
        if str(project_id) == "bridge_bc":
            metrics["shared_infrastructure_actions"] += 1
            return
        project = (getattr(getattr(sim_state, "environment", None), "construction", None) and sim_state.environment.construction.projects.get(project_id)) or {}
        owner = self._structure_owner_role(project.get("type"))
        if owner == "shared":
            metrics["shared_infrastructure_actions"] += 1
        elif owner and owner != str(self.role).lower():
            metrics["backup_actions"] += 1

    # ---- teammate model: evidence-grounded beliefs (never a copy of a teammate's hidden mental model)
    def _tom_entry(self, name):
        """The belief record about teammate ``name``. ``knowledge_ids``/``believed_ids`` are what this agent BELIEVES the
        teammate holds, built only from evidence it has itself seen (communicated or provided content); ``believed_missing_ids``
        are elements the teammate told it they lack. ``evidence`` keeps the source and time of each belief."""
        entry = self.theory_of_mind.setdefault(name, {"goals": [], "knowledge_ids": set(), "last_seen": None})
        entry.setdefault("knowledge_ids", set())
        entry.setdefault("believed_ids", set())
        entry.setdefault("believed_missing_ids", set())
        entry.setdefault("evidence", {})
        return entry

    def _tom_record(self, name, tokens, source, now, holds=True):
        """Record evidence that ``name`` holds (or lacks) the DIK tokens (``data:``/``information:``/``rule:``)."""
        entry = self._tom_entry(name)
        for token in sorted(str(t) for t in tokens):
            if holds:
                entry["believed_ids"].add(token)
                entry["believed_missing_ids"].discard(token)
                if token.startswith("rule:"):
                    entry["knowledge_ids"].add(token.partition(":")[2])
            else:
                entry["believed_ids"].discard(token)
                entry["believed_missing_ids"].add(token)
                if token.startswith("rule:"):
                    entry["knowledge_ids"].discard(token.partition(":")[2])
            entry["evidence"][token] = {"source": source, "holds": bool(holds), "time": now}

    @staticmethod
    def _message_dik_tokens(messages):
        """DIK tokens a sender actually put into its provision messages, and those it asked for (its stated lack)."""
        provided, requested = set(), set()
        for msg in messages or []:
            mtype = LEGACY_COMMUNICATION_TYPE_MAP.get(msg.get("type"), msg.get("type"))
            content = msg.get("content") or []
            if mtype == "TDP":
                provided |= {f"data:{d.id}" for d in content}
            elif mtype == "TIP":
                provided |= {f"information:{i.id}" for i in content}
            elif mtype == "TKP":
                provided |= {f"rule:{normalize_rule_token(r)}" for r in content if normalize_rule_token(r)}
        return provided, requested

    def _request_route_score(self, other, dist, gap_tokens):
        """Score a candidate for a DIK request from evidence available to THIS agent: its belief about what the teammate
        holds (communication/provision evidence), the publicly known role responsibility for the element (task-package
        role-brief metadata), and who has provided DIK before. Never reads the teammate's actual holdings."""
        elements = getattr(getattr(self, "task_model", None), "dik_elements", {}) or {}
        model = (self.theory_of_mind or {}).get(other.name) or {}
        believed = set(model.get("believed_ids") or set())
        score = 0.0
        for token in gap_tokens:
            if token in believed:
                score += 3.0
            element = elements.get(token.partition(":")[2])
            scope = str(getattr(element, "role_scope", "") or "").lower()
            if scope and scope == str(other.role).lower():
                score += 2.0
        score += min(2.0, 0.5 * int(self.received_dik_from.get(other.name, 0)))
        return score

    def _route_request_receiver(self, nearby):
        """Whom to ask, from what THIS agent can know (see ``_request_route_score``). Falls back to the nearest teammate."""
        gap_tokens = [g for g in self._extract_requested_dik_ids(self.known_gaps) if str(g).split(":")[0] in {"data", "information"}]
        best = None
        for dist, other in nearby:
            key = (-self._request_route_score(other, dist, gap_tokens), dist)
            if best is None or key < best[0]:
                best = (key, other)
        return best[1]

    def _experimental_opportunities(self, sim_state, environment):
        """Read-only facts the Pilot's constituent-weighted desirability terms need (no opportunity -> no effect)."""
        held_ids = {f"data:{d.id}" for d in self.mental_model["data"]} | {f"information:{i.id}" for i in self.mental_model["information"]}
        role_mem = self.source_memory_state.get(f"{self.role}_Info", {}) or {}
        unsolicited = [i for i in (role_mem.get("pending_role_share_ids") or []) if i in held_ids]
        solicited = set()
        responses = self.response_opportunities(float(getattr(sim_state, "time", 0.0)) if sim_state is not None else None)
        for row in responses:
            solicited |= set(row["can_provide"])
        gaps = self._extract_requested_dik_ids(self.known_gaps)
        active_plan = self._get_active_team_plan(sim_state) if sim_state is not None else {}
        return {
            "provision_unsolicited": len(unsolicited),
            "provision_solicited": len(solicited),
            "response_opportunities": [r for r in responses if r["can_provide"]],
            "dik_gap_count": len(gaps),
            "externalize_gap": bool(self._workspace_externalization_gap_exists(environment)),
            "externalization_candidates": self.externalization_candidates(sim_state, environment) if sim_state is not None else [],
            "team_plan_opportunity": self._team_plan_opportunity(sim_state, active_plan),
        }

    def _emit_event(self, sim_state, event_type, payload):
        if sim_state is None:
            return
        enriched = {"agent_id": self.agent_id, "agent": self.name, **dict(payload or {})}
        sim_state.logger.log_event(sim_state.time, event_type, enriched)
        if event_type in self.TALLIED_EVENTS:
            self.event_tallies[event_type] = int(self.event_tallies.get(event_type, 0)) + 1
        if event_type == "executable_action_completed" and enriched.get("action_type") != "move_to":
            self._note_plan_assignment_completion(sim_state, enriched)
        if event_type in self.ACTION_FAILURE_EVENTS or event_type == "action_execution_succeeded":
            self._note_action_outcome(sim_state, event_type, enriched)
        elif event_type == "action_legality_failed" and self._is_sync_llm_pilot(sim_state):
            # Translation-time legality failures (readiness, materials, start not committed, ...) are inert for the Procedural Baseline's
            # statistics; a generative Pilot has no other way to learn that its choice did nothing, so it is told (blocker names only).
            self._note_action_outcome(sim_state, event_type, enriched)
        if event_type in self.ACTION_FAILURE_EVENTS and event_type != "action_execution_succeeded":
            self._close_pilot_episode(sim_state, "blocked", event_type)
        elif event_type == "executable_action_completed" and enriched.get("action_type") != "move_to":
            episode = self.pilot_episode
            if episode and episode.get("status") != "closed" and episode["key"][0] == enriched.get("decision_action"):
                self._close_pilot_episode(sim_state, "completed", "executable_action_completed")

    # ---- Pilot decision episodes: one chosen intent counts once however many selections/ticks it spans
    @staticmethod
    def _pilot_episode_key(decision):
        return (decision.selected_action.value, str(decision.target_id or ""), tuple(sorted((str(k), str(v)) for k, v in dict(decision_action_args(decision) or {}).items())))

    def _track_pilot_selection(self, sim_state, decision):
        stats = self.pilot_episode_stats
        stats["selections"] += 1
        if decision.selected_action == ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION:
            self.experimental_metrics["repair_selections"] += 1
        key = self._pilot_episode_key(decision)
        episode = self.pilot_episode
        if episode and episode["status"] == "open" and episode["key"] == key:
            # Re-selecting an intent that never began executing (e.g. a scaffold turned it into something else).
            episode["selections"] += 1
            stats["continued"] += 1
            self._emit_event(sim_state, "pilot_intent_continued", {"episode_id": episode["id"], "action": key[0], "target_id": key[1], "selections": episode["selections"]})
            return
        if episode and episode["status"] != "closed":
            if episode["status"] == "executing":
                self._close_pilot_episode(sim_state, "completed", "action_ended_before_next_selection")
            else:
                self._close_pilot_episode(sim_state, "invalidated", "replaced_before_execution")
        stats["episodes"] += 1
        if decision.selected_action == ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION:
            self.experimental_metrics["repair_decision_episodes"] += 1
        self.pilot_episode = {"id": f"{self.agent_id}:ep{stats['episodes']}", "key": key, "status": "open", "selections": 1, "ticks": 0, "started_at": float(getattr(sim_state, "time", 0.0))}
        self._emit_event(sim_state, "pilot_intent_started", {"episode_id": self.pilot_episode["id"], "action": key[0], "target_id": key[1], "action_args": dict(key[2])})

    def _note_pilot_episode_translation(self, sim_state):
        episode = self.pilot_episode
        if not episode or episode["status"] != "open":
            return
        first = (self.current_action or [{}])[0]
        if first.get("blockers") or first.get("blocked_action"):
            self._close_pilot_episode(sim_state, "blocked", "translation_blocked")
        else:
            episode["status"] = "executing"

    def _close_pilot_episode(self, sim_state, outcome, reason):
        episode = self.pilot_episode
        if not episode or episode["status"] == "closed":
            return
        episode["status"] = "closed"
        self.pilot_episode_stats[outcome] += 1
        self._emit_event(sim_state, f"pilot_intent_{outcome}", {"episode_id": episode["id"], "action": episode["key"][0], "target_id": episode["key"][1], "reason": reason, "selections": episode["selections"], "ticks": episode["ticks"]})

    def _note_action_outcome(self, sim_state, event_type, payload):
        """Structured outcome of an attempted action, visible to the Pilot on its next decision.

        Repeated identical failures (same action/target/blocker) are counted and surfaced so a
        no-effect loop is detectable instead of silently repeating.
        """
        succeeded = event_type == "action_execution_succeeded"
        action = payload.get("decision_action") or payload.get("selected_action") or payload.get("planner_action_type") or payload.get("original_action")
        target = payload.get("project_id") or payload.get("target_id")
        blockers = payload.get("blockers") or []
        blocker = None if succeeded else (payload.get("failure_category") or (blockers[0] if blockers else None) or event_type)
        key = (str(action), str(target), str(blocker))
        counts = self.__dict__.setdefault("action_failure_counts", {})
        if succeeded:
            # a success of an action clears every recorded failure streak for that action
            for stale in [k for k in counts if k[0] == str(action)]:
                counts.pop(stale, None)
            count = 0
        else:
            counts[key] = counts.get(key, 0) + 1
            count = counts[key]
            if len(counts) > 64:
                counts.pop(next(iter(counts)))
        record = {
            "time": round(float(getattr(sim_state, "time", 0.0)), 2),
            "tick": int(getattr(self, "sim_step_count", 0)),
            "status": "succeeded" if succeeded else "blocked",
            "action": action,
            "target": target,
            "blocker": blocker,
            "consecutive_identical_failures": int(count),
        }
        validation_result = payload.get("validation_result") if succeeded else None
        if validation_result in ("passed", "failed"):
            # Execution and result are distinct: the validation ran (execution_status) but the structure may not have passed. Only the pass/fail
            # outcome is reported to the Pilot; the reasons (missing rules etc.) stay in the authoritative event log.
            record["status"] = "completed"
            record["execution_status"] = "completed"
            record["validation_result"] = validation_result
        outcomes = self.__dict__.setdefault("recent_action_outcomes", [])
        outcomes.append(record)
        del outcomes[:-12]
        if not succeeded and count in self.REPEATED_FAILURE_MILESTONES:
            sim_state.logger.log_event(
                sim_state.time,
                "repeated_action_failure",
                {"agent_id": self.agent_id, "agent": self.name, "action": action, "target": target, "blocker": blocker, "consecutive_identical_failures": int(count)},
            )

    def _tracker_now(self, sim_state=None):
        return float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))

    def _tracker_key(self, category, key):
        return f"{category}:{key}"

    def _in_cooldown(self, category, key, sim_state=None):
        now_ts = self._tracker_now(sim_state)
        until = float(self.progress_tracker.get("cooldowns", {}).get(self._tracker_key(category, key), -1.0) or -1.0)
        return until > now_ts

    def _set_cooldown(self, category, key, duration_s, sim_state=None, reason=""):
        now_ts = self._tracker_now(sim_state)
        self.progress_tracker.setdefault("cooldowns", {})[self._tracker_key(category, key)] = now_ts + max(0.0, float(duration_s))
        self._emit_event(
            sim_state,
            "path_cooldown_started",
            {"category": category, "key": key, "duration_s": duration_s, "reason": reason},
        )

    def _register_progress(self, sim_state=None, *, kind, detail=None):
        now_ts = self._tracker_now(sim_state)
        tracker = self.progress_tracker
        meta = self.metacognitive_state
        tracker["last_progress_time"] = now_ts
        tracker["last_progress_kind"] = str(kind)
        tracker["no_progress_streak"] = 0
        tracker["forced_pivot"] = None
        tracker["forced_pivot_until"] = 0.0
        counts = tracker.setdefault("counts", {})
        counts[str(kind)] = int(counts.get(str(kind), 0) or 0) + 1
        events = list(tracker.get("recent_events", []))
        events.append({"time": now_ts, "kind": str(kind), "progress": True, "detail": dict(detail or {})})
        tracker["recent_events"] = events[-24:]
        if not str(kind).startswith("artifact_"):
            artifact_state = self.artifact_coordination_state
            artifact_state["last_non_artifact_progress_time"] = now_ts
            artifact_state["repeated_suppressed_artifact_action_count"] = 0
            artifact_state["escape_hatch_pending"] = False
        if self.active_intent.get("intent_id"):
            self.active_intent["last_meaningful_progress_time"] = now_ts
            if str(kind) in {"inspection_success", "construction_progress", "transport_dropoff", "project_validated"}:
                self._emit_event(sim_state, "intent_completed", {"intent_id": self.active_intent.get("intent_id"), "target": self.active_intent.get("target"), "progress_kind": str(kind)})
                self.active_intent["intent_id"] = None
        kind_s = str(kind or "")
        tick = int(self.sim_step_count)
        if any(tok in kind_s for tok in {"inspection", "derivation", "validation_support", "communication", "readiness"}):
            meta["last_meaningful_epistemic_change_tick"] = tick
        if any(tok in kind_s for tok in {"construction", "transport", "project_validated", "execution", "closure"}):
            meta["last_meaningful_execution_change_tick"] = tick
        if self._execution_lock_active_for_project():
            detail_payload = dict(detail or {})
            locked_project_id = str(self.execution_lock_state.get("locked_project_id") or "")
            progress_project_id = str(detail_payload.get("project_id") or "")
            if (not progress_project_id or progress_project_id == locked_project_id) and any(
                tok in kind_s for tok in {"construction_progress", "build_step", "construction_build_progress", "project_validated", "project_connection_added"}
            ):
                self.execution_lock_state["lock_last_progress_tick"] = tick
                self._emit_event(
                    sim_state,
                    "execution_lock_progress_registered",
                    {"project_id": locked_project_id, "kind": kind_s, "detail": detail_payload},
                )
        self._emit_event(sim_state, "progress_registered", {"kind": str(kind), "detail": dict(detail or {}), "no_progress_streak": 0})

    def _register_no_progress(self, sim_state=None, *, kind, detail=None, category=None, key=None):
        now_ts = self._tracker_now(sim_state)
        tracker = self.progress_tracker
        meta = self.metacognitive_state
        tracker["no_progress_streak"] = int(tracker.get("no_progress_streak", 0) or 0) + 1
        counts = tracker.setdefault("counts", {})
        count_key = f"no_progress::{kind}"
        counts[count_key] = int(counts.get(count_key, 0) or 0) + 1
        streak = tracker["no_progress_streak"]
        if category and key:
            bucket = tracker.setdefault(f"{category}_no_progress", {})
            bucket[str(key)] = int(bucket.get(str(key), 0) or 0) + 1
        events = list(tracker.get("recent_events", []))
        events.append({"time": now_ts, "kind": str(kind), "progress": False, "detail": dict(detail or {}), "streak": streak})
        tracker["recent_events"] = events[-24:]
        payload = {"kind": str(kind), "detail": dict(detail or {}), "no_progress_streak": streak}
        if category and key:
            payload.update({"category": category, "key": str(key)})
        kind_s = str(kind or "")
        if "support_goal" in kind_s:
            meta["stagnation_counters"]["support"] = int(meta["stagnation_counters"].get("support", 0) or 0) + 1
        if any(tok in kind_s for tok in {"communication", "observe", "inspect", "epistemic"}):
            meta["stagnation_counters"]["epistemic"] = int(meta["stagnation_counters"].get("epistemic", 0) or 0) + 1
        if "wait" in kind_s:
            meta["stagnation_counters"]["wait"] = int(meta["stagnation_counters"].get("wait", 0) or 0) + 1
        self._emit_event(sim_state, "no_progress_registered", payload)
        return streak

    def _set_metacognitive_mode(self, mode, *, sim_state=None, reason="", focus_target=None, profile=None):
        meta = self.metacognitive_state
        previous_mode = str(meta.get("mode") or "MONITOR")
        reason_s = str(reason or "")
        tick = int(self.sim_step_count)
        min_dwell = max(0, int(meta.get("mode_min_dwell_ticks", 3) or 0))
        dwell_ticks = int(tick - int(meta.get("mode_entered_tick", 0) or 0))
        override_reasons = {
            "readiness_unlocked",
            "wait_suppressed_viable_action",
            "reactivated_project",
            "execution_window",
            "late_phase_tempo",
            "closure_commitment_override",
            "no_viable_actions_under_commitment",
        }
        override = reason_s in override_reasons or reason_s.startswith("override:")
        if previous_mode != str(mode):
            if dwell_ticks < min_dwell and not override:
                self._emit_event(
                    sim_state,
                    "metacognitive_mode_switch_suppressed_by_hysteresis",
                    {
                        "from_mode": previous_mode,
                        "to_mode": str(mode),
                        "reason": reason_s,
                        "dwell_ticks": dwell_ticks,
                        "required_min_dwell_ticks": min_dwell,
                    },
                )
                meta["mode_dwell_ticks"] = int(meta.get("mode_dwell_ticks", 0) or 0) + 1
                return False
            if override:
                meta["last_mode_override_reason"] = reason_s
                self._emit_event(
                    sim_state,
                    "metacognitive_mode_override_applied",
                    {"from_mode": previous_mode, "to_mode": str(mode), "reason": reason_s, "dwell_ticks": dwell_ticks},
                )
            self._emit_event(
                sim_state,
                "metacognitive_mode_exited",
                {"mode": previous_mode, "reason": str(reason), "dwell_ticks": int(meta.get("mode_dwell_ticks", 0) or 0)},
            )
            meta["mode"] = str(mode)
            meta["mode_entered_at"] = self._tracker_now(sim_state)
            meta["mode_entered_tick"] = tick
            meta["mode_dwell_ticks"] = 0
            meta["last_mode_change_reason"] = reason_s
            self._emit_event(
                sim_state,
                "metacognitive_mode_entered",
                {"mode": str(mode), "reason": str(reason), "focus_target": focus_target},
            )
        else:
            meta["mode_dwell_ticks"] = int(meta.get("mode_dwell_ticks", 0) or 0) + 1
        if focus_target is not None:
            meta["focus_target"] = focus_target
        if profile is not None:
            meta["regulation_profile"] = str(profile)
        return True

    def _project_phase_for_action(self, action_type):
        if action_type in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION, ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION}:
            return "build"
        if action_type == ExecutableActionType.TRANSPORT_RESOURCES:
            return "staging"
        if action_type == ExecutableActionType.VALIDATE_CONSTRUCTION:
            return "validation"
        if action_type == ExecutableActionType.EXTERNALIZE_PLAN:
            return "discussion_justification"
        if action_type == ExecutableActionType.CONSULT_TEAM_ARTIFACT:
            return "validation_prep"
        return "epistemic_grounding"

    def _update_project_commitment(self, project_id, action_type, environment, *, sim_state=None, reason="focus"):
        if not project_id:
            return
        meta = self.metacognitive_state
        tick = int(self.sim_step_count)
        project_id = str(project_id)
        commitment = meta.setdefault("project_commitment", {})
        previous = str(commitment.get("project_id") or "")
        role = "helper"
        project = getattr(getattr(environment, "construction", None), "projects", {}).get(project_id, {})
        if isinstance(project, dict) and str(project.get("owner") or "") == str(self.name):
            role = "owner"
        phase = self._project_phase_for_action(action_type)
        if previous and previous != project_id:
            self._emit_event(sim_state, "metacognitive_project_commitment_released", {"project_id": previous, "reason": "focus_changed"})
        if previous != project_id:
            self._emit_event(sim_state, "metacognitive_project_commitment_started", {"project_id": project_id, "phase": phase, "reason": reason, "role": role})
            commitment["focus_started_tick"] = tick
        commitment.update(
            {
                "project_id": project_id,
                "phase": phase,
                "role": role,
            }
        )

    def _phase_tempo_profile(self, sim_state=None):
        env = getattr(sim_state, "environment", None)
        phase = env.get_current_phase() if env is not None and hasattr(env, "get_current_phase") else None
        if not isinstance(phase, dict):
            return "mid"
        elapsed = float(getattr(sim_state, "time", 0.0))
        total_before = 0.0
        phases = list(getattr(env, "phases", []) or [])
        for idx, p in enumerate(phases):
            duration_s = 60.0 * float(p.get("duration_minutes", 0.0) or 0.0)
            if idx == int(getattr(env, "current_phase_index", 0) or 0):
                if duration_s <= 0.0:
                    return "mid"
                progress = min(1.0, max(0.0, (elapsed - total_before) / duration_s))
                if progress < 0.34:
                    return "early"
                if progress > 0.72:
                    return "late"
                return "mid"
            total_before += duration_s
        return "mid"

    _PROJECT_TASKWORK_ACTIONS = frozenset(
        {
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
        }
    )

    # Actions that create or change shared state. Scaffold pivots may not turn a Pilot's choice INTO one of these.
    _REGROUNDING_REPLACEABLE_ACTIONS = frozenset({ExecutableActionType.WAIT, ExecutableActionType.OBSERVE_ENVIRONMENT})  # stagnation fallback scope (see _apply_metacognitive_regulation)
    _PILOT_STATE_MUTATING_ACTIONS = frozenset(
        {
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.CONNECT_STRUCTURES,
            ExecutableActionType.EXTERNALIZE_PLAN,
            ExecutableActionType.EXTERNALIZE_KNOWLEDGE,
            ExecutableActionType.COMMUNICATE,
            ExecutableActionType.REQUEST_ASSISTANCE,
        }
    )

    # Substantive Pilot actions: the middleware may translate, gate (block/reject with a reported reason) and execute them, but it
    # may not silently replace one with a different action. Only non-substantive choices (REASSESS_PLAN, OBSERVE_ENVIRONMENT,
    # WAIT, ...) remain open to scaffold regulation.
    _SUBSTANTIVE_PILOT_ACTIONS = frozenset(
        {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT,
            ExecutableActionType.COMMUNICATE,
            ExecutableActionType.REQUEST_ASSISTANCE,
            ExecutableActionType.EXTERNALIZE_PLAN,
            ExecutableActionType.EXTERNALIZE_KNOWLEDGE,
            ExecutableActionType.MEETING,
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.CONNECT_STRUCTURES,
        }
    )

    def _non_mutating_scaffold_choice(self, candidate, *, reason):
        """Scaffold pivots may keep the Pilot busy (reassess/inspect/wait) but may not create shared state for it."""
        if candidate.selected_action not in self._PILOT_STATE_MUTATING_ACTIONS:
            return candidate
        return BrainDecision(selected_action=ExecutableActionType.REASSESS_PLAN, goal_update="scaffold_regrounding_only", reason_summary=f"{reason} (state-creating alternative not substituted)", confidence=0.6)

    def _metacognitive_project_alternatives(self, environment, sim_state=None, context=None, preferred_project_id=None):
        """Read-only: legal project-taskwork options the current affordances expose.

        This is information for a new Pilot decision. It creates nothing, emits nothing, and nothing in the Mecha
        executes an alternative on the Pilot's behalf.
        """
        order = [
            ExecutableActionType.VALIDATE_CONSTRUCTION,
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
        ]
        affordances = list(getattr(context, "action_affordances", []) or [])
        alternatives = []
        seen = set()
        for action_type in order:
            for aff in (a for a in affordances if isinstance(a, dict) and str(a.get("action_type")) == action_type.value):
                if str(aff.get("start_mode") or "") == "new_project":
                    continue
                target_id = aff.get("target_id") or preferred_project_id
                if preferred_project_id:
                    preferred_candidate_id = target_id
                    construction = getattr(environment, "construction", None)
                    if construction is not None and hasattr(construction, "resolve_project_id"):
                        preferred_candidate_id = construction.resolve_project_id(target_id, create_if_missing=False, unambiguous_only=True) or target_id
                    if str(preferred_candidate_id or "") != str(preferred_project_id):
                        continue
                probe = BrainDecision(selected_action=action_type, target_id=target_id, confidence=0.8)
                blockers, project_id = self._construction_action_blockers(
                    probe,
                    {"type": "idle", "decision_action": action_type.value, "project_id": target_id},
                    environment,
                    sim_state=sim_state,
                    probe_only=True,
                )
                if blockers:
                    continue
                resolved_project_id = project_id or target_id
                if preferred_project_id and str(resolved_project_id or "") != str(preferred_project_id):
                    continue
                key = (action_type.value, str(resolved_project_id or ""))
                if key in seen:
                    continue
                seen.add(key)
                alternatives.append(BrainDecision(selected_action=action_type, target_id=resolved_project_id, confidence=0.85))
        return alternatives

    def _metacognitive_execution_candidate(self, environment, sim_state=None, context=None, preferred_project_id=None):
        """First legal alternative (read-only); used for reporting and readiness, never returned as the Pilot's action."""
        alternatives = self._metacognitive_project_alternatives(environment, sim_state=sim_state, context=context, preferred_project_id=preferred_project_id)
        return alternatives[0] if alternatives else None

    def _report_project_alternatives(self, sim_state, *, origin, pilot_decision, alternatives, blockers=None):
        """Tell the next Pilot decision which project actions are legal; the Pilot's own choice is left untouched."""
        listed = [{"action": a.selected_action.value, "project_id": a.target_id} for a in (alternatives or [])]
        meta = self.metacognitive_state
        signature = (pilot_decision.selected_action.value, str(pilot_decision.target_id or ""), tuple((x["action"], str(x["project_id"])) for x in listed))
        meta["legal_project_alternatives"] = listed
        if meta.get("_alternatives_signature") == signature:
            return
        meta["_alternatives_signature"] = signature
        self._emit_event(
            sim_state,
            "metacognitive_project_alternatives_reported",
            {
                "origin": origin,
                "pilot_action": pilot_decision.selected_action.value,
                "pilot_target_id": pilot_decision.target_id,
                "blockers": list(blockers or [])[:6],
                "legal_alternatives": listed[:12],
                "applied": False,
            },
        )

    def _force_recovery_pivot(self, sim_state=None, *, to_action, reason, ttl_s=12.0):
        if str(to_action) in {a.value for a in self._PILOT_STATE_MUTATING_ACTIONS}:
            # Pilot authority: recovery may report that a state-creating action would be legal, but it does not force one.
            self._emit_event(sim_state, "recovery_pivot_declined_project_taskwork", {"to_action": str(to_action), "reason": str(reason), "applied": False})
            return
        now_ts = self._tracker_now(sim_state)
        self.progress_tracker["forced_pivot"] = str(to_action)
        self.progress_tracker["forced_pivot_until"] = now_ts + max(1.0, float(ttl_s))
        self._emit_event(sim_state, "recovery_pivot_applied", {"to_action": str(to_action), "reason": str(reason), "ttl_s": ttl_s})

    def _apply_metacognitive_regulation(self, decision, environment, *, sim_state=None, context=None, pivot_origin="runtime"):
        meta = self.metacognitive_state
        now_ts = self._tracker_now(sim_state)
        tick = int(self.sim_step_count)
        phase_tempo = self._phase_tempo_profile(sim_state=sim_state)
        action = decision.selected_action
        commitment = dict(meta.get("project_commitment", {}) or {})
        commitment_project = str(commitment.get("project_id") or "") or None
        focus_project = str(decision.target_id or commitment_project or "") or None
        last_progress_time = float(self.progress_tracker.get("last_progress_time", -1.0) or -1.0)
        recent_progress = last_progress_time >= 0.0 and (now_ts - last_progress_time) <= 8.0
        stagnation = meta.setdefault("stagnation_counters", {"epistemic": 0, "support": 0, "closure": 0, "wait": 0})
        # Current support stagnation = how long the worst support goal has been non-executable NOW. (It used to be
        # max(previous, value) over every recurrence key, so it never fell once it reached 3 and the regrounding
        # override then replaced every non-productive Pilot choice for the rest of the run.)
        support_stale = max([int(v or 0) for k, v in self.support_goal_nonexec_counts.items() if ":" not in str(k)] + [0])
        stagnation["support"] = support_stale
        epistemic_signals = 0
        if int(self.communication_state.get("no_effect_streak", 0) or 0) >= 3:
            epistemic_signals += 1
        if int(self.progress_tracker.get("observe_no_effect", 0) or 0) >= 3:
            epistemic_signals += 1
        if int(self.artifact_coordination_state.get("consecutive_same_artifact_consults", 0) or 0) >= 2 and not bool(self.artifact_coordination_state.get("last_consult_useful", False)):
            epistemic_signals += 1  # repeated consults only count as a loop when the last one taught nothing new
        if epistemic_signals:
            stagnation["epistemic"] = int(stagnation.get("epistemic", 0) or 0) + epistemic_signals
        else:
            stagnation["epistemic"] = max(0, int(stagnation.get("epistemic", 0) or 0) - 1)  # the loop signal decays when the evidence stops
        if action == ExecutableActionType.WAIT:
            stagnation["wait"] = int(stagnation.get("wait", 0) or 0) + 1
        else:
            stagnation["wait"] = 0

        execution_candidate = self._metacognitive_execution_candidate(environment, sim_state=sim_state, context=context)
        readiness_unlocked = not bool(self._build_readiness_blockers(environment, sim_state=sim_state))
        newly_unlocked = readiness_unlocked and bool(self.last_build_blockers)
        if newly_unlocked and int(meta.get("last_readiness_unlock_tick", -1)) != tick:
            meta["last_readiness_unlock_tick"] = tick
            meta["execution_window_until"] = now_ts + 10.0
            meta["execution_window_origin"] = "readiness_unlocked"
            unlocked_target = decision.target_id
            meta["execution_window_project_id"] = unlocked_target
            self._emit_event(sim_state, "metacognitive_execution_window_started", {"origin": "readiness_unlocked", "until": meta["execution_window_until"], "project_id": unlocked_target})
            self._emit_event(sim_state, "metacognitive_handoff_to_execution", {"reason": "readiness_unlocked", "project_id": unlocked_target})
            self._emit_event(sim_state, "metacognitive_execution_bias_applied_after_readiness_unlock", {"project_id": unlocked_target})
            self._emit_event(sim_state, "metacognitive_switch_to_execution", {"reason": "readiness_unlocked"})
            if execution_candidate is not None:
                self._report_project_alternatives(sim_state, origin="readiness_unlocked", pilot_decision=decision, alternatives=self._metacognitive_project_alternatives(environment, sim_state=sim_state, context=context))

        if float(meta.get("execution_window_until", 0.0) or 0.0) < now_ts and meta.get("execution_window_origin"):
            self._emit_event(sim_state, "metacognitive_execution_window_expired", {"origin": meta.get("execution_window_origin"), "project_id": meta.get("execution_window_project_id")})
            meta["execution_window_origin"] = None
            meta["execution_window_project_id"] = None

        closure_project_id = self.project_closure_state.get("project_id") if self.project_closure_state.get("active") else None
        if closure_project_id and int(self.project_closure_state.get("repair_unchanged_count", 0) or 0) >= 2:
            stagnation["closure"] = int(stagnation.get("closure", 0) or 0) + 1
            self._emit_event(sim_state, "metacognitive_stagnation_detected", {"kind": "closure", "project_id": closure_project_id, "repair_unchanged_count": int(self.project_closure_state.get("repair_unchanged_count", 0) or 0)})

        deferred = meta.setdefault("deferred_projects", {})
        for project_id in list(deferred.keys()):
            candidate = self._metacognitive_execution_candidate(environment, sim_state=sim_state, context=context, preferred_project_id=project_id)
            if candidate is not None:
                self._emit_event(sim_state, "metacognitive_project_reactivated", {"project_id": project_id, "reason": "new_support_or_actionability"})
                deferred.pop(project_id, None)
                if action in {ExecutableActionType.WAIT, ExecutableActionType.REASSESS_PLAN}:
                    self._report_project_alternatives(sim_state, origin="reactivated_project", pilot_decision=decision, alternatives=[candidate])

        teammate_closure_active = False
        for project in getattr(environment.construction, "projects", {}).values():
            if not isinstance(project, dict):
                continue
            if str(project.get("status")) == "ready_for_validation" and str(project.get("closure_owner") or "") not in {"", self.name} and str(project.get("closure_status") or "") in {"assigned", "in_progress"}:
                teammate_closure_active = True
                break
        if action == ExecutableActionType.WAIT and execution_candidate is not None and not teammate_closure_active:
            # The Pilot chose WAIT. A legal project action is reported as information; it is not substituted.
            self._report_project_alternatives(sim_state, origin="wait_with_viable_action", pilot_decision=decision, alternatives=self._metacognitive_project_alternatives(environment, sim_state=sim_state, context=context))

        if (
            meta.get("execution_window_origin")
            and float(meta.get("execution_window_until", 0.0) or 0.0) > now_ts
            and action in {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT,
            ExecutableActionType.EXTERNALIZE_PLAN,
            ExecutableActionType.COMMUNICATE,
            ExecutableActionType.REQUEST_ASSISTANCE,
            ExecutableActionType.WAIT,
        }
            and execution_candidate is not None
        ):
            self._set_metacognitive_mode("EXECUTE", sim_state=sim_state, reason="execution_window", profile="execution_heavy")
            self._report_project_alternatives(sim_state, origin="execution_window", pilot_decision=decision, alternatives=self._metacognitive_project_alternatives(environment, sim_state=sim_state, context=context))

        # Stagnation describes a non-executing epistemic/support loop. A productive Pilot action
        # (transport / construct / validate / repair) is not that loop and is not replaced by the
        # regrounding fallback; it is still subject to the blocker handling further below.
        productive_pilot_action = action in {
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
        }
        if productive_pilot_action and recent_progress:
            stagnation["epistemic"] = 0
        # A consult the existing consult assessment says would teach something (unseen / revised artifact, unheld carried DIK,
        # changed blocker or goal context) is not the non-executing loop this fallback exists to break; replacing it before it
        # ever runs left the artifact permanently "unseen", so the Pilot re-chose it forever. A consult that would teach
        # nothing (same version, nothing new) is still subject to the fallback.
        useful_consult = action == ExecutableActionType.CONSULT_TEAM_ARTIFACT and bool(self._consult_assessment(environment, sim_state=sim_state).get("useful"))
        stagnating = stagnation["support"] >= 3 or stagnation["epistemic"] >= 4
        if stagnating and not productive_pilot_action and useful_consult:
            self._emit_event(sim_state, "metacognitive_regrounding_deferred_useful_consult", {"support_stagnation": int(stagnation["support"]), "epistemic_stagnation": int(stagnation["epistemic"])})
        # Authority: the fallback may only replace choices that carry no strategy of their own - idling, observing, or a consult
        # the assessment says would teach nothing. Strategic or state-relevant Pilot choices (inspect, externalize, communicate,
        # request assistance, meeting, connect structures, move) are never substituted with the baseline's follow-up; the
        # stagnation is reported and the Pilot's choice stands.
        regrounding_replaceable = action in self._REGROUNDING_REPLACEABLE_ACTIONS or (action == ExecutableActionType.CONSULT_TEAM_ARTIFACT and not useful_consult)
        if stagnating and not productive_pilot_action and not regrounding_replaceable:
            self._emit_event(sim_state, "metacognitive_stagnation_reported_not_substituted", {"pilot_action": action.value, "support_stagnation": int(stagnation["support"]), "epistemic_stagnation": int(stagnation["epistemic"])})
        if stagnating and not productive_pilot_action and regrounding_replaceable:
            self._emit_event(sim_state, "metacognitive_support_loop_broken", {"support_stagnation": int(stagnation["support"]), "epistemic_stagnation": int(stagnation["epistemic"])})
            self._emit_event(sim_state, "metacognitive_switch_to_regrounding", {"reason": "stagnation"})
            self._set_metacognitive_mode("RECOVER_REGROUND", sim_state=sim_state, reason="stagnation", profile="recovery")
            fallback = self._non_mutating_scaffold_choice(
                self._choose_post_inspect_followup_decision(environment, sim_state=sim_state), reason="stagnation regrounding"
            )
            if fallback.selected_action in {ExecutableActionType.INSPECT_INFORMATION_SOURCE, ExecutableActionType.REASSESS_PLAN}:
                return fallback

        if phase_tempo == "late" and execution_candidate is not None and action in {
            ExecutableActionType.CONSULT_TEAM_ARTIFACT,
            ExecutableActionType.EXTERNALIZE_PLAN,
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
        }:
            self._set_metacognitive_mode("EXECUTE", sim_state=sim_state, reason="late_phase_tempo", profile="execution_heavy")
            self._report_project_alternatives(sim_state, origin="late_phase_tempo", pilot_decision=decision, alternatives=self._metacognitive_project_alternatives(environment, sim_state=sim_state, context=context))
        if phase_tempo == "early":
            self._set_metacognitive_mode("EXPLORE_GROUND", sim_state=sim_state, reason="early_phase_tempo", profile="discussion_heavy")
        elif phase_tempo == "mid":
            self._set_metacognitive_mode("MONITOR", sim_state=sim_state, reason="mid_phase_balance", profile="balanced")
        else:
            self._set_metacognitive_mode("EXECUTE", sim_state=sim_state, reason="late_phase_bias", profile="execution_heavy")

        if focus_project and action in {
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
        }:
            if str(meta.get("execution_window_project_id") or "") != str(focus_project):
                meta["execution_window_project_id"] = str(focus_project)
            if float(meta.get("execution_window_until", 0.0) or 0.0) < (now_ts + 6.0):
                prior_until = float(meta.get("execution_window_until", 0.0) or 0.0)
                meta["execution_window_until"] = now_ts + 8.0
                meta["execution_window_origin"] = str(meta.get("execution_window_origin") or "productive_action")
                evt = "metacognitive_execution_window_extended" if prior_until > now_ts else "metacognitive_execution_window_started"
                self._emit_event(sim_state, evt, {"origin": meta["execution_window_origin"], "project_id": focus_project, "until": meta["execution_window_until"]})
            blockers, _ = self._construction_action_blockers(decision, {"type": "idle", "decision_action": action.value, "project_id": focus_project}, environment, sim_state=sim_state, probe_only=True)
            if blockers and execution_candidate is not None and str(execution_candidate.target_id or "") != str(focus_project):
                same_project_candidate = self._metacognitive_execution_candidate(environment, sim_state=sim_state, context=context, preferred_project_id=focus_project)
                in_execution_window = (
                    str(meta.get("execution_window_project_id") or "") == str(focus_project)
                    and float(meta.get("execution_window_until", 0.0) or 0.0) > now_ts
                )
                if (same_project_candidate is not None) or (in_execution_window and recent_progress):
                    self._emit_event(
                        sim_state,
                        "metacognitive_project_switch_suppressed_due_to_commitment",
                        {"project_id": focus_project, "reason": "active_commitment_window", "same_project_candidate": bool(same_project_candidate)},
                    )
                    return decision
                entry = deferred.setdefault(str(focus_project), {"deferred_at": now_ts, "reason": "project_blocked", "return_condition": "new_externalized_support_or_actionability"})
                entry["last_blockers"] = list(blockers[:6])
                if (
                    str(meta.get("execution_window_project_id") or "") == str(focus_project)
                    and float(meta.get("execution_window_until", 0.0) or 0.0) > now_ts
                ):
                    self._emit_event(
                        sim_state,
                        "metacognitive_execution_window_interrupted",
                        {"project_id": focus_project, "reason": "true_blocker_with_viable_alternative", "blockers": blockers[:6]},
                    )
                self._emit_event(sim_state, "metacognitive_project_switch_allowed_due_to_true_block", {"project_id": focus_project, "blockers": blockers[:6], "alternative_project_id": execution_candidate.target_id, "applied": False})
                self._emit_event(sim_state, "metacognitive_project_deferred", {"project_id": focus_project, "reason": "blocked_with_viable_alternative", "blockers": blockers[:6], "return_condition": entry["return_condition"]})
                self._set_metacognitive_mode("SWITCH_REPRIORITIZE", sim_state=sim_state, reason="blocked_project_switch", profile="execution_heavy")
                # The selected project is blocked: report why and which projects are legal, and let the Pilot choose again.
                self._report_project_alternatives(sim_state, origin="blocked_project", pilot_decision=decision, alternatives=self._metacognitive_project_alternatives(environment, sim_state=sim_state, context=context), blockers=blockers)
        if action == ExecutableActionType.EXTERNALIZE_PLAN and commitment_project:
            prior_until = float(meta.get("execution_window_until", 0.0) or 0.0)
            meta["execution_window_until"] = max(prior_until, now_ts + 6.0)
            meta["execution_window_origin"] = str(meta.get("execution_window_origin") or "project_externalization")
            meta["execution_window_project_id"] = commitment_project
            self._emit_event(
                sim_state,
                "metacognitive_execution_window_extended",
                {"origin": "project_externalization", "project_id": commitment_project, "until": meta["execution_window_until"]},
            )
        return decision

    def _project_closure_ready(self, project):
        return isinstance(project, dict) and str(project.get("status")) == "ready_for_validation"

    def _clear_project_closure_commitment(self, sim_state=None, environment=None, reason="cleared"):
        state = self.project_closure_state
        project_id = state.get("project_id")
        if environment is not None and project_id and getattr(environment, "construction", None) is not None:
            project = environment.construction.projects.get(project_id)
            if isinstance(project, dict) and hasattr(environment.construction, "update_project_provenance"):
                snapshot = self._snapshot_dik_provenance(sim_state=sim_state)
                environment.construction.update_project_provenance(
                    project_id,
                    event=f"closure_released:{reason}",
                    actor=self.name,
                    sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                    held_data_ids=snapshot["held_data_ids_at_build"],
                    held_information_ids=snapshot["held_information_ids_at_build"],
                    held_rule_ids=snapshot["held_rule_ids_at_build"],
                    team_rule_snapshot_ids=snapshot["team_rule_snapshot_ids"],
                )
        if environment is not None and project_id and getattr(environment, "construction", None) is not None:
            if hasattr(environment.construction, "release_project_closure"):
                environment.construction.release_project_closure(project_id, agent_name=self.name)
        if state.get("active") or project_id:
            self._emit_event(sim_state, "project_closure_commitment_cleared", {"project_id": project_id, "reason": reason})
        state.update(
            {
                "active": False,
                "project_id": None,
                "commit_until": 0.0,
                "attempt_count": 0,
                "blocked_count": 0,
                "repair_mode": False,
                "repair_blocker_signature": None,
                "repair_unchanged_count": 0,
                "repair_missing_rule_ids": [],
                "repair_retry_state": {},
                "source_pointer": {},
                "source_pointer_exhaustion": {},
                "last_blocker_relevant_refresh": {},
                "support_focus_state": {"last_signature": None, "unchanged_count": 0, "exhausted": False},
            }
        )

    def _start_project_closure_commitment(self, project_id, *, environment, sim_state=None, ttl_s=12.0, reason="ready_for_validation"):
        if not project_id or getattr(environment, "construction", None) is None:
            return False
        project = environment.construction.projects.get(project_id)
        if not self._project_closure_ready(project):
            return False
        now_ts = self._tracker_now(sim_state)
        if hasattr(environment.construction, "claim_project_closure"):
            claimed = environment.construction.claim_project_closure(project_id, self.name, now_ts=now_ts, ttl_s=ttl_s)
            if not claimed:
                owner = environment.construction.project_closure_owner(project_id, now_ts=now_ts) if hasattr(environment.construction, "project_closure_owner") else None
                self._emit_event(sim_state, "project_closure_commitment_deferred", {"project_id": project_id, "owner": owner, "reason": reason})
                return False
        state = self.project_closure_state
        state["active"] = True
        state["project_id"] = project_id
        state["commit_until"] = max(float(state.get("commit_until", 0.0) or 0.0), now_ts + max(3.0, float(ttl_s)))
        state["blocked_count"] = 0
        state["repair_mode"] = False
        state["repair_blocker_signature"] = None
        state["repair_unchanged_count"] = 0
        state["repair_missing_rule_ids"] = []
        state["repair_retry_state"] = {}
        state["source_pointer"] = {}
        state["last_blocker_relevant_refresh"] = {}
        state["support_focus_state"] = {"last_signature": None, "unchanged_count": 0, "exhausted": False}
        if hasattr(environment.construction, "update_project_provenance"):
            snapshot = self._snapshot_dik_provenance(sim_state=sim_state)
            environment.construction.update_project_provenance(
                project_id,
                event="closure_assigned",
                actor=self.name,
                sim_time=now_ts,
                held_data_ids=snapshot["held_data_ids_at_build"],
                held_information_ids=snapshot["held_information_ids_at_build"],
                held_rule_ids=snapshot["held_rule_ids_at_build"],
                team_rule_snapshot_ids=snapshot["team_rule_snapshot_ids"],
            )
        self._emit_event(
            sim_state,
            "project_closure_commitment_started",
            {"project_id": project_id, "reason": reason, "commit_until": state["commit_until"], "attempt_count": int(state.get("attempt_count", 0) or 0)},
        )
        self._queue_project_state_communication_obligation(
            project_id=project_id,
            state_event="ready_for_validation",
            sim_state=sim_state,
            detail={"reason": reason, "closure_owner": self.name},
            priority="high",
        )
        self._force_recovery_pivot(
            sim_state,
            to_action=ExecutableActionType.VALIDATE_CONSTRUCTION.value,
            reason=f"closure_commitment:{reason}:{project_id}",
            ttl_s=max(4.0, float(ttl_s) * 0.7),
        )
        return True

    def _live_project_closure_commitment(self, environment, sim_state=None):
        state = self.project_closure_state
        if not state.get("active"):
            return None
        project_id = state.get("project_id")
        project = environment.construction.projects.get(project_id) if project_id else None
        now_ts = self._tracker_now(sim_state)
        if not isinstance(project, dict):
            self._clear_project_closure_commitment(sim_state=sim_state, environment=environment, reason="project_missing")
            return None
        if project.get("status") == "complete":
            self._clear_project_closure_commitment(sim_state=sim_state, environment=environment, reason="project_complete")
            return None
        if not self._project_closure_ready(project):
            self._clear_project_closure_commitment(sim_state=sim_state, environment=environment, reason=f"status_not_ready:{project.get('status')}")
            return None
        if float(state.get("commit_until", 0.0) or 0.0) < now_ts and int(state.get("attempt_count", 0) or 0) > 0:
            self._clear_project_closure_commitment(sim_state=sim_state, environment=environment, reason="commit_window_expired")
            return None
        return project_id

    def _queue_project_state_communication_obligation(
        self,
        *,
        project_id,
        state_event,
        sim_state=None,
        include_rules=None,
        detail=None,
        recipient=None,
        priority="normal",
    ):
        if not project_id:
            return
        queue = self.team_plan_state.setdefault("pending_outbound_messages", [])
        msg = {
            "type": "TPS",
            "sender": self.name,
            "recipient": recipient,
            "content": {
                "project_id": str(project_id),
                "state_event": str(state_event),
                "missing_rule_ids": sorted({normalize_rule_token(r) for r in (include_rules or []) if normalize_rule_token(r)}),
                "detail": dict(detail or {}),
            },
        }
        dedupe_key = (
            str(project_id),
            str(state_event),
            str(recipient or ""),
            tuple(msg["content"].get("missing_rule_ids", [])),
        )
        for existing in queue:
            content = existing.get("content", {}) if isinstance(existing, dict) else {}
            if not isinstance(content, dict):
                continue  # other queued message kinds (e.g. a TKRQ id list) are not project-state obligations
            existing_key = (
                str(content.get("project_id") or ""),
                str(content.get("state_event") or ""),
                str(existing.get("recipient") or ""),
                tuple(content.get("missing_rule_ids", []) or []),
            )
            if existing_key == dedupe_key:
                self._emit_event(
                    sim_state,
                    "project_state_communication_obligation_suppressed",
                    {"project_id": str(project_id), "state_event": str(state_event), "recipient": recipient, "reason": "duplicate_pending"},
                )
                return
        if priority == "high":
            queue.insert(0, msg)
        else:
            queue.append(msg)
        self._emit_event(
            sim_state,
            "project_state_communication_obligation_queued",
            {
                "project_id": str(project_id),
                "state_event": str(state_event),
                "recipient": recipient,
                "priority": priority,
                "missing_rule_ids": msg["content"].get("missing_rule_ids", []),
            },
        )

    def _intent_window_for_action(self, action_type):
        if action_type == ExecutableActionType.INSPECT_INFORMATION_SOURCE.value:
            return 10.0, "inspect_sequence"
        if action_type == ExecutableActionType.TRANSPORT_RESOURCES.value:
            return 12.0, "logistics_sequence"
        if action_type in {
            ExecutableActionType.START_CONSTRUCTION.value,
            ExecutableActionType.CONTINUE_CONSTRUCTION.value,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION.value,
            ExecutableActionType.VALIDATE_CONSTRUCTION.value,
        }:
            return 12.0, "construction_sequence"
        return 6.0, "general_sequence"

    def _sync_active_intent(self, sim_state, *, action_type, target):
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if action_type in {ExecutableActionType.WAIT.value, ExecutableActionType.REASSESS_PLAN.value, ExecutableActionType.OBSERVE_ENVIRONMENT.value}:
            return
        intent_id = f"{action_type}:{target or 'none'}"
        window_s, category = self._intent_window_for_action(action_type)
        prior = dict(self.active_intent or {})
        if prior.get("intent_id") == intent_id and now_ts < float(prior.get("min_commit_until", 0.0) or 0.0):
            self.active_intent["min_commit_until"] = max(float(prior.get("min_commit_until", 0.0) or 0.0), now_ts + (window_s * 0.35))
            self._emit_event(sim_state, "intent_extended", {"intent_id": intent_id, "target": target, "min_commit_until": self.active_intent["min_commit_until"]})
            return
        if prior.get("intent_id") and prior.get("intent_id") != intent_id and now_ts < float(prior.get("min_commit_until", 0.0) or 0.0):
            self._emit_event(sim_state, "intent_aborted", {"intent_id": prior.get("intent_id"), "target": prior.get("target"), "reason": "intent_replaced_before_commit_expired"})
        self.active_intent = {
            "intent_id": intent_id,
            "target": target,
            "started_at": now_ts,
            "min_commit_until": now_ts + window_s,
            "success_condition": "meaningful_progress_or_completion",
            "abort_conditions": ["blocker_threshold_exceeded", "target_impossible", "emergency_override"],
            "blocker_count": 0,
            "last_meaningful_progress_time": now_ts,
            "category": category,
        }
        self._emit_event(sim_state, "intent_committed", {"intent_id": intent_id, "target": target, "category": category, "min_commit_until": now_ts + window_s})

    def _normalize_packet_name(self, packet_name):
        """Map UI packet labels and aliases to canonical environment packet keys."""
        mapping = {
            "Team_Packet": "Team_Info",
            "Architect_Packet": "Architect_Info",
            "Engineer_Packet": "Engineer_Info",
            "Botanist_Packet": "Botanist_Info",
        }
        return mapping.get(packet_name, packet_name)

    def _has_packet_access(self, packet_name):
        allowed = getattr(self, "allowed_packet", None)
        if allowed is None:
            return True

        if isinstance(allowed, str):
            allowed = [allowed]

        normalized_allowed = {self._normalize_packet_name(p) for p in allowed}
        return packet_name in normalized_allowed

    @staticmethod
    def _private_role_for_packet(source_id):
        source = str(source_id or "")
        if source in {"Architect_Info", "Engineer_Info", "Botanist_Info"}:
            return source.replace("_Info", "")
        return None

    def is_generative_pilot(self):
        """True when a non-baseline controller (e.g. Local Ollama) drives this agent; the Procedural Baseline keeps its documented scaffold behavior."""
        spec = getattr(self, "controller_spec", None)
        return spec is not None and str(getattr(spec, "controller_type", "")) != "procedural_baseline"

    def source_access_blocker(self, source_id, environment):
        """Read-only: None if this agent may directly inspect `source_id`, else a blocker token. Another role's private source is
        `private_source_inaccessible` (no substitute source is ever inspected in its place)."""
        allowed, reason = self._agent_can_target_information_source(source_id, environment)
        if allowed:
            return None
        if reason in {"unknown_source", "missing_source_id"}:
            return reason
        return "private_source_inaccessible" if self._private_role_for_packet(self._normalize_packet_name(source_id)) is not None else str(reason)

    def _agent_can_target_information_source(self, source_id, environment, allow_cross_role: bool = False):
        source_id = self._normalize_packet_name(source_id)
        if not source_id:
            return False, "missing_source_id"
        if source_id not in getattr(environment, "knowledge_packets", {}):
            return False, "unknown_source"

        role_source = f"{self.role}_Info"
        if source_id == "Team_Info":
            if not self._has_packet_access(source_id):
                return False, "packet_not_in_allowed_set"
            return True, "shared_packet"
        if source_id == role_source:
            if not self._has_packet_access(source_id):
                return False, "packet_not_in_allowed_set"
            return True, "own_role_packet"

        private_role = self._private_role_for_packet(source_id)
        if private_role is not None:
            source_meta = environment.source_metadata_for_packet(source_id) if hasattr(environment, "source_metadata_for_packet") else {}
            access_scope = str(source_meta.get("access_scope") or "").strip().lower()
            role_scope = {str(r).strip().lower() for r in (source_meta.get("role_scope") or []) if str(r).strip()}
            explicit_cross_role_allowed = bool(
                access_scope in {"all", "team", str(self.role).lower()}
                or role_scope.intersection({"all", "team", str(self.role).lower()})
                or bool(source_meta.get("allow_cross_role"))
                or bool(source_meta.get("cross_role_allowed"))
                or bool(source_meta.get("cross_role_access"))
            )
            cross_role_allowed = bool(allow_cross_role or explicit_cross_role_allowed)
            if cross_role_allowed:
                if not self._has_packet_access(source_id):
                    return False, "packet_not_in_allowed_set"
                return True, "explicit_cross_role_allowed"
            return False, "role_private_mismatch"

        if not self._has_packet_access(source_id):
            return False, "packet_not_in_allowed_set"
        return True, "non_private_packet"

    def _emit_source_filter_event_once(self, sim_state, event_name, source_id, reason, *, min_interval_s=8.0):
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        key = (str(event_name), str(source_id), str(reason))
        last_ts = float(self.source_filter_event_state.get(key, -9999.0) or -9999.0)
        if (now_ts - last_ts) < float(min_interval_s):
            return
        self.source_filter_event_state[key] = now_ts
        self._emit_event(
            sim_state,
            event_name,
            {
                "agent": self.name,
                "agent_role": self.role,
                "source_id": source_id,
                "reason": reason,
                "cross_role_allowed": False,
            },
        )

    def _choose_info_target(self, environment):
        """Select an information interaction target using soft role-aware scoring."""
        candidates = []
        for packet_name in environment.knowledge_packets.keys():
            if not self._has_packet_access(packet_name):
                continue

            target = environment.get_interaction_target_position(packet_name, from_position=self.position)
            if target is None:
                continue

            distance = math.hypot(target[0] - self.position[0], target[1] - self.position[1])
            score = -distance
            if packet_name == f"{self.role}_Info":
                score += 2.0
            if packet_name == "Team_Info":
                score += 1.5

            candidates.append((score, packet_name, target))

        if not candidates:
            return self.position

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[0]
        self.activity_log.append(f"Selected info target {chosen[1]} (score={chosen[0]:.2f})")
        return chosen[2]

    def _set_status(self, message, log_activity=True):
        self.status_last_action = message
        if log_activity:
            self.activity_log.append(message)

    def get_control_state_snapshot(self):
        control = dict(self.control_state or {})
        snapshot = dict(control.get("last_policy_snapshot") or {})
        top_features = dict(snapshot.get("top_features") or control.get("last_transition_features") or {})
        method_state = dict(control.get("method_state") or {})
        return {
            "mode": str(control.get("mode") or "BOOTSTRAP"),
            "previous_mode": control.get("previous_mode"),
            "mode_dwell_steps": int(control.get("mode_dwell_steps", 0) or 0),
            "last_transition_reason": str(control.get("last_transition_reason") or "none"),
            "last_transition_features": dict(control.get("last_transition_features") or {}),
            "recovery_active": bool(control.get("recovery_active")),
            "top_features": top_features,
            "policy_snapshot": snapshot,
            "mode_history": list(control.get("mode_history", [])),
            "transition_history": list(control.get("transition_history", [])),
            "method_state": method_state,
        }

    def _sync_method_state_from_control(self):
        method_state = dict((self.control_state or {}).get("method_state") or {})
        self.active_method_id = method_state.get("active_method_id")
        self.active_method_instance = method_state.get("active_method_instance")
        self.active_method_step = method_state.get("active_method_step")
        self.method_started_tick = method_state.get("method_started_tick")
        self.step_started_tick = method_state.get("step_started_tick")
        self.step_retry_count = int(method_state.get("step_retry_count", 0) or 0)
        self.recent_step_outcomes = list(method_state.get("recent_step_outcomes", []))[-8:]
        self.method_history = list(method_state.get("method_history", []))[-12:]
        self.method_transition_history = list(method_state.get("method_transition_history", []))[-12:]
        self.abandoned_methods = list(method_state.get("abandoned_methods", []))[-8:]
        self.method_cooldowns = dict(method_state.get("method_cooldowns", {}))
        self.source_cooldowns = dict(method_state.get("source_cooldowns", {}))
        self.source_exhaustion = dict(method_state.get("source_exhaustion", {}))
        self.last_method_switch_reason = method_state.get("last_method_switch_reason")

    def _is_sync_llm_pilot(self, sim_state=None):
        """True when this agent's Pilot is a synchronous generative controller (Local Ollama): decided in the Pilot path, never through the
        async planner / DIK-integration / bootstrap-fallback machinery, and never rewritten by Mecha scaffolds."""
        if sim_state is None or not hasattr(sim_state, "get_agent_brain_runtime"):
            return False
        adapter = (sim_state.get_agent_brain_runtime(self) or {}).get("adapter")
        return bool(getattr(adapter, "synchronous_llm_pilot", False))

    def _is_rule_brain_runtime(self, sim_state=None):
        if sim_state is None:
            return False
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {}
        configured = str(runtime.get("configured_backend", getattr(sim_state, "configured_brain_backend", "rule_brain")) or "rule_brain").lower()
        effective = str(runtime.get("effective_backend", getattr(sim_state, "effective_brain_backend", configured)) or configured).lower()
        return configured == "rule_brain" or effective == "rule_brain"

    def _controller_allows_inspect_execution(self):
        step = str(self.active_method_step or "")
        if step in {"inspect_shared_source", "inspect_role_source"}:
            return True
        for action in self.active_actions:
            if action.get("decision_action") == ExecutableActionType.INSPECT_INFORMATION_SOURCE.value:
                return True
        return False

    def _apply_secondary_rule_inference(self, sim_state=None, trigger_source=None):
        known_info = list(self.mental_model["information"])
        if not known_info:
            return

        candidate_tags = {}
        for info in known_info:
            for tag in info.tags:
                candidate_tags.setdefault(tag, []).append(info)

        for tag, group in candidate_tags.items():
            if len(group) < 2:
                continue
            infer_base = max(
                self._hook_value("dik_update", "transform_information_to_knowledge", "success_probability", default=0.5),
                self._trait_value("rule_accuracy"),
            )
            infer_prob = 0.35 + 0.6 * infer_base
            if self._rng.random() < infer_prob:
                before_rules = len(self.mental_model["knowledge"].rules)
                self.mental_model["knowledge"].try_infer_rules(group, agent_name=self.name)
                after_rules = len(self.mental_model["knowledge"].rules)
                if after_rules > before_rules:
                    self.last_dik_change_time = getattr(self, "current_time", 0.0)
                    self.activity_log.append(f"Inferred rule from tag [{tag}] (p={infer_prob:.2f})")
                    if sim_state is not None:
                        self._emit_event(
                            sim_state,
                            "secondary_rule_inference_succeeded",
                            {
                                "trigger_source": trigger_source,
                                "tag": tag,
                                "group_size": len(group),
                                "inference_probability": infer_prob,
                            },
                        )

    def _trigger_epistemic_update_pipeline(
        self,
        *,
        sim_state=None,
        trigger_source=None,
        relevant_project_ids=None,
        blocker_relevant=False,
    ):
        trigger = str(trigger_source or "").strip()
        if not trigger:
            return
        before_rule_ids = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        before_info_ids = {i.id for i in self.mental_model["information"]}
        before_data_ids = {d.id for d in self.mental_model["data"]}
        self._apply_task_derivations(sim_state=sim_state, trigger_source=trigger_source)
        self._apply_secondary_rule_inference(sim_state=sim_state, trigger_source=trigger_source)
        after_rule_ids = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        after_info_ids = {i.id for i in self.mental_model["information"]}
        after_data_ids = {d.id for d in self.mental_model["data"]}
        if sim_state is not None:
            self._refresh_relevant_project_state_after_dik_change(
                sim_state=sim_state,
                trigger_source=trigger,
                changed_rule_ids=after_rule_ids - before_rule_ids,
                changed_information_ids=after_info_ids - before_info_ids,
                changed_data_ids=after_data_ids - before_data_ids,
                relevant_project_ids=relevant_project_ids,
                blocker_relevant=blocker_relevant,
            )

    def _refresh_relevant_project_state_after_dik_change(
        self,
        *,
        sim_state,
        trigger_source=None,
        changed_rule_ids=None,
        changed_information_ids=None,
        changed_data_ids=None,
        relevant_project_ids=None,
        blocker_relevant=False,
    ):
        self._recompute_project_state_after_dik_change(
            sim_state=sim_state,
            trigger_source=trigger_source,
            changed_rule_ids=changed_rule_ids,
            changed_information_ids=changed_information_ids,
            changed_data_ids=changed_data_ids,
            relevant_project_ids_hint=relevant_project_ids,
            blocker_relevant=blocker_relevant,
        )

    def _derive_named_rule_precursor_blockers(self, missing_rule_ids, *, sim_state=None):
        blockers = []
        if not missing_rule_ids or not getattr(self, "task_model", None):
            return blockers
        info_ids, rule_ids = self._effective_knowledge_for_readiness(sim_state=sim_state)
        for rid in [normalize_rule_token(r) for r in list(missing_rule_ids or []) if normalize_rule_token(r)]:
            rule = self.task_model.rules.get(rid) if getattr(self.task_model, "rules", None) else None
            if rule is None:
                blockers.append(f"missing_expected_rule_precursor:{rid}:no_rule_binding_after_refresh")
                continue
            required_info = [str(i) for i in list(getattr(rule, "required_information", []) or []) if str(i)]
            missing_info = [iid for iid in required_info if iid not in info_ids]
            if missing_info:
                blockers.append(f"missing_expected_rule_precursor:{rid}:missing_info:{missing_info[0]}")
                continue
            required_rules = [normalize_rule_token(r) for r in list(getattr(rule, "required_knowledge", []) or []) if normalize_rule_token(r)]
            missing_rules = [rr for rr in required_rules if rr not in rule_ids]
            if missing_rules:
                blockers.append(f"missing_expected_rule_precursor:{rid}:missing_rule:{missing_rules[0]}")
                continue
            blockers.append(f"missing_expected_rule_precursor:{rid}:derivation_pending")
        return sorted(set(blockers))

    def _bind_named_rule_blockers_after_refresh(self, project_id, closure_blockers, *, sim_state=None):
        blockers = {str(b) for b in list(closure_blockers or []) if str(b)}
        named_missing_rules = sorted(
            {
                normalize_rule_token(str(token).split(":", 1)[1])
                for token in blockers
                if str(token).startswith("missing_expected_rule:")
                and normalize_rule_token(str(token).split(":", 1)[1])
            }
        )
        if not named_missing_rules:
            return sorted(blockers), {"status": "no_named_missing_rules", "missing_rule_ids": []}
        has_match, missing_rules_after = self._construction_rule_match(project_id, sim_state=sim_state, include_team=True)
        missing_rules_after = [normalize_rule_token(r) for r in (missing_rules_after or []) if normalize_rule_token(r)]
        missing_set = set(missing_rules_after)
        for rid in named_missing_rules:
            blockers.discard(f"missing_expected_rule:{rid}")
        blockers.update({f"missing_expected_rule:{rid}" for rid in missing_rules_after})
        if has_match and "missing_validation_rule_knowledge" in blockers:
            blockers.discard("missing_validation_rule_knowledge")
        precursor = []
        if missing_rules_after:
            precursor = self._derive_named_rule_precursor_blockers(missing_rules_after, sim_state=sim_state)
            blockers.update(precursor)
        status = "satisfied" if not missing_rules_after else ("shrunk" if set(named_missing_rules) != missing_set else "unchanged")
        return sorted(blockers), {"status": status, "missing_rule_ids": sorted(missing_set), "precursor_blockers": precursor}

    def _recompute_project_state_after_dik_change(
        self,
        *,
        sim_state=None,
        trigger_source=None,
        changed_rule_ids=None,
        changed_information_ids=None,
        changed_data_ids=None,
        relevant_project_ids_hint=None,
        blocker_relevant=False,
    ):
        if sim_state is None or not hasattr(sim_state, "environment"):
            return
        environment = sim_state.environment
        changed_rule_ids = {normalize_rule_token(r) for r in (changed_rule_ids or set()) if normalize_rule_token(r)}
        changed_information_ids = {str(i) for i in (changed_information_ids or set()) if str(i)}
        changed_data_ids = {str(d) for d in (changed_data_ids or set()) if str(d)}

        closure_project_id = self.project_closure_state.get("project_id") if self.project_closure_state.get("active") else None
        closure_blockers = set()
        closure_repair_changed = False
        closure_repair_stalled = False
        closure_unblocked = False
        named_rule_binding = {"status": "not_applicable", "missing_rule_ids": []}
        if closure_project_id:
            self._refresh_construction_provenance(environment, closure_project_id, sim_state=sim_state, event="dik_refresh")
        if closure_project_id:
            closure_decision = BrainDecision(
                selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                target_id=closure_project_id,
                confidence=0.8,
            )
            closure_blockers_list, _ = self._construction_action_blockers(
                closure_decision,
                {"type": "idle", "decision_action": ExecutableActionType.VALIDATE_CONSTRUCTION.value, "project_id": closure_project_id},
                environment,
                sim_state=sim_state,
            )
            rebound_blockers, binding_summary = self._bind_named_rule_blockers_after_refresh(
                closure_project_id,
                closure_blockers_list or [],
                sim_state=sim_state,
            )
            closure_blockers = set(rebound_blockers)
            named_rule_binding = dict(binding_summary or {})
            if named_rule_binding.get("status") in {"shrunk", "satisfied"}:
                self._emit_event(
                    sim_state,
                    "closure_named_rule_binding_refreshed",
                    {
                        "project_id": closure_project_id,
                        "trigger_source": trigger_source,
                        "status": named_rule_binding.get("status"),
                        "missing_rule_ids": list(named_rule_binding.get("missing_rule_ids") or []),
                        "precursor_blockers": list(named_rule_binding.get("precursor_blockers") or []),
                    },
                )
            classified = self._classify_validation_blockers(closure_blockers)
            epistemic_blockers = list(classified.get("epistemic_blockers", []))
            if epistemic_blockers:
                repair_update = self._update_closure_repair_state(
                    closure_project_id,
                    epistemic_blockers,
                    environment,
                    sim_state=sim_state,
                    origin="dik_update",
                )
                closure_repair_changed = bool(repair_update.get("changed"))
                closure_repair_stalled = bool(repair_update.get("stalled"))
            elif self.project_closure_state.get("repair_mode"):
                self.project_closure_state["repair_mode"] = False
                self.project_closure_state["repair_blocker_signature"] = None
                self.project_closure_state["repair_unchanged_count"] = 0
                self.project_closure_state["repair_missing_rule_ids"] = []
                closure_unblocked = True
                self._emit_event(
                    sim_state,
                    "closure_episode_returned_to_validation",
                    {"origin": "dik_update", "project_id": closure_project_id, "trigger_source": trigger_source},
                )

        readiness_before = set(self.last_build_blockers or [])
        readiness_after = set(self._build_readiness_blockers(environment, sim_state=sim_state))
        readiness_changed = readiness_before != readiness_after
        self.last_build_blockers = sorted(readiness_after)
        self.last_build_readiness = self._build_readiness_score()

        relevant_project_ids = {str(pid) for pid in (relevant_project_ids_hint or set()) if str(pid)}
        if closure_project_id:
            relevant_project_ids.add(str(closure_project_id))
        build_selection = self._select_build_target(
            environment,
            require_readiness=False,
            include_project=True,
            sim_state=sim_state,
        )
        if isinstance(build_selection, dict) and build_selection.get("project_id"):
            relevant_project_ids.add(str(build_selection.get("project_id")))
        for project_id in list(relevant_project_ids):
            self._refresh_construction_provenance(environment, project_id, sim_state=sim_state, event="dik_refresh")

        self._emit_event(
            sim_state,
            "project_state_recomputed_after_dik_change",
            {
                "trigger_source": trigger_source,
                "blocker_relevant": bool(blocker_relevant),
                "changed_rule_ids": [self._compact_id(r) for r in sorted(changed_rule_ids)],
                "changed_information_ids": sorted(changed_information_ids),
                "changed_data_ids": sorted(changed_data_ids),
                "readiness_changed": readiness_changed,
                "readiness_unlocked": not readiness_after,
                "readiness_blockers": sorted(readiness_after),
                "closure_project_id": closure_project_id,
                "closure_blockers": sorted(closure_blockers),
                "closure_repair_changed": closure_repair_changed,
                "closure_repair_stalled": closure_repair_stalled,
                "closure_returned_to_validation": closure_unblocked,
                "closure_named_rule_binding_status": named_rule_binding.get("status"),
                "closure_missing_rule_ids_after_binding": [self._compact_id(r) for r in (named_rule_binding.get("missing_rule_ids") or [])],
            },
        )
        if not readiness_after:
            promoted = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
            if promoted.selected_action in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION, ExecutableActionType.VALIDATE_CONSTRUCTION}:
                # Information only: the readiness change makes this legal; the Pilot decides (no forced pivot).
                self._emit_event(
                    sim_state,
                    "readiness_handoff_promoted_execution",
                    {
                        "trigger_source": trigger_source,
                        "promoted_action": promoted.selected_action.value,
                        "project_id": promoted.target_id,
                    },
                )

    def get_runtime_state_snapshot(self):
        current_goals = [g for g in list(self.goal_stack or []) if isinstance(g, dict)]
        top_goals = current_goals[:3]
        control_snapshot = self.get_control_state_snapshot()
        planner_last_result = dict(self.planner_state.get("last_result") or {})
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name or self.name,
            "role": self.role,
            "control_state": control_snapshot,
            "method_state": dict(control_snapshot.get("method_state") or {}),
            "planner_state": dict(self.planner_state or {}),
            "dik_integration_state": dict(self.dik_integration_state or {}),
            "fallback_bootstrap": dict(self.fallback_bootstrap or {}),
            "inspect_session": dict(self.inspect_session or {}),
            "inspect_pursuit": dict(self.inspect_pursuit or {}),
            "transport_state": dict(self.transport_state or {}),
            "current_goal": self.goal,
            "top_goals": top_goals,
            "current_plan_id": getattr(self.current_plan, "plan_id", None),
            "current_plan_method": getattr(self.current_plan, "plan_method_id", None),
            "next_action": getattr(getattr(self.current_plan, "decision", None), "selected_action", None),
            "current_target": self.target,
            "last_status": self.status_last_action or (self.activity_log[-1] if self.activity_log else ""),
            "last_action": planner_last_result.get("next_action", {}),
        }

    def get_agent_state_summary(self):
        snapshot = self.get_runtime_state_snapshot()
        control = snapshot["control_state"]
        planner = snapshot["planner_state"]
        return {
            "identity": f"{snapshot['display_name']} ({snapshot['role']})",
            "macro_mode": control.get("mode"),
            "active_method": snapshot.get("method_state", {}).get("active_method_id"),
            "active_step": snapshot.get("method_state", {}).get("active_method_step"),
            "previous_mode": control.get("previous_mode"),
            "mode_dwell_steps": control.get("mode_dwell_steps"),
            "planner_status": planner.get("status"),
            "dik_status": snapshot["dik_integration_state"].get("status"),
            "transport_stage": snapshot["transport_state"].get("stage"),
            "inspect_state": snapshot["inspect_session"].get("state"),
            "target": snapshot.get("current_target"),
            "last_status": snapshot.get("last_status"),
        }

    def _emit_startup_once(self, sim_state, flag_name, event_type, payload=None):
        if sim_state is None:
            return
        if not self.startup_state.get(flag_name):
            self.startup_state[flag_name] = True
            self.startup_state[f"{flag_name}_time"] = float(sim_state.time)
            self._emit_event(sim_state, event_type, payload or {})

    def _fallback_bootstrap_required_sources(self):
        role_source = f"{self.role}_Info"
        allowed = getattr(self, "allowed_packet", None)
        if isinstance(allowed, str):
            allowed = [allowed]
        normalized_allowed = {self._normalize_packet_name(p) for p in (allowed or [])}
        required = ["Team_Info"]
        if (not normalized_allowed) or role_source in normalized_allowed:
            required.append(role_source)
        return required

    def activate_fallback_bootstrap(self, sim_state=None, reason="runtime_fallback"):
        required_sources = self._fallback_bootstrap_required_sources()
        if not self.fallback_bootstrap.get("active"):
            self.fallback_bootstrap.update(
                {
                    "active": True,
                    "required_sources": list(required_sources),
                    "stage": "shared",
                    "activation_reason": reason,
                    "activated_at": float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                    "completed_at": None,
                }
            )
            self._emit_event(
                sim_state,
                "fallback_bootstrap_mode_activated",
                {"reason": reason, "required_sources": list(required_sources), "left_spawn": bool(self.startup_state.get("left_spawn"))},
            )
        elif required_sources:
            merged = []
            seen = set()
            for source_id in list(self.fallback_bootstrap.get("required_sources", [])) + list(required_sources):
                if source_id in seen:
                    continue
                seen.add(source_id)
                merged.append(source_id)
            self.fallback_bootstrap["required_sources"] = merged

    def _is_source_bootstrap_satisfied(self, source_id):
        if not source_id:
            return True
        if self.source_inspection_state.get(source_id) == "inspected":
            return True
        if bool(self.source_exhaustion_state.get(source_id, {}).get("exhausted_for_acquisition", self.source_exhaustion_state.get(source_id, {}).get("exhausted"))):
            return True
        return False

    def _fallback_bootstrap_complete(self, sim_state=None):
        required_sources = list(self.fallback_bootstrap.get("required_sources", []))
        completed_all = all(self._is_source_bootstrap_satisfied(source_id) for source_id in required_sources)
        return bool(self.startup_state.get("left_spawn")) and completed_all

    def clear_planner_inflight_state(self, sim_state=None, reason="manual_reset"):
        with self._planner_future_lock:
            fut = self._planner_future
            self._planner_future = None
        if fut is not None and not fut.done():
            fut.cancel()
        if self.planner_state.get("status") == "in_flight":
            self._emit_event(
                sim_state,
                "planner_inflight_cleared",
                {"agent": self.name, "request_id": self.planner_state.get("request_id"), "reason": reason},
            )
        self.planner_state["status"] = "idle"
        self.planner_state["request_id"] = None
        self.planner_state["requested_wallclock_at"] = None
        self.planner_state["requested_at"] = None
        self.planner_state["request_tick"] = None
        self.planner_state["consecutive_inflight_skips"] = 0
        self.planner_state["blocking_sim_barrier"] = False
        self.planner_state["barrier_reason"] = None

    def planner_request_blocks_sim_time(self, sim_state=None, runtime=None):
        explicit = self.planner_cadence.planner_blocks_sim_time
        if explicit is not None:
            return bool(explicit)
        runtime = runtime or (sim_state.get_agent_brain_runtime(self) if sim_state is not None and hasattr(sim_state, "get_agent_brain_runtime") else {})
        configured_backend = str(runtime.get("configured_backend", self.brain_config.get("backend", "rule_brain")) or "rule_brain").lower()
        effective_backend = str(runtime.get("effective_backend", configured_backend) or configured_backend).lower()
        if self.planner_cadence.unrestricted_local_qwen_mode or self.planner_cadence.high_latency_local_llm_mode:
            return True
        if configured_backend in {"ollama", "ollama_local"} or effective_backend in {"ollama", "ollama_local"}:
            return True
        return False

    def _maybe_hard_demote_backend(self, sim_state, reason, activate_bootstrap=True):
        if sim_state is None or not hasattr(sim_state, "hard_demote_agent_backend"):
            return False
        allow_sticky = True
        if hasattr(sim_state, "sticky_backend_demotion_enabled"):
            allow_sticky = bool(sim_state.sticky_backend_demotion_enabled(self))
        if not allow_sticky:
            self._emit_event(
                sim_state,
                "backend_hard_demotion_skipped",
                {"agent_id": self.agent_id, "reason": str(reason), "sticky_backend_demotion_enabled": False},
            )
            return False
        return bool(sim_state.hard_demote_agent_backend(self, reason=reason, activate_bootstrap=activate_bootstrap))

    def _next_bootstrap_source(self, environment):
        stage = str(self.fallback_bootstrap.get("stage") or "shared")
        required_sources = list(self.fallback_bootstrap.get("required_sources", []))
        team_source = "Team_Info" if "Team_Info" in required_sources else None
        role_source = next((s for s in required_sources if s != "Team_Info"), None)

        if stage == "shared":
            if self._is_source_bootstrap_satisfied(team_source):
                self.fallback_bootstrap["stage"] = "role"
                stage = "role"
            elif team_source:
                legal, _ = self._agent_can_target_information_source(team_source, environment)
                if legal:
                    return team_source
                return None
            else:
                return None

        if stage == "role":
            if not role_source:
                self.fallback_bootstrap["stage"] = "complete"
                return None
            if self._is_source_bootstrap_satisfied(role_source):
                self.fallback_bootstrap["stage"] = "complete"
                return None
            legal, _ = self._agent_can_target_information_source(role_source, environment)
            if legal:
                return role_source
            return None
        if stage == "complete":
            return None

        required_sources = list(self.fallback_bootstrap.get("required_sources", []))
        for source_id in required_sources:
            legal, _ = self._agent_can_target_information_source(source_id, environment)
            if not legal:
                continue
            status = self.source_inspection_state.get(source_id)
            if status == "inspected":
                continue
            if status == "in_progress" and int(self.inspect_stall_counts.get(source_id, 0)) >= 2:
                continue
            if (
                source_id == self.source_access_state.get("source_id")
                and int(self.source_access_state.get("blocked_attempts", 0)) >= 3
            ):
                continue
            if source_id in environment.knowledge_packets:
                return source_id
        candidates = self._candidate_information_sources(environment)
        if candidates:
            return candidates[0][1]
        return None

    def _bootstrap_override_decision(self, environment, sim_state=None):
        if not self.fallback_bootstrap.get("active"):
            return None
        if self._fallback_bootstrap_complete(sim_state=sim_state):
            self.fallback_bootstrap["active"] = False
            self.fallback_bootstrap["completed_at"] = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
            self.clear_planner_inflight_state(sim_state=sim_state, reason="bootstrap_completed")
            self.current_plan = None
            self.last_planner_step = -1
            self.last_planner_time = -1.0
            self._emit_event(
                sim_state,
                "fallback_bootstrap_mode_completed",
                {"required_sources": list(self.fallback_bootstrap.get("required_sources", []))},
            )
            return None
        source_id = self._next_bootstrap_source(environment)
        if source_id:
            if isinstance(getattr(self, "post_inspect_handoff", None), dict):
                self.post_inspect_handoff["pending"] = False
            self.fallback_bootstrap["last_forced_action"] = "inspect_information_source"
            return BrainDecision(
                selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                target_id=source_id,
                reason_summary="forced mission bootstrap for fallback continuity",
                confidence=0.95,
            )
        self.fallback_bootstrap["last_forced_action"] = "observe_environment"
        return BrainDecision(
            selected_action=ExecutableActionType.OBSERVE_ENVIRONMENT,
            reason_summary="bootstrap mode awaiting source accessibility",
            confidence=0.7,
        )

    def _startup_grounding_incomplete(self):
        return not bool(self.startup_state.get("first_productive_action_started"))

    def _startup_bootstrap_guard(self, decision=None, sim_state=None):
        mode = str((self.control_state or {}).get("mode") or "BOOTSTRAP")
        if mode == "BOOTSTRAP":
            return True
        if not self._startup_grounding_incomplete():
            return False
        has_runtime_target = bool(self.target) or bool(self.current_inspect_target_id)
        has_focus = bool((self.team_plan_state or {}).get("assignment_target")) or bool(
            (self.metacognitive_state.get("project_commitment", {}) or {}).get("project_id")
        )
        decision_has_target = bool(getattr(decision, "target_id", None))
        return (not has_runtime_target) and (not has_focus) and (not decision_has_target)

    def _trait_value(self, name, default=0.5):
        value = getattr(self, name, default)
        return max(0.0, min(1.0, float(value)))

    def _hook_value(self, hook_type, hook_target, parameter, default=None):
        if default is None:
            default = 0.0 if parameter in {"utility_weight", "priority_weight", "externalization_weight", "persistence_weight", "adoption_weight", "sensitivity"} else 1.0
        return float(getattr(self, "hook_effects", {}).get((hook_type, hook_target, parameter), default))

    def _epistemic_success_probability(self, hook_target, *, base_trait="rule_accuracy", context_modifier=0.0, retry_bonus=0.0):
        hook_base = self._hook_value("dik_update", hook_target, "success_probability", default=0.5)
        trait_base = self._trait_value(base_trait, default=0.5)
        mechanism_base = (0.6 * trait_base) + (0.4 * hook_base)
        deterministic_component = 0.2 + (0.75 * mechanism_base)
        residual_noise = self._rng.uniform(-0.04, 0.04)
        probability = deterministic_component + context_modifier + retry_bonus + residual_noise
        return max(0.05, min(0.98, probability))

    def _attempt_epistemic_transition(
        self,
        *,
        hook_target,
        sim_state=None,
        event_payload=None,
        attempt_event,
        failed_event,
        context_modifier=0.0,
        retry_bonus=0.0,
    ):
        probability = self._epistemic_success_probability(
            hook_target,
            context_modifier=context_modifier,
            retry_bonus=retry_bonus,
        )
        roll = self._rng.random()
        payload = dict(event_payload or {})
        payload.update(
            {
                "hook_target": hook_target,
                "success_probability": round(probability, 4),
                "stochastic_roll": round(roll, 4),
                "context_modifier": round(context_modifier, 4),
                "retry_bonus": round(retry_bonus, 4),
            }
        )
        if sim_state is not None:
            self._emit_event(sim_state, attempt_event, payload)
        if roll <= probability:
            return True, payload
        if sim_state is not None:
            self._emit_event(sim_state, failed_event, payload)
        return False, payload

    def _derivation_context_modifier(self, derivation):
        if not getattr(self, "task_model", None):
            return 0.0
        required = set(derivation.required_inputs)
        role_scopes = set()
        for required_id in required:
            element = self.task_model.dik_elements.get(required_id)
            if element is None:
                continue
            scope = (element.role_scope or "").strip().lower()
            if scope:
                role_scopes.add(scope)
        role_key = (self.role or "").strip().lower()
        local_scopes = {"", "all", "team", "shared", role_key}
        external_role_dependencies = [scope for scope in role_scopes if scope not in local_scopes]
        if external_role_dependencies:
            return -0.08
        if "shared" in role_scopes or "team" in role_scopes:
            return -0.03
        return 0.0

    def _duration_scale(self, action_name):
        scale = self._hook_value("action_duration", action_name, "duration_scale", default=1.0)
        return max(0.2, float(scale))

    def _readiness_threshold(self):
        shift = self._hook_value("decision_threshold", "start_construction", "readiness_threshold", default=0.0)
        return max(1.0, 3.0 + shift)

    def _scaled_duration(self, base_duration, action_name):
        """Task-execution-efficiency -> action duration, applied exactly once.

        duration = task-authored base duration x the ``action_duration/duration_scale`` hook for ``action_name``.
        The hook is the only place ``build_speed`` (task_execution_efficiency) enters, via the construct->mechanism->hook
        mapping ``inverse_duration_scale`` (config/experimental/mechanism_to_hook.csv): scale = 1.5 - build_speed over
        [0.5, 1.5], so build_speed 0.5 (the neutral/reference setting) leaves the authored duration unchanged.
        (Before the hardening branch a second, independent ``1.25 - 0.75*build_speed`` factor was also applied here,
        compounding the effect and shifting the neutral point to x0.875.)
        """
        return max(0.2, round(float(base_duration) * self._duration_scale(action_name), 3))

    def _help_context_available(self, sim_state):
        if self._stalled_teammates(sim_state):
            return True
        for _teammate_name, model in self.theory_of_mind.items():
            goals = model.get("goals", [])
            if any(g in {"stalled", "idle"} for g in goals):
                return True
        return bool(sim_state and len(self.known_gaps) > 0)

    def _stalled_teammates(self, sim_state):
        if sim_state is None:
            return []
        stalled = []
        for other in getattr(sim_state, "agents", []):
            if other is self:
                continue
            action_repeats = int(getattr(other, "loop_counters", {}).get("action_repeats", 0) or 0)
            repeated_selected = int(getattr(other, "selection_loop_guard", {}).get("consecutive_count", 0) or 0)
            inspect_stalls = max([int(v or 0) for v in getattr(other, "inspect_stall_counts", {}).values()] or [0])
            if max(action_repeats, repeated_selected, inspect_stalls) >= 3:
                stalled.append(other.name)
        return stalled

    def _tom_update_success_probability(self):
        hook_base = self._hook_value("tom_update", "update_teammate_model", "success_probability", default=0.5)
        trait_base = self._trait_value("teammate_model_accuracy", default=0.5)
        return max(0.05, min(0.99, 0.15 + 0.8 * max(hook_base, trait_base)))

    def _should_apply_tom_update(self):
        return self._rng.random() <= self._tom_update_success_probability()

    def _ensure_source_state(self, environment):
        for packet_name in environment.knowledge_packets.keys():
            self.source_inspection_state.setdefault(packet_name, "unseen")
            self.source_exhaustion_state.setdefault(
                packet_name,
                {
                    "inspect_count": 0,
                    "last_dik_changed": None,
                    "no_new_dik_streak": 0,
                    "inspected": False,
                    "exhausted": False,
                    "exhausted_for_acquisition": False,
                    "revisitable_for_verification": True,
                    "last_inspected_time": None,
                },
            )
            self.source_memory_state.setdefault(
                packet_name,
                {
                    "ever_inspected": False,
                    "last_inspected_time": None,
                    "last_verified_time": None,
                    "memory_confidence": 0.0,
                    "revisit_cooldown_until": 0.0,
                    "relevant_to_current_goal": False,
                    "exhausted_for_acquisition": False,
                    "revisitable_for_verification": True,
                },
            )

    def _construction_state_signature(self, environment):
        projects = []
        construction = getattr(environment, "construction", None)
        for project_id, project in sorted((getattr(construction, "projects", {}) or {}).items()):
            projects.append(
                (
                    project_id,
                    project.get("status"),
                    int(project.get("required_resources", {}).get("bricks", 0) or 0),
                    int(project.get("delivered_resources", {}).get("bricks", 0) or 0),
                    bool(environment.construction.observed_validation_failure(project)),
                )
            )
        return tuple(projects)

    def _source_content_signature(self, environment, sim_state=None):
        """What a re-inspection could change: the DIK this agent holds, the knowledge gaps it has recognised, and the phase.

        A source is a static brief, so construction-state changes alone do not make re-reading it informative (they matter
        only through the gaps they expose). Deliberately excludes the readiness blockers (which themselves depend on
        source-memory confidence), so it can be used while refreshing that confidence without recursion or feedback.
        """
        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        phase_idx = int(getattr(environment, "current_phase_index", None) or getattr(getattr(sim_state, "environment", None), "current_phase_index", 0) or 0)
        gaps = frozenset(str(g) for g in (getattr(self, "known_gaps", None) or ()))
        return (phase_idx, hash(frozenset(data_ids)), hash(frozenset(info_ids)), hash(frozenset(knowledge_ids)), hash(gaps))

    def source_reinspection_informative(self, source_id, environment, sim_state=None, content_signature=None):
        """Read-only: could re-inspecting this source tell the agent anything new?

        False only for a source whose last inspection gained nothing (exhausted for acquisition) while the held DIK, recognised gaps
        and phase are unchanged since. Never-inspected sources, forgotten content and new gaps are informative.
        """
        exhaustion = self.source_exhaustion_state.get(source_id) or {}
        stored = exhaustion.get("exhausted_content_signature")
        if not (exhaustion.get("exhausted_for_acquisition", exhaustion.get("exhausted")) and stored is not None):
            return True
        if content_signature is None:
            content_signature = self._source_content_signature(environment, sim_state=sim_state)
        return stored != content_signature

    def _refresh_source_memory_state(self, environment, sim_state=None):
        self._ensure_source_state(environment)
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        content_signature = self._source_content_signature(environment, sim_state=sim_state)
        role_source = f"{self.role}_Info"
        project_changed = False
        current_signature = self._construction_state_signature(environment)
        if self.last_observed_construction_signature is None:
            self.last_observed_construction_signature = current_signature
        elif current_signature != self.last_observed_construction_signature:
            project_changed = True
            self.last_observed_construction_signature = current_signature

        no_progress_streak = int((getattr(self, "progress_tracker", {}) or {}).get("no_progress_streak", 0) or 0)
        contradiction_recent = any("mismatch with construction" in str(e).lower() for e in self.activity_log[-8:])
        repeated_replans = int(self.loop_counters.get("plan_repeats", 0) or 0)

        for source_id, memory in self.source_memory_state.items():
            exhaustion = self.source_exhaustion_state.get(source_id, {})
            memory["ever_inspected"] = bool(memory.get("ever_inspected") or self.source_inspection_state.get(source_id) == "inspected")
            memory["exhausted_for_acquisition"] = bool(exhaustion.get("exhausted_for_acquisition", exhaustion.get("exhausted")))
            memory["revisitable_for_verification"] = bool(
                exhaustion.get("revisitable_for_verification", True)
            )
            memory["relevant_to_current_goal"] = bool(
                source_id in {"Team_Info", role_source}
                or (source_id == role_source and self.goal)
            )
            last_checked = memory.get("last_verified_time") or memory.get("last_inspected_time")
            if last_checked is None:
                memory["memory_confidence"] = max(0.0, min(0.45, float(memory.get("memory_confidence", 0.0))))
                continue
            elapsed = max(0.0, now_ts - float(last_checked))
            decay = 0.0
            if elapsed > 90.0:
                decay += min(0.33, ((elapsed - 90.0) / 90.0) * 0.22)
            if elapsed > 150.0:
                decay += min(0.2, ((elapsed - 150.0) / 180.0) * 0.15)
            # Team-level lack of progress is a reason to doubt held content only if re-reading could change it. A source whose
            # last inspection yielded nothing new, with the held DIK / construction state / phase unchanged since, has been
            # verified: further doubt from stalled progress would pin its confidence at the floor and make no-gain
            # re-inspection permanently attractive (an absorbing loop). Any change to the signature (a new gap, forgotten or
            # newly acquired DIK, construction change) reopens the doubt; plain elapsed-time staleness above always applies.
            verified_static = bool(
                exhaustion.get("exhausted_for_acquisition", exhaustion.get("exhausted"))
                and exhaustion.get("exhausted_content_signature") is not None
                and exhaustion.get("exhausted_content_signature") == content_signature
            )
            if not verified_static:
                if no_progress_streak >= 3:
                    decay += min(0.16, 0.03 * (no_progress_streak - 2))
                if contradiction_recent:
                    decay += 0.16
                if repeated_replans >= 2:
                    decay += min(0.12, 0.04 * repeated_replans)
                if project_changed and elapsed >= 45.0 and source_id in {"Team_Info", role_source}:
                    decay += 0.12
            memory["memory_confidence"] = max(0.08, float(memory.get("memory_confidence", 0.8)) - min(0.62, decay))

    def _epistemic_sufficiency(self, environment, sim_state=None):
        self._refresh_source_memory_state(environment, sim_state=sim_state)
        role_source = f"{self.role}_Info"
        team_mem = dict(self.source_memory_state.get("Team_Info", {}))
        role_mem = dict(self.source_memory_state.get(role_source, {}))
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        no_progress_streak = int((getattr(self, "progress_tracker", {}) or {}).get("no_progress_streak", 0) or 0)
        last_progress_time = (getattr(self, "progress_tracker", {}) or {}).get("last_progress_time")
        poor_progress = bool(no_progress_streak >= 3) or (
            last_progress_time is not None and (now_ts - float(last_progress_time)) >= 120.0
        )
        team_conf = float(team_mem.get("memory_confidence", 0.0) or 0.0)
        role_conf = float(role_mem.get("memory_confidence", 0.0) or 0.0)
        team_ever = bool(team_mem.get("ever_inspected"))
        role_ever = bool(role_mem.get("ever_inspected"))
        team_elapsed = None if not team_mem.get("last_verified_time") else max(0.0, now_ts - float(team_mem.get("last_verified_time")))
        role_elapsed = None if not role_mem.get("last_verified_time") else max(0.0, now_ts - float(role_mem.get("last_verified_time")))
        stale_grounding = bool(
            (team_elapsed is not None and team_elapsed >= 130.0)
            or (role_elapsed is not None and role_elapsed >= 120.0)
            or (team_conf <= 0.38)
            or (role_conf <= 0.4)
        )
        role_missing = not role_ever
        current_project = self._select_build_target(environment, require_readiness=False, include_project=True)
        construction_state_needs_recheck = bool(
            current_project
            and (
                (self.last_construction_state_check_time and (now_ts - float(self.last_construction_state_check_time)) >= 95.0)
                or poor_progress
            )
        )
        refresh_pressure = 0.0
        if role_missing:
            refresh_pressure += 0.48
        if stale_grounding:
            refresh_pressure += 0.3
        if poor_progress:
            refresh_pressure += 0.18
        if construction_state_needs_recheck:
            refresh_pressure += 0.16
        refresh_pressure = max(0.0, min(1.0, refresh_pressure))
        score = max(0.0, min(1.0, (0.3 * team_conf) + (0.45 * role_conf) + (0.25 * (0.0 if role_missing else 1.0)) - (0.25 * refresh_pressure)))
        return {
            "team_confidence": round(team_conf, 3),
            "role_confidence": round(role_conf, 3),
            "team_inspected": team_ever,
            "role_inspected": role_ever,
            "team_staleness_s": None if team_elapsed is None else round(team_elapsed, 2),
            "role_staleness_s": None if role_elapsed is None else round(role_elapsed, 2),
            "role_missing": role_missing,
            "stale_grounding": stale_grounding,
            "poor_progress": poor_progress,
            "construction_state_needs_recheck": construction_state_needs_recheck,
            "refresh_pressure": round(refresh_pressure, 3),
            "score": round(score, 3),
            "sufficient_for_construction": score >= 0.55,
            "sufficient_for_validation": score >= 0.68 and not role_missing,
        }

    def _release_source_slot(self, environment, source_id=None, emit=False, sim_state=None, reason="released"):
        source = source_id or self.source_access_state.get("source_id")
        slot_id = self.source_access_state.get("slot_id")
        if not source or not hasattr(environment, "release_source_access_slot"):
            return
        released = environment.release_source_access_slot(source, agent_id=self.agent_id, slot_id=slot_id)
        if released and emit:
            self._emit_event(sim_state, "source_slot_released", {"source_id": source, "slot_id": slot_id, "reason": reason})
        self.source_access_state = {
            "source_id": None,
            "slot_id": None,
            "slot_position": None,
            "target_kind": None,
            "blocked_attempts": 0,
        }

    def _clear_inspect_pursuit(self, reason=None, sim_state=None, release_slot=False, environment=None):
        source_id = self.inspect_pursuit.get("source_id")
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        session_source = self.inspect_session.get("source_id")
        session_state = str(self.inspect_session.get("state") or "idle")
        abandoned_pre_start = bool(
            source_id
            and session_source == source_id
            and session_state in {"target_selected", "target_reached"}
        )
        if self.current_inspect_target_id == source_id:
            self.current_inspect_target_id = None
        if release_slot and source_id and environment is not None:
            self._release_source_slot(environment, source_id=source_id, emit=True, sim_state=sim_state, reason=reason or "pursuit_cleared")
        if abandoned_pre_start:
            self.inspect_session = {
                "source_id": None,
                "target": None,
                "state": "idle",
                "started_at": None,
                "last_updated_at": now_ts,
                "restarts": 0,
            }
            if self.source_inspection_state.get(source_id) == "in_progress":
                self.source_inspection_state[source_id] = "unseen"
            intent_id = str(self.active_intent.get("intent_id") or "")
            if intent_id.startswith(f"{ExecutableActionType.INSPECT_INFORMATION_SOURCE.value}:"):
                self._emit_event(
                    sim_state,
                    "intent_aborted",
                    {
                        "intent_id": self.active_intent.get("intent_id"),
                        "target": self.active_intent.get("target"),
                        "reason": f"inspect_pursuit_abandoned:{reason or 'cleared'}",
                    },
                )
                self.active_intent["intent_id"] = None
                self.active_intent["target"] = None
                self.active_intent["min_commit_until"] = 0.0
                self.active_intent["last_meaningful_progress_time"] = now_ts
        self.inspect_pursuit = {
            "action_type": None,
            "source_id": None,
            "slot_id": None,
            "target_position": None,
            "started_at": None,
            "expires_at": None,
            "blocked_attempts": 0,
            "no_progress_ticks": 0,
            "last_distance_to_target": None,
        }
        if source_id and sim_state is not None:
            self._emit_event(sim_state, "pursuit_abandoned", {"source_id": source_id, "reason": reason or "cleared"})

    def _reject_illegal_source_target(self, source_id, environment, sim_state=None, *, reason="role_private_mismatch", event_name="illegal_source_target_rejected_pre_execution"):
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if self.current_inspect_target_id == source_id:
            self.current_inspect_target_id = None
        if self.inspect_session.get("source_id") == source_id:
            self.inspect_session = {
                "source_id": None,
                "target": None,
                "state": "idle",
                "started_at": None,
                "last_updated_at": now_ts,
                "restarts": 0,
            }
        if self.inspect_pursuit.get("source_id") == source_id:
            self._clear_inspect_pursuit(
                reason=f"illegal_source:{reason}",
                sim_state=sim_state,
                release_slot=True,
                environment=environment,
            )
        elif self.source_access_state.get("source_id") == source_id:
            self._release_source_slot(environment, source_id=source_id, emit=True, sim_state=sim_state, reason="illegal_source_target")
        for action in self.active_actions:
            if action.get("source_target_id") == source_id:
                action["source_target_id"] = None
                action["target"] = None
        if isinstance(self.current_action, list):
            for action in self.current_action:
                if isinstance(action, dict) and action.get("source_target_id") == source_id:
                    action["source_target_id"] = None
                    action["target"] = None
        memory = self.source_memory_state.setdefault(source_id, {})
        memory["revisit_cooldown_until"] = max(float(memory.get("revisit_cooldown_until", 0.0) or 0.0), now_ts + 20.0)
        if event_name:
            self._emit_event(
                sim_state,
                event_name,
                {
                    "agent": self.name,
                    "agent_role": self.role,
                    "source_id": source_id,
                    "reason": reason,
                    "cross_role_allowed": False,
                },
            )

    def _inspect_pursuit_active_for(self, source_id, now_ts):
        if self.inspect_pursuit.get("action_type") != ExecutableActionType.INSPECT_INFORMATION_SOURCE.value:
            return False
        if self.inspect_pursuit.get("source_id") != source_id:
            return False
        expires_at = self.inspect_pursuit.get("expires_at")
        return expires_at is not None and float(expires_at) >= float(now_ts)

    def _has_live_epistemic_commitment(self, environment, sim_state=None, now_ts=None):
        now_ts = float(now_ts if now_ts is not None else getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        source_id = self.inspect_pursuit.get("source_id")
        if not source_id:
            return False, None, "no_source"
        if self.inspect_pursuit.get("action_type") != ExecutableActionType.INSPECT_INFORMATION_SOURCE.value:
            return False, None, "not_inspect_action"
        expires_at = float(self.inspect_pursuit.get("expires_at") or 0.0)
        if not expires_at or expires_at < now_ts:
            return False, source_id, "lease_expired"
        if int(self.inspect_pursuit.get("blocked_attempts", 0) or 0) >= int(self.inspect_pursuit_blocked_attempt_limit):
            return False, source_id, "blocked_threshold"
        if int(self.inspect_pursuit.get("no_progress_ticks", 0) or 0) >= int(self.inspect_pursuit_no_progress_limit):
            return False, source_id, "no_progress_threshold"
        allowed, reason = self._agent_can_target_information_source(source_id, environment)
        if not allowed:
            return False, source_id, f"illegal:{reason}"
        return True, source_id, "live"

    def _should_retarget_source_pursuit(self, current_source, candidate_source, environment, sim_state=None, now_ts=None):
        now_ts = float(now_ts if now_ts is not None else getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if not current_source or not candidate_source or current_source == candidate_source:
            return True, "same_or_missing"
        allowed, reason = self._agent_can_target_information_source(current_source, environment)
        if not allowed:
            return True, f"current_illegal:{reason}"
        current_memory = self.source_memory_state.get(current_source, {})
        current_exhausted = bool(
            self.source_exhaustion_state.get(current_source, {}).get(
                "exhausted_for_acquisition",
                self.source_exhaustion_state.get(current_source, {}).get("exhausted"),
            )
        )
        current_cooldown = float(current_memory.get("revisit_cooldown_until", 0.0) or 0.0)
        if current_exhausted and current_cooldown > now_ts:
            return True, "current_exhausted_with_cooldown"
        current_stalled = int(self.inspect_stall_counts.get(current_source, 0) or 0)
        if current_stalled >= 3:
            return True, "current_stalled"
        critical_needs = self._critical_unmet_source_targets(sim_state, environment)
        if candidate_source in critical_needs and current_source not in critical_needs:
            return True, "candidate_resolves_critical_source_blocker"
        role_source = f"{self.role}_Info"
        role_missing = bool(self._epistemic_sufficiency(environment, sim_state=sim_state).get("role_missing"))
        current_mem = self.source_memory_state.get(current_source, {})
        if (
            role_missing
            and candidate_source == role_source
            and current_source == "Team_Info"
            and bool(current_mem.get("ever_inspected"))
        ):
            return True, "candidate_restores_missing_role_grounding"
        return False, "not_materially_better"

    def _commit_inspect_pursuit(self, source_id, target_position, now_ts, slot_id=None, sim_state=None):
        self.inspect_pursuit.update(
            {
                "action_type": ExecutableActionType.INSPECT_INFORMATION_SOURCE.value,
                "source_id": source_id,
                "slot_id": slot_id,
                "target_position": target_position,
                "started_at": float(now_ts),
                "expires_at": float(now_ts) + float(self.inspect_pursuit_lease_seconds),
                "blocked_attempts": 0,
                "no_progress_ticks": 0,
                "last_distance_to_target": None,
            }
        )
        if sim_state is not None:
            self._emit_event(
                sim_state,
                "pursuit_committed",
                {
                    "source_id": source_id,
                    "target": target_position,
                    "slot_id": slot_id,
                    "lease_seconds": self.inspect_pursuit_lease_seconds,
                    "expires_at": self.inspect_pursuit.get("expires_at"),
                },
            )

    def _mark_inspect_pursuit_progress(self, source_id, distance, sim_state=None):
        if self.inspect_pursuit.get("source_id") != source_id:
            return
        previous = self.inspect_pursuit.get("last_distance_to_target")
        if previous is not None and distance <= (float(previous) - 0.05):
            self.inspect_pursuit["no_progress_ticks"] = 0
            if sim_state is not None:
                self._emit_event(
                    sim_state,
                    "pursuit_progressed",
                    {"source_id": source_id, "last_distance": round(float(previous), 4), "distance": round(float(distance), 4)},
                )
        elif previous is not None:
            self.inspect_pursuit["no_progress_ticks"] = int(self.inspect_pursuit.get("no_progress_ticks", 0)) + 1
        self.inspect_pursuit["last_distance_to_target"] = float(distance)

    def _expire_or_stall_inspect_pursuit(self, source_id, now_ts, sim_state=None, environment=None, reason_hint=None):
        if self.inspect_pursuit.get("source_id") != source_id:
            return False
        expires_at = float(self.inspect_pursuit.get("expires_at") or 0.0)
        if expires_at and float(now_ts) > expires_at:
            self._emit_event(sim_state, "pursuit_expired", {"source_id": source_id, "expires_at": expires_at, "now": float(now_ts)})
            self.inspect_stall_counts[source_id] = self.inspect_stall_counts.get(source_id, 0) + 1
            self._clear_inspect_pursuit(reason="lease_expired", sim_state=sim_state, release_slot=True, environment=environment)
            return True
        blocked_attempts = int(self.inspect_pursuit.get("blocked_attempts", 0))
        no_progress = int(self.inspect_pursuit.get("no_progress_ticks", 0))
        if blocked_attempts >= int(self.inspect_pursuit_blocked_attempt_limit) or no_progress >= int(self.inspect_pursuit_no_progress_limit):
            reason = reason_hint or ("blocked_threshold" if blocked_attempts >= int(self.inspect_pursuit_blocked_attempt_limit) else "no_progress_threshold")
            self._emit_event(
                sim_state,
                "pursuit_stalled",
                {
                    "source_id": source_id,
                    "blocked_attempts": blocked_attempts,
                    "no_progress_ticks": no_progress,
                    "reason": reason,
                },
            )
            self.inspect_stall_counts[source_id] = self.inspect_stall_counts.get(source_id, 0) + 1
            self._clear_inspect_pursuit(reason=reason, sim_state=sim_state, release_slot=True, environment=environment)
            return True
        return False

    def _select_source_access_target(self, environment, source_id, sim_state=None):
        if not hasattr(environment, "select_source_access_point"):
            point = environment.get_interaction_target_position(source_id, from_position=self.position)
            return {"kind": "slot", "slot_id": None, "position": point, "reason": "legacy_selection"} if point is not None else None
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        slot_state = self.blocked_source_slot_state.get(source_id, {})
        active_blocked = {
            slot_id
            for slot_id, expires_at in slot_state.items()
            if float(expires_at or 0.0) > now_ts
        }
        if slot_state:
            self.blocked_source_slot_state[source_id] = {slot_id: exp for slot_id, exp in slot_state.items() if float(exp or 0.0) > now_ts}
        selection = environment.select_source_access_point(
            source_id,
            agent_id=self.agent_id,
            from_position=self.position,
            avoid_slot_ids=active_blocked,
        )
        if selection is None:
            return None
        slot_id = selection.get("slot_id")
        position = selection.get("position")
        kind = selection.get("kind")
        self.source_access_state.update(
            {
                "source_id": source_id,
                "slot_id": slot_id,
                "slot_position": position,
                "target_kind": kind,
            }
        )
        self._emit_event(sim_state, "source_slot_selected", {"source_id": source_id, "slot_id": slot_id, "target_kind": kind, "selection_reason": selection.get("reason")})
        if kind == "slot":
            self._emit_event(sim_state, "source_slot_reserved", {"source_id": source_id, "slot_id": slot_id})
        else:
            self._emit_event(sim_state, "source_access_queue_wait", {"source_id": source_id, "slot_id": slot_id, "queue_index": selection.get("queue_index", 1)})
        if active_blocked and slot_id is not None and str(slot_id) not in {str(s) for s in active_blocked}:
            self._emit_event(
                sim_state,
                "source_alternate_slot_selected_after_blocked_zone",
                {"source_id": source_id, "slot_id": slot_id, "blocked_slot_count": len(active_blocked)},
            )
        return selection

    def _register_blocked_zone_failure(self, target, sim_state=None, environment=None):
        source_id = self.current_inspect_target_id
        slot_id = self.source_access_state.get("slot_id")
        if not source_id or slot_id is None:
            self.blocked_zone_recovery["consecutive_failures"] = 0
            return
        signature = (source_id, str(slot_id), round(float(target[0]), 3), round(float(target[1]), 3))
        active_sig = self.blocked_zone_recovery.get("active_target")
        if active_sig == signature:
            self.blocked_zone_recovery["consecutive_failures"] = int(self.blocked_zone_recovery.get("consecutive_failures", 0)) + 1
        else:
            self.blocked_zone_recovery["active_source_id"] = source_id
            self.blocked_zone_recovery["active_slot_id"] = str(slot_id)
            self.blocked_zone_recovery["active_target"] = signature
            self.blocked_zone_recovery["consecutive_failures"] = 1
        failures = int(self.blocked_zone_recovery.get("consecutive_failures", 0))
        threshold = int(self.blocked_zone_recovery.get("threshold", 3))
        if failures < threshold:
            return

        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        cooldown_s = float(self.blocked_zone_recovery.get("slot_cooldown_s", 10.0))
        expires_at = now_ts + max(0.0, cooldown_s)
        self.blocked_source_slot_state.setdefault(source_id, {})[str(slot_id)] = expires_at
        self._emit_event(
            sim_state,
            "movement_target_temporarily_blacklisted",
            {"source_id": source_id, "slot_id": slot_id, "target": target, "cooldown_until": expires_at, "failures": failures},
        )

        if environment is not None and hasattr(environment, "invalidate_path_cache_entry"):
            if environment.invalidate_path_cache_entry(self.position, target, mode=self.navigation.get("path_mode", "grid_astar")):
                self._emit_event(
                    sim_state,
                    "movement_cached_path_invalidated_after_blocked_zone",
                    {"source_id": source_id, "slot_id": slot_id, "target": target},
                )
        self.navigation["active_path"] = []
        self.navigation["path_target"] = None
        self.navigation["path_index"] = 0

        self._emit_event(
            sim_state,
            "movement_retarget_after_repeated_blocked_zone",
            {"source_id": source_id, "slot_id": slot_id, "target": target, "failures": failures},
        )
        self._clear_inspect_pursuit(
            reason="repeated_blocked_zone_target",
            sim_state=sim_state,
            release_slot=True,
            environment=environment,
        )
        self.target = None
        self.blocked_zone_recovery["consecutive_failures"] = 0

    def _critical_unmet_source_targets(self, sim_state, environment):
        audit = getattr(sim_state, "runtime_witness_audit", None)
        if audit is None:
            return {}
        role_source = f"{self.role}_Info"
        role_memory = self.source_memory_state.get(role_source, {})
        team_memory = self.source_memory_state.get("Team_Info", {})
        role_missing = (
            role_source in environment.knowledge_packets
            and self._has_packet_access(role_source)
            and not bool(role_memory.get("ever_inspected"))
        )
        team_already_inspected = bool(team_memory.get("ever_inspected"))
        priorities = {}
        for target in getattr(audit, "targets", {}).values():
            steps = target.get("ordered_witness_steps", [])
            first_pending = next((s for s in steps if getattr(s, "status", None) != "completed"), None)
            if first_pending is None or not str(first_pending.raw_step).startswith("source_access:"):
                continue
            source_ref = str(first_pending.raw_step).split(":", 1)[1]
            packet_name = environment.source_packet_name_map.get(source_ref, source_ref)
            if packet_name not in environment.knowledge_packets:
                continue
            allowed, reason = self._agent_can_target_information_source(packet_name, environment)
            if not allowed:
                self._emit_source_filter_event_once(
                    sim_state,
                    "critical_source_filtered_role_private",
                    packet_name,
                    reason,
                )
                continue
            if (
                packet_name == "Team_Info"
                and role_missing
                and team_already_inspected
            ):
                # Treat shared-source verification revisits as lower urgency while role grounding is still missing.
                continue
            priorities[packet_name] = max(priorities.get(packet_name, 0), 1)
        return priorities

    def _candidate_information_sources(self, environment, sim_state=None):
        self._refresh_source_memory_state(environment, sim_state=sim_state)
        critical_needs = self._critical_unmet_source_targets(sim_state, environment)
        top_goal = next((g for g in self.goal_stack if g.get("status") in {"active", "queued", "candidate"}), self.goal_stack[0] if self.goal_stack else {})
        goal_text = str(top_goal.get("goal") or top_goal.get("goal_id") or "").lower()
        role_source = f"{self.role}_Info"
        epistemic = self._epistemic_sufficiency(environment, sim_state=sim_state)
        missing_baseline_sources = {
            source_id
            for source_id in ("Team_Info", role_source)
            if source_id in environment.knowledge_packets
            and self._has_packet_access(source_id)
            and not bool(self.source_memory_state.get(source_id, {}).get("ever_inspected"))
        }
        info_pressure = float(min(3.0, len(critical_needs) + len(missing_baseline_sources)))
        candidates = []
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        for packet_name in environment.knowledge_packets.keys():
            allowed, reason = self._agent_can_target_information_source(packet_name, environment)
            if not allowed:
                self._emit_source_filter_event_once(
                    sim_state,
                    "information_source_candidate_filtered",
                    packet_name,
                    reason,
                )
                continue
            point = environment.get_interaction_target_position(packet_name, from_position=self.position)
            if point is None:
                continue

            status = self.source_inspection_state.get(packet_name, "unseen")
            stalled = self.inspect_stall_counts.get(packet_name, 0)
            score = 0.0
            if status == "unseen":
                score += 5.0
            elif status == "revisitable_due_to_gap":
                score += 4.0
            elif status == "in_progress":
                score += 2.0
            elif status == "inspected":
                score -= 4.0
            exhaustion = self.source_exhaustion_state.get(packet_name, {})
            memory = self.source_memory_state.get(packet_name, {})
            exhausted_for_acquisition = bool(exhaustion.get("exhausted_for_acquisition", exhaustion.get("exhausted")))
            if exhausted_for_acquisition and not memory.get("revisitable_for_verification", True):
                score -= 6.0
            no_new_streak = int(exhaustion.get("no_new_dik_streak", 0) or 0)
            score -= min(2.0, 0.7 * no_new_streak)
            if packet_name in critical_needs:
                score += 5.0 + (0.85 * info_pressure)
            if packet_name in missing_baseline_sources:
                score += 2.6 + (0.65 * info_pressure)
            if packet_name == role_source and not memory.get("ever_inspected"):
                score += 4.4
            last_verified = memory.get("last_verified_time") or memory.get("last_inspected_time")
            staleness = 0.0 if last_verified is None else max(0.0, now_ts - float(last_verified))
            if staleness >= 95.0 and memory.get("revisitable_for_verification", True):
                score += min(3.2, 1.1 + ((staleness - 95.0) / 120.0))
            score += 2.2 * float(epistemic.get("refresh_pressure", 0.0))
            if packet_name in {"Team_Info", role_source} and epistemic.get("construction_state_needs_recheck"):
                score += 0.85
            if packet_name == f"{self.role}_Info":
                score += 1.5
            if packet_name == "Team_Info":
                score += 1.0
                team_cooldown_ready = float(memory.get("revisit_cooldown_until", 0.0) or 0.0) <= now_ts
                role_missing = bool(epistemic.get("role_missing"))
                role_unseen = not bool(self.source_memory_state.get(role_source, {}).get("ever_inspected"))
                if bool(memory.get("ever_inspected")) and exhausted_for_acquisition:
                    score -= 2.4
                    if role_missing or role_unseen:
                        score -= 2.2
                    if not team_cooldown_ready and no_new_streak >= 1:
                        score -= 1.6
            if packet_name == "Team_Info" and exhausted_for_acquisition and no_new_streak >= 2:
                score -= 2.8
            if self.role == "Architect" and packet_name == "Architect_Info" and any(k in goal_text for k in {"shelter", "build", "construction"}):
                score += 2.2
            if self.role == "Engineer" and packet_name == "Engineer_Info" and any(k in goal_text for k in {"water", "power", "connectivity", "logistics"}):
                score += 2.2
            if self.role == "Botanist" and packet_name == "Botanist_Info" and any(k in goal_text for k in {"food", "greenhouse", "sustain"}):
                score += 2.2
            score -= stalled * 1.5
            score -= math.hypot(point[0] - self.position[0], point[1] - self.position[1]) * 0.2
            candidates.append((score, packet_name, point, status, stalled, bool(packet_name in critical_needs), exhausted_for_acquisition, no_new_streak))

        candidates.sort(key=lambda c: c[0], reverse=True)
        return candidates

    def _resolve_inspect_target(self, decision, environment, sim_state=None):
        self._ensure_source_state(environment)
        explicit_target = decision.target_id
        requested_target_id = explicit_target
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        closure_pointer = None
        closure_project_id = self.project_closure_state.get("project_id") if self.project_closure_state.get("active") else None
        hard_pointed_obligation = False
        if closure_project_id and self.project_closure_state.get("repair_mode"):
            # A teammate-pointed closure source is information / an obligation the Pilot may act on. It no longer REPLACES the Pilot's own
            # INSPECT target here (that changed which source the Pilot chose); it is reported, and the Pilot's target stands.
            pointer = self._active_closure_source_pointer(project_id=closure_project_id, sim_state=sim_state)
            if pointer and pointer.get("source_id") and str(pointer.get("source_id")) != str(explicit_target):
                self._emit_event(sim_state, "closure_source_pointer_not_applied", {"project_id": closure_project_id, "pointed_source_id": pointer.get("source_id"), "pilot_target_id": explicit_target})
        self._emit_event(sim_state, "target_resolution_started", {"target_type": "information_source", "requested_target_id": explicit_target})
        rerank_explicit_target = False
        explicit_retarget_reason = None
        if explicit_target:
            explicit_allowed, explicit_reason = self._agent_can_target_information_source(explicit_target, environment)
            if not explicit_allowed and explicit_reason in {"packet_not_in_allowed_set", "role_private_mismatch"}:
                # An inaccessible (private) source: no substitute source is inspected (legality is controller-neutral; the ActionGate normally
                # refuses this before translation).
                self._reject_illegal_source_target(explicit_target, environment, sim_state=sim_state, reason=explicit_reason)
                self._set_status(f"Inspect target {explicit_target} is not accessible to this agent ({explicit_reason}); nothing was inspected in its place")
                self._emit_event(sim_state, "target_resolution_failed", {"target_type": "information_source", "failure_category": "private_source_inaccessible", "requested_target_id": explicit_target, "reason": explicit_reason})
                return None, None
            elif not explicit_allowed:
                # Not a real source id (unknown / missing): a malformed reference, normalised like a missing target (nothing was denied to the Pilot).
                self._reject_illegal_source_target(explicit_target, environment, sim_state=sim_state, reason=explicit_reason, event_name=None)
                explicit_target = None
            else:
                source_mem = self.source_memory_state.get(explicit_target, {})
                exhausted = bool(
                    self.source_exhaustion_state.get(explicit_target, {}).get(
                        "exhausted_for_acquisition",
                        self.source_exhaustion_state.get(explicit_target, {}).get("exhausted"),
                    )
                )
                revisitable = bool(source_mem.get("revisitable_for_verification", True))
                cooldown_ready = float(source_mem.get("revisit_cooldown_until", 0.0) or 0.0) <= now_ts
                if hard_pointed_obligation:
                    selection = self._select_source_access_target(environment, explicit_target, sim_state=sim_state)
                    if selection is not None and selection.get("position") is not None:
                        self._set_status(f"Pointed inspect target selected: {explicit_target}")
                        self._emit_event(
                            sim_state,
                            "target_resolved",
                            {
                                "target_type": "information_source",
                                "target_id": explicit_target,
                                "candidate_count": 1,
                                "resolution_mode": "hard_pointed_obligation",
                            },
                        )
                        return explicit_target, selection.get("position")
                    self._emit_event(
                        sim_state,
                        "pointed_source_obligation_deferred",
                        {
                            "project_id": closure_project_id,
                            "blocker_signature": str((closure_pointer or {}).get("blocker_signature") or ""),
                            "source_id": explicit_target,
                            "reason": "source_unreachable_this_tick",
                        },
                    )
                    return explicit_target, None
                # The Pilot chose a legal source. Revisit cooldown, exhaustion and "dependency unchanged" are stated as facts (events) but they do NOT
                # replace the Pilot's target: the named source is the one executed. (They may shape which affordances are offered BEFORE the choice.)
                if not cooldown_ready:
                    self._emit_event(sim_state, "source_revisit_noted", {"source_id": explicit_target, "reason": "revisit_cooldown_active", "cooldown_until": float(source_mem.get("revisit_cooldown_until", 0.0) or 0.0), "substituted": False})
                elif self._source_exhausted_without_dependency_change(explicit_target, environment, sim_state=sim_state):
                    self._emit_event(sim_state, "source_revisit_noted", {"source_id": explicit_target, "reason": "source_exhausted_dependency_unchanged", "substituted": False})
                elif exhausted and not revisitable:
                    self._emit_event(sim_state, "source_revisit_noted", {"source_id": explicit_target, "reason": "source_exhausted_for_agent", "substituted": False})
                selection = self._select_source_access_target(environment, explicit_target, sim_state=sim_state)
                if selection is not None and selection.get("position") is not None:
                    self._set_status(f"Inspect target selected: {explicit_target}")
                    self._emit_event(sim_state, "target_resolved", {"target_type": "information_source", "target_id": explicit_target, "candidate_count": 1})
                    return explicit_target, selection.get("position")
                # No usable access point for the named source right now: the action is reported as unresolved. No other source is inspected in its place.
                self._set_status(f"Inspect target {explicit_target} has no usable access point right now; nothing was inspected in its place")
                self._emit_event(sim_state, "target_resolution_failed", {"target_type": "information_source", "failure_category": "source_access_point_unavailable", "requested_target_id": explicit_target})
                return None, None

        candidates = self._candidate_information_sources(environment, sim_state=sim_state)
        if closure_pointer and closure_pointer.get("source_id"):
            pointed = str(closure_pointer.get("source_id") or "")
            filtered = [c for c in candidates if len(c) >= 2 and c[1] == pointed]
            if filtered:
                candidates = filtered
            elif hard_pointed_obligation:
                self._emit_event(
                    sim_state,
                    "pointed_source_obligation_deferred",
                    {
                        "project_id": closure_project_id,
                        "blocker_signature": str((closure_pointer or {}).get("blocker_signature") or ""),
                        "source_id": pointed,
                        "reason": "source_unreachable_this_tick",
                    },
                )
                return pointed, None
        if not candidates:
            self._set_status("Inspect target resolution failed: no accessible information sources")
            self._emit_event(sim_state, "target_resolution_failed", {"target_type": "information_source", "failure_category": "no_information_source_available"})
            return None, None
        candidates = [
            c for c in candidates if not self._source_exhausted_without_dependency_change(c[1], environment, sim_state=sim_state)
        ] or candidates

        # Conservative retargeting away from repeatedly stalled targets when alternatives exist.
        non_stalled = [
            c
            for c in candidates
            if c[4] < 3 and (not c[6] or bool(self.source_memory_state.get(c[1], {}).get("revisitable_for_verification", True)))
        ]
        if not non_stalled:
            non_stalled = [c for c in candidates if c[4] < 3]
        chosen = non_stalled[0] if non_stalled else candidates[0]
        live_commitment, current_source, _ = self._has_live_epistemic_commitment(environment, sim_state=sim_state, now_ts=now_ts)
        if live_commitment and current_source and chosen[1] != current_source:
            candidate_source = chosen[1]
            allow_retarget, reason = self._should_retarget_source_pursuit(
                current_source,
                candidate_source,
                environment,
                sim_state=sim_state,
                now_ts=now_ts,
            )
            if not allow_retarget:
                chosen = next((c for c in candidates if c[1] == current_source), chosen)
                self._emit_event(
                    sim_state,
                    "source_retarget_rejected_not_materially_better",
                    {
                        "current_source_target": current_source,
                        "candidate_source_target": candidate_source,
                        "reason": reason,
                    },
                )
            else:
                self._emit_event(
                    sim_state,
                    "source_pursuit_released_for_replan",
                    {
                        "current_source_target": current_source,
                        "candidate_source_target": candidate_source,
                        "reason": reason,
                    },
                )
        if chosen[6]:
            self._emit_event(sim_state, "source_revisit_required", {"source_id": chosen[1], "reason": "all_sources_exhausted_or_stalled"})
        if explicit_target is None:
            self._set_status(
                f"Inspect decision missing explicit target; resolved to {chosen[1]} (status={chosen[3]}, stalled={chosen[4]})"
            )
        elif chosen[1] != explicit_target or rerank_explicit_target:
            self._set_status(
                f"Inspect target {explicit_target} unreachable; retargeted to {chosen[1]} (status={chosen[3]}, stalled={chosen[4]})"
            )
            self._emit_event(sim_state, "source_revisit_suppressed", {"source_id": explicit_target, "next_source_target": chosen[1], "reason": "source_exhausted_or_unreachable"})
        self._emit_event(sim_state, "next_source_target_selected", {"current_location": self.position, "current_source_target": explicit_target, "next_source_target": chosen[1], "critical_witness_source_need": chosen[5], "reason": "candidate_scoring"})
        self._emit_event(
            sim_state,
            "source_target_ranking",
            {
                "top_candidates": [
                    {
                        "source_id": c[1],
                        "score": round(c[0], 3),
                        "status": c[3],
                        "stalled": c[4],
                        "exhausted": c[6],
                        "no_new_dik_streak": c[7],
                    }
                    for c in candidates[:3]
                ],
                "selected_source": chosen[1],
            },
        )
        if chosen[5] and chosen[1] == "Team_Info":
            self._emit_event(sim_state, "shared_source_target_selected", {"source_id": chosen[1], "reason": "critical_witness_source_need"})
        self._emit_event(sim_state, "target_resolved", {"target_type": "information_source", "target_id": chosen[1], "candidate_count": len(candidates)})
        if self.source_access_state.get("source_id") and self.source_access_state.get("source_id") != chosen[1]:
            self._release_source_slot(environment, emit=True, sim_state=sim_state, reason="retargeted_source")
        selection = self._select_source_access_target(environment, chosen[1], sim_state=sim_state)
        return chosen[1], (selection or {}).get("position")

    def mark_source_revisitable(self, source_id, reason="identified_gap"):
        self.source_inspection_state[source_id] = "revisitable_due_to_gap"
        memory = self.source_memory_state.setdefault(source_id, {})
        memory["revisitable_for_verification"] = True
        memory["revisit_cooldown_until"] = 0.0
        memory["memory_confidence"] = min(float(memory.get("memory_confidence", 0.5) or 0.5), 0.45)
        self._set_status(f"Source marked revisitable due to gap: {source_id} ({reason})")

    @staticmethod
    def _team_dik_key(element_id, element_type):
        return f"{element_type}:{element_id}"

    def _write_shared_source_to_team_knowledge(self, sim_state, source_id, packet, new_info_ids, new_data_ids, new_rule_ids):
        if sim_state is None or not hasattr(sim_state, "team_knowledge_manager"):
            return {"added": [], "adopted": []}
        # Shared-source inspection is local unless explicitly externalized/adopted by team pathways.
        # Keep adoption bookkeeping events but avoid promoting one-agent inspection into validated team DIK.
        adopted = []
        return {"added": [], "adopted": sorted(set(adopted))}

    def _evaluate_source_access_status(self, environment, source_id, target_pos, slot_id=None, arrival_tolerance=0.24):
        if target_pos is None:
            return {"state": "illegal", "reason": "illegal_target", "usable": False, "arrival_distance": None}
        arrival_distance = math.hypot(self.position[0] - target_pos[0], self.position[1] - target_pos[1])
        if arrival_distance > float(arrival_tolerance):
            return {"state": "en_route", "reason": "too_far", "usable": False, "arrival_distance": arrival_distance}
        if hasattr(environment, "can_agent_use_source_slot"):
            usable, reason = environment.can_agent_use_source_slot(
                source_id,
                agent_id=self.agent_id,
                position=self.position,
                slot_id=slot_id,
                role=self.role,
            )
        else:
            usable = bool(environment.can_access_info(self.position, source_id, role=self.role)) if hasattr(environment, "can_access_info") else True
            reason = "slot_access_ok" if usable else "too_far"
        if usable:
            return {"state": "arrived_legal", "reason": "slot_access_ok", "usable": True, "arrival_distance": arrival_distance}
        if reason in {"role_mismatch", "role_private_mismatch"}:
            return {"state": "arrived_role_mismatch", "reason": "role_mismatch", "usable": False, "arrival_distance": arrival_distance}
        if reason in {"slot_reserved_by_other", "occupied", "busy"}:
            return {"state": "arrived_occupied", "reason": "occupied", "usable": False, "arrival_distance": arrival_distance}
        if reason in {"illegal_target", "unknown_target", "no_slots"}:
            return {"state": "illegal", "reason": "illegal_target", "usable": False, "arrival_distance": arrival_distance}
        return {"state": "en_route", "reason": "too_far", "usable": False, "arrival_distance": arrival_distance}

    def _inspect_source(self, environment, source_id, sim_state=None):
        allowed, legality_reason = self._agent_can_target_information_source(source_id, environment)
        if not allowed and legality_reason != "unknown_source":
            self._set_status(f"Inspect rejected: illegal source target {source_id} ({legality_reason})")
            self._reject_illegal_source_target(
                source_id,
                environment,
                sim_state=sim_state,
                reason=legality_reason,
                event_name="illegal_source_target_rejected_pre_execution",
            )
            return False
        packet = environment.knowledge_packets.get(source_id)
        source_meta = environment.source_metadata_for_packet(source_id) if hasattr(environment, "source_metadata_for_packet") else {}
        source_access_classification = (
            environment.classify_source_access(source_id, position=self.position, role=self.role, target_kind="information")
            if hasattr(environment, "classify_source_access")
            else {
                "classification": "shared_team_source" if bool(getattr(environment, "is_shared_information_source", lambda _: False)(source_id)) else "role_private_source",
                "is_shared_source": bool(getattr(environment, "is_shared_information_source", lambda _: False)(source_id)),
                "is_private_source": not bool(getattr(environment, "is_shared_information_source", lambda _: False)(source_id)),
                "is_role_mismatch": False,
                "is_movement_only": False,
            }
        )
        shared_source = bool(source_access_classification.get("is_shared_source"))
        if packet is None:
            self._set_status(f"Inspect failed: unknown source {source_id}")
            self._emit_event(sim_state, "inspect_completion_failed", {"source_id": source_id, "failure_category": "unknown_source"})
            return False

        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if self._expire_or_stall_inspect_pursuit(source_id, now_ts, sim_state=sim_state, environment=environment):
            return False
        if self.inspect_session.get("source_id") != source_id:
            self.inspect_session = {
                "source_id": source_id,
                "target": None,
                "state": "target_selected",
                "started_at": now_ts,
                "last_updated_at": now_ts,
                "restarts": 0,
            }
        self.source_inspection_state[source_id] = "in_progress"
        if self._inspect_pursuit_active_for(source_id, now_ts) and self.inspect_pursuit.get("target_position") is not None:
            selection = {
                "position": self.inspect_pursuit.get("target_position"),
                "slot_id": self.inspect_pursuit.get("slot_id"),
                "kind": self.source_access_state.get("target_kind"),
            }
        else:
            selection = self._select_source_access_target(environment, source_id, sim_state=sim_state)
            if selection is not None and selection.get("position") is not None:
                self._commit_inspect_pursuit(
                    source_id,
                    selection.get("position"),
                    now_ts,
                    slot_id=selection.get("slot_id"),
                    sim_state=sim_state,
                )
        target_pos = (selection or {}).get("position")
        self.inspect_session["target"] = target_pos
        if target_pos is None:
            self._set_status(f"Inspect failed: no navigable target for {source_id}")
            self._emit_event(sim_state, "inspect_completion_blocked", {"source_id": source_id, "failure_category": "target_resolution_failed"})
            return False
        self.target = target_pos

        # Distinguish en-route movement from true arrival/access failures.
        slot_id = self.source_access_state.get("slot_id")
        access_eval = self._evaluate_source_access_status(
            environment,
            source_id,
            target_pos,
            slot_id=slot_id,
            arrival_tolerance=0.24,
        )
        usable = bool(access_eval.get("usable"))
        access_reason = str(access_eval.get("reason") or "illegal_target")
        access_state = str(access_eval.get("state") or "illegal")
        arrival_distance = access_eval.get("arrival_distance")
        self._emit_event(
            sim_state,
            "source_access_legality_checked",
            {
                "source_id": source_id,
                "slot_id": slot_id,
                "target_kind": self.source_access_state.get("target_kind"),
                "target_position": target_pos,
                "agent_position": self.position,
                "arrival_distance": round(float(arrival_distance), 4) if arrival_distance is not None else None,
                "access_legal": bool(usable),
                "reason": access_reason,
                "access_state": access_state,
            },
        )
        if arrival_distance is not None:
            self._mark_inspect_pursuit_progress(source_id, arrival_distance, sim_state=sim_state)

        if access_state == "en_route":
            self._set_status(f"Inspect pending: still approaching source {source_id} ({access_reason})")
            self.inspect_session["last_updated_at"] = now_ts
            self.inspect_session["state"] = "target_selected"
            self._emit_event(sim_state, "inspect_progressed", {"source_id": source_id, "stage": self.inspect_session.get("state"), "target": target_pos, "goal": self.goal})
            self._emit_event(sim_state, "source_access_pending_arrival", {"source_id": source_id, "slot_id": slot_id, "reason": access_reason, "arrival_distance": round(float(arrival_distance), 4) if arrival_distance is not None else None})
            self._emit_event(sim_state, "source_access_not_yet_arrived", {"source_id": source_id, "slot_id": slot_id, "reason": access_reason})
            return False

        if access_state == "arrived_role_mismatch":
            self.source_access_state["blocked_attempts"] = int(self.source_access_state.get("blocked_attempts", 0)) + 1
            blocked_attempts = int(self.source_access_state.get("blocked_attempts", 0))
            if self.inspect_pursuit.get("source_id") == source_id:
                self.inspect_pursuit["blocked_attempts"] = blocked_attempts
            self._emit_event(sim_state, "source_access_arrived_role_mismatch", {"source_id": source_id, "slot_id": slot_id, "reason": access_reason, "blocked_attempts": blocked_attempts})
            return False

        if access_state == "arrived_occupied":
            self.source_access_state["blocked_attempts"] = int(self.source_access_state.get("blocked_attempts", 0)) + 1
            blocked_attempts = int(self.source_access_state.get("blocked_attempts", 0))
            if self.inspect_pursuit.get("source_id") == source_id:
                self.inspect_pursuit["blocked_attempts"] = blocked_attempts
            self._set_status(f"Inspect pending: source slot occupied for {source_id}")
            self._emit_event(sim_state, "source_access_arrived_occupied", {"source_id": source_id, "slot_id": slot_id, "reason": access_reason, "blocked_attempts": blocked_attempts})
            self._emit_event(sim_state, "source_access_blocked_by_occupancy", {"source_id": source_id, "slot_id": slot_id, "reason": access_reason, "blocked_attempts": blocked_attempts})
            alt = self._select_source_access_target(environment, source_id, sim_state=sim_state)
            if alt is not None and alt.get("slot_id") != slot_id:
                self.target = alt.get("position")
                if self.inspect_pursuit.get("source_id") == source_id:
                    self.inspect_pursuit["target_position"] = alt.get("position")
                    self.inspect_pursuit["slot_id"] = alt.get("slot_id")
                self._emit_event(sim_state, "source_access_retargeted_alternate_slot", {"source_id": source_id, "previous_slot_id": slot_id, "next_slot_id": alt.get("slot_id")})
                self._emit_event(sim_state, "same_source_slot_reselected", {"source_id": source_id, "previous_slot_id": slot_id, "next_slot_id": alt.get("slot_id")})
            stalled = self._expire_or_stall_inspect_pursuit(
                source_id,
                now_ts,
                sim_state=sim_state,
                environment=environment,
                reason_hint=f"blocked:{access_reason}",
            )
            if stalled:
                self._emit_event(sim_state, "source_access_unstuck_backoff", {"source_id": source_id, "slot_id": slot_id, "blocked_attempts": blocked_attempts, "backoff_target": "same_source"})
            if shared_source:
                self._emit_event(
                    sim_state,
                    "shared_source_access_blocked",
                    {
                        "source_id": source_id,
                        "reason": access_reason,
                        "transient": True,
                        "terminal": False,
                        "source_meta": source_meta,
                        "source_access_classification": source_access_classification.get("classification"),
                    },
                )
            return False

        if access_state == "illegal":
            self.source_access_state["blocked_attempts"] = int(self.source_access_state.get("blocked_attempts", 0)) + 1
            blocked_attempts = int(self.source_access_state.get("blocked_attempts", 0))
            self._set_status(f"Inspect failed: illegal source target {source_id} ({access_reason})")
            self._emit_event(sim_state, "inspect_completion_blocked", {"source_id": source_id, "failure_category": "illegal_target", "reason": access_reason, "blocked_attempts": blocked_attempts})
            return False

        self._emit_event(sim_state, "source_access_arrived_legal", {"source_id": source_id, "slot_id": slot_id, "reason": access_reason})

        self.source_access_state["blocked_attempts"] = 0
        if self.inspect_pursuit.get("source_id") == source_id:
            self.inspect_pursuit["blocked_attempts"] = 0
            self.inspect_pursuit["no_progress_ticks"] = 0

        self.inspect_session["state"] = "target_reached"
        self.inspect_session["last_updated_at"] = now_ts
        self._emit_event(sim_state, "inspect_progressed", {"source_id": source_id, "stage": "target_reached", "target": target_pos, "goal": self.goal})
        self._emit_event(sim_state, "source_access_arrival_confirmed", {"source_id": source_id, "slot_id": slot_id, "target": target_pos, "agent_position": self.position})
        self.inspect_session["state"] = "inspection_started"
        self.inspect_session["last_updated_at"] = now_ts
        self._emit_event(sim_state, "inspect_started", {"source_id": source_id, "target": target_pos, "goal": self.goal, "slot_id": slot_id})
        self._emit_event(sim_state, "inspect_progressed", {"source_id": source_id, "stage": "inspection_started", "target": target_pos, "goal": self.goal})
        if shared_source:
            self._emit_event(sim_state, "shared_source_inspect_started", {"source_id": source_id, "target": target_pos, "source_meta": source_meta})
        self._set_status(f"Arrived at source zone: {source_id}")
        readiness_before = set(self._build_readiness_blockers(environment, sim_state=sim_state))
        before_data_ids = {d.id for d in self.mental_model["data"]}
        before_ids = {info.id for info in self.mental_model["information"]}
        before_rules = set(self.mental_model["knowledge"].rules)
        derivations_before = set(self.executed_derivations)
        self.absorb_packet(packet, accuracy=0.95, sim_state=sim_state, source_id=source_id)
        after_ids = {info.id for info in self.mental_model["information"]}
        packet_info_ids = {info.id for info in packet.get("information", [])}
        new_ids = after_ids - before_ids
        after_data_ids = {d.id for d in self.mental_model["data"]}
        new_data_from_source = after_data_ids - before_data_ids
        self.memory_seen_packets.add(source_id)

        if new_ids:
            self._set_status(f"Source access succeeded: {source_id} (+{len(new_ids)} new items)")
        elif packet_info_ids.issubset(after_ids):
            self._set_status(f"Source already inspected: {source_id}")
        else:
            self._set_status(f"Source access had no uptake: {source_id}")

        if packet_info_ids.issubset(after_ids):
            self.source_inspection_state[source_id] = "inspected"
            self.inspect_session["state"] = "inspection_completed"
            self.inspect_session["last_updated_at"] = now_ts
            self._emit_event(sim_state, "inspect_started", {"source_id": source_id, "target": target_pos, "goal": self.goal, "slot_id": slot_id, "reasserted_on_completion": True})
            self._emit_event(sim_state, "inspect_completed", {"source_id": source_id, "target": target_pos, "goal": self.goal})
        else:
            if shared_source:
                self.source_inspection_state[source_id] = "inspected"
                self._emit_event(sim_state, "inspect_completed", {"source_id": source_id, "target": target_pos, "goal": self.goal, "completion_mode": "partial_packet_uptake"})
            else:
                self.source_inspection_state[source_id] = "in_progress"
                self._emit_event(sim_state, "inspect_completion_failed", {"source_id": source_id, "failure_category": "partial_packet_uptake"})

        packet_data_ids = {d.id for d in packet.get("data", [])}
        held_data_ids = {d.id for d in self.mental_model["data"]}
        verified_data_ids = sorted(packet_data_ids & held_data_ids)
        verified_information_ids = sorted(packet_info_ids & after_ids)
        closure_project_id = self.project_closure_state.get("project_id") if self.project_closure_state.get("active") else None
        active_closure_pointer = self._active_closure_source_pointer(project_id=closure_project_id, sim_state=sim_state) if closure_project_id else None
        pointer_match = bool(
            active_closure_pointer
            and str(active_closure_pointer.get("source_id") or "") == str(source_id)
        )
        blocker_relevant_inspect = bool(
            closure_project_id
            and (
                pointer_match
                or self._is_closure_relevant_inspect_target(
                    source_id,
                    closure_project_id,
                    environment,
                    blockers=self._build_readiness_blockers(environment, sim_state=sim_state),
                    sim_state=sim_state,
                )
            )
        )
        trigger_source = source_id
        if closure_project_id and blocker_relevant_inspect and pointer_match:
            trigger_source = f"closure_pointed_source_followthrough:{closure_project_id}:{source_id}"
            self._emit_event(
                sim_state,
                "pointed_source_refresh_triggered",
                {"project_id": closure_project_id, "source_id": source_id, "trigger_source": trigger_source},
            )
        if closure_project_id and blocker_relevant_inspect:
            self.project_closure_state["last_blocker_relevant_refresh"] = {
                "project_id": str(closure_project_id),
                "source_id": str(source_id),
                "trigger_source": str(trigger_source),
                "expires_at": now_ts + 8.0,
            }
        self._trigger_epistemic_update_pipeline(
            sim_state=sim_state,
            trigger_source=trigger_source,
            relevant_project_ids={closure_project_id} if closure_project_id and blocker_relevant_inspect else None,
            blocker_relevant=blocker_relevant_inspect,
        )
        derivation_ids_triggered = sorted(set(self.executed_derivations) - derivations_before)
        after_rules = set(self.mental_model["knowledge"].rules)
        new_rule_ids = sorted(after_rules - before_rules)
        dik_changed = bool(new_ids or new_data_from_source or new_rule_ids)
        shared_team_delta = {"added": [], "adopted": []}
        verification_completed = bool(packet_info_ids.issubset(after_ids) and packet_data_ids.issubset(held_data_ids))
        if shared_source:
            shared_team_delta = self._write_shared_source_to_team_knowledge(
                sim_state,
                source_id,
                packet,
                sorted(new_ids),
                sorted(new_data_from_source),
                new_rule_ids,
            )
        team_changed = bool(shared_team_delta["added"] or shared_team_delta["adopted"])
        net_dik_changed = bool(dik_changed or team_changed)
        closure_pointer = self._active_closure_source_pointer(sim_state=sim_state)
        if closure_pointer and str(closure_pointer.get("source_id") or "") == str(source_id):
            pointer_state = self.project_closure_state.setdefault("source_pointer", {})
            pointer_state["attempt_count"] = int(pointer_state.get("attempt_count", 0) or 0) + 1
            pointer_state["pointed_source_attempt_count"] = int(pointer_state.get("pointed_source_attempt_count", 0) or 0) + 1
            pointer_state["last_attempt_tick"] = int(getattr(sim_state, "step_count", 0) or 0) if sim_state is not None else None
            pointer_state["last_attempt_reason"] = "inspect_success" if net_dik_changed else "inspect_no_new_dik"
            if net_dik_changed:
                pointer_state["active"] = False
                pointer_state["pointed_source_exhausted"] = False
                exhaustion_key = self._closure_pointer_exhaustion_key(
                    pointer_state.get("project_id"),
                    pointer_state.get("blocker_signature"),
                    source_id,
                )
                self.project_closure_state.setdefault("source_pointer_exhaustion", {}).pop(exhaustion_key, None)
                self._emit_event(
                    sim_state,
                    "closure_source_pointer_satisfied",
                    {
                        "project_id": pointer_state.get("project_id"),
                        "source_id": source_id,
                        "attempt_count": pointer_state.get("attempt_count"),
                        "dik_changed": True,
                    },
                )
            elif int(pointer_state.get("attempt_count", 0) or 0) >= 2:
                pointer_state["active"] = False
                pointer_state["pointed_source_exhausted"] = True
                exhaustion_key = self._closure_pointer_exhaustion_key(
                    pointer_state.get("project_id"),
                    pointer_state.get("blocker_signature"),
                    source_id,
                )
                self.project_closure_state.setdefault("source_pointer_exhaustion", {})[exhaustion_key] = {
                    "exhausted": True,
                    "reason": "nonproductive_inspect_attempts",
                    "attempt_count": int(pointer_state.get("attempt_count", 0) or 0),
                    "source_id": str(source_id),
                    "project_id": str(pointer_state.get("project_id") or ""),
                }
                self._emit_event(
                    sim_state,
                    "closure_source_pointer_exhausted",
                    {
                        "project_id": pointer_state.get("project_id"),
                        "source_id": source_id,
                        "attempt_count": pointer_state.get("attempt_count"),
                        "reason": "nonproductive_inspect_attempts",
                    },
                )
            else:
                exhaustion_key = self._closure_pointer_exhaustion_key(
                    pointer_state.get("project_id"),
                    pointer_state.get("blocker_signature"),
                    source_id,
                )
                ex_state = self.project_closure_state.setdefault("source_pointer_exhaustion", {}).setdefault(
                    exhaustion_key,
                    {"attempt_count": 0, "exhausted": False, "reason": None, "source_id": str(source_id), "project_id": str(pointer_state.get("project_id") or "")},
                )
                ex_state["attempt_count"] = int(ex_state.get("attempt_count", 0) or 0) + 1
                if int(ex_state.get("attempt_count", 0) or 0) >= 2:
                    ex_state["exhausted"] = True
                    ex_state["reason"] = "nonproductive_inspect_attempts"
                    pointer_state["active"] = False
                    pointer_state["pointed_source_exhausted"] = True
                    self._emit_event(
                        sim_state,
                        "pointed_source_obligation_exhausted",
                        {
                            "project_id": pointer_state.get("project_id"),
                            "source_id": source_id,
                            "attempt_count": ex_state.get("attempt_count"),
                            "reason": "nonproductive_inspect_attempts",
                        },
                    )
        recheck_pending = dict(self.communication_state.get("closure_recheck_pending") or {})
        if recheck_pending and str(self._normalize_packet_name(recheck_pending.get("source_id")) or "") == str(source_id):
            recheck_pending["attempt_count"] = int(recheck_pending.get("attempt_count", 0) or 0) + 1
            if net_dik_changed or int(recheck_pending.get("attempt_count", 0) or 0) >= 2:
                self.communication_state["closure_recheck_pending"] = {}
            else:
                self.communication_state["closure_recheck_pending"] = recheck_pending
        source_state = self.source_exhaustion_state.setdefault(source_id, {"inspect_count": 0, "last_dik_changed": None, "exhausted": False})
        source_state["inspect_count"] = int(source_state.get("inspect_count", 0)) + 1
        source_state["last_dik_changed"] = bool(net_dik_changed)
        source_state["last_inspected_time"] = now_ts
        if net_dik_changed:
            source_state["no_new_dik_streak"] = 0
        else:
            source_state["no_new_dik_streak"] = int(source_state.get("no_new_dik_streak", 0) or 0) + 1
        source_state["inspected"] = bool(self.source_inspection_state.get(source_id) == "inspected")
        exhausted_for_acquisition = bool((not net_dik_changed) and self.source_inspection_state.get(source_id) == "inspected")
        dependency_signature = self._readiness_dependency_signature(environment, sim_state=sim_state)
        source_state["exhausted"] = exhausted_for_acquisition
        source_state["exhausted_for_acquisition"] = exhausted_for_acquisition
        source_state["exhausted_dependency_signature"] = dependency_signature if exhausted_for_acquisition else None
        source_state["exhausted_content_signature"] = self._source_content_signature(environment, sim_state=sim_state) if exhausted_for_acquisition else None
        source_state["revisitable_for_verification"] = True
        memory = self.source_memory_state.setdefault(source_id, {})
        memory["ever_inspected"] = True
        memory["last_inspected_time"] = now_ts
        memory["last_verified_time"] = now_ts
        baseline_conf = float(memory.get("memory_confidence", 0.6) or 0.6)
        refresh_boost = 0.2 if net_dik_changed else 0.12
        memory["memory_confidence"] = max(0.25, min(0.96, baseline_conf + refresh_boost))
        memory["exhausted_for_acquisition"] = exhausted_for_acquisition
        memory["revisitable_for_verification"] = True
        cooldown = 18.0 if net_dik_changed else 26.0
        memory["revisit_cooldown_until"] = now_ts + cooldown
        if sim_state is not None and exhausted_for_acquisition:
            self._emit_event(sim_state, "source_already_inspected_no_new_dik", {"source_id": source_id, "inspect_count": source_state["inspect_count"]})
            self._emit_event(sim_state, "source_exhausted_for_agent", {"source_id": source_id, "inspect_count": source_state["inspect_count"]})
            if shared_source:
                self._emit_event(sim_state, "shared_source_exhausted_for_team", {"source_id": source_id, "inspect_count": source_state["inspect_count"]})
        witness_step_satisfied = bool(verification_completed)
        if sim_state is not None:
            self._emit_event(
                sim_state,
                "inspect_success_no_new_dik" if not dik_changed else "inspect_success_dik_changed",
                {
                    "source_id": source_id,
                    "dik_changed": dik_changed,
                    "new_information_count": len(new_ids),
                    "new_data_count": len(new_data_from_source),
                    "new_rule_count": len(new_rule_ids),
                },
            )
            self._emit_event(
                sim_state,
                "inspect_success_derivation_triggered" if derivation_ids_triggered else "inspect_success_dik_no_derivation",
                {
                    "source_id": source_id,
                    "dik_changed": dik_changed,
                    "derivation_triggered": bool(derivation_ids_triggered),
                    "derivation_ids": derivation_ids_triggered,
                },
            )
            if new_rule_ids:
                self._emit_event(
                    sim_state,
                    "inspect_success_rule_adopted",
                    {
                        "source_id": source_id,
                        "dik_changed": dik_changed,
                        "rule_ids": new_rule_ids,
                    },
                )
            elif dik_changed:
                self._emit_event(
                    sim_state,
                    "inspect_success_rule_not_adopted",
                    {
                        "source_id": source_id,
                        "dik_changed": dik_changed,
                    },
                )
            if shared_source:
                self._emit_event(sim_state, "shared_source_inspect_completed", {"source_id": source_id, "local_dik_changed": bool(dik_changed), "team_dik_changed": bool(team_changed), "source_meta": source_meta})
                if new_ids or new_data_from_source or new_rule_ids:
                    self._emit_event(sim_state, "shared_source_dik_acquired_agent", {"source_id": source_id, "new_information_ids": sorted(new_ids), "new_data_ids": sorted(new_data_from_source), "new_rule_ids": new_rule_ids})
                if shared_team_delta["added"]:
                    self._emit_event(sim_state, "shared_source_dik_acquired_team", {"source_id": source_id, "added_ids": shared_team_delta["added"]})
                if shared_team_delta["adopted"]:
                    self._emit_event(sim_state, "shared_source_dik_adopted", {"source_id": source_id, "adopted_ids": shared_team_delta["adopted"]})
                if not net_dik_changed:
                    self._emit_event(sim_state, "shared_source_exhausted_for_agent", {"source_id": source_id, "inspect_count": source_state["inspect_count"]})
                    self._emit_event(
                        sim_state,
                        "shared_source_verification_completed",
                        {
                            "source_id": source_id,
                            "verification_completed": verification_completed,
                            "witness_step_satisfied": witness_step_satisfied,
                        },
                    )
            if not net_dik_changed and verification_completed:
                self._emit_event(
                    sim_state,
                    "source_verification_succeeded",
                    {"source_id": source_id, "verification_completed": True, "witness_step_satisfied": witness_step_satisfied},
                )
        if dik_changed:
            self.inspect_session["state"] = "dik_acquired"
            self.inspect_session["last_updated_at"] = now_ts
            self._emit_event(
                sim_state,
                "dik_acquired_from_inspect",
                {
                    "source_id": source_id,
                    "new_information_ids": sorted(new_ids),
                    "new_data_ids": sorted(new_data_from_source),
                    "new_rule_ids": new_rule_ids,
                    "dik_changed": True,
                },
            )
        readiness_after = set(self._build_readiness_blockers(environment, sim_state=sim_state))
        readiness_changed = readiness_before != readiness_after
        blocker_category = self._categorize_readiness_blockers(readiness_after)
        post_inspect_outcome = self._categorize_post_inspect_outcome(
            dik_changed=net_dik_changed,
            derivation_triggered=bool(derivation_ids_triggered),
            rule_adopted=bool(new_rule_ids),
            readiness_after=readiness_after,
        )
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        role_source_id = f"{self.role}_Info"
        role_packet_dik_ids = sorted(
            {f"information:{i}" for i in new_ids}
            | {f"data:{d}" for d in new_data_from_source}
            | {f"rule:{normalize_rule_token(r)}" for r in new_rule_ids}
        )
        if source_id == role_source_id and net_dik_changed and role_packet_dik_ids:
            role_mem = self.source_memory_state.setdefault(role_source_id, {})
            pending_ids = set(role_mem.get("pending_role_share_ids", []))
            pending_ids.update(role_packet_dik_ids)
            role_mem["pending_role_share_ids"] = sorted(pending_ids)
            role_mem["role_contribution_shared"] = False
        self.post_inspect_handoff = {
            "pending": True,
            "source_id": source_id,
            "dik_changed": net_dik_changed,
            "readiness_changed": readiness_changed,
            "dependency_signature": dependency_signature,
            "blockers": sorted(readiness_after),
            "blocker_category": blocker_category,
            "outcome": post_inspect_outcome,
            "role_packet_dik_ids": role_packet_dik_ids if source_id == role_source_id else [],
            "expires_at": now_ts + 5.0,
        }
        focused_project = self._select_build_target(environment, require_readiness=False, include_project=True, sim_state=sim_state)
        focused_project_id = str((focused_project or {}).get("project_id") or "")
        if net_dik_changed and focused_project_id and (blocker_relevant_inspect or source_id in {"Team_Info", role_source_id}):
            refresh_expires = now_ts + 12.0
            self.project_closure_state["last_blocker_relevant_refresh"] = {
                "project_id": focused_project_id,
                "source_id": str(source_id),
                "trigger_source": f"inspect_success:{source_id}",
                "expires_at": refresh_expires,
            }
            self._emit_event(
                sim_state,
                "epistemic_grounding_refreshed_after_inspect",
                {"project_id": focused_project_id, "source_id": source_id, "expires_at": refresh_expires, "dik_changed": True},
            )
            if "stale_epistemic_grounding" in readiness_before and "stale_epistemic_grounding" not in readiness_after:
                self._emit_event(
                    sim_state,
                    "stale_epistemic_grounding_cleared",
                    {"project_id": focused_project_id, "source_id": source_id},
                )
        if sim_state is not None:
            self._emit_event(
                sim_state,
                "readiness_recomputed_after_inspect",
                {
                    "source_id": source_id,
                    "readiness_changed": readiness_changed,
                    "readiness_unlocked": not readiness_after,
                    "before_blockers": sorted(readiness_before),
                    "after_blockers": sorted(readiness_after),
                },
            )
            if net_dik_changed and readiness_after:
                self._emit_event(
                    sim_state,
                    "inspect_completion_blocked",
                    {
                        "source_id": source_id,
                        "failure_category": "readiness_not_unlocked_after_inspect_success",
                        "remaining_blockers": sorted(readiness_after),
                    },
                )
            self._emit_event(
                sim_state,
                "inspect_success_readiness_changed" if readiness_changed else "inspect_success_no_readiness_change",
                {
                    "source_id": source_id,
                    "dik_changed": net_dik_changed,
                    "team_dik_changed": bool(team_changed),
                    "readiness_changed": readiness_changed,
                    "readiness_unlocked": not readiness_after,
                    "remaining_blockers": sorted(readiness_after),
                    "post_inspect_blocker_category": blocker_category,
                    "post_inspect_outcome": post_inspect_outcome,
                },
            )
            self._emit_event(
                sim_state,
                "inspect_post_handoff_classified",
                {
                    "source_id": source_id,
                    "dik_changed": net_dik_changed,
                    "team_dik_changed": bool(team_changed),
                    "readiness_changed": readiness_changed,
                    "post_inspect_outcome": post_inspect_outcome,
                    "post_inspect_blocker_category": blocker_category,
                    "remaining_blockers": sorted(readiness_after),
                },
            )
        self._emit_event(
            sim_state,
            "source_access_succeeded",
            {
                "source_id": source_id,
                "reason": source_id,
                "new_information_ids": sorted(new_ids),
                "new_data_ids": sorted(new_data_from_source),
                "new_rule_ids": new_rule_ids,
                "verified_information_ids": verified_information_ids,
                "verified_data_ids": verified_data_ids,
                "team_dik_added_ids": shared_team_delta["added"],
                "team_dik_adopted_ids": shared_team_delta["adopted"],
                "source_access_mode": "acquisition" if net_dik_changed else "verification",
                "verification_completed": bool(verification_completed),
                "witness_step_satisfied": witness_step_satisfied,
                "source_access_classification": source_access_classification.get("classification"),
                "is_shared_source": bool(source_access_classification.get("is_shared_source")),
                "is_private_source": bool(source_access_classification.get("is_private_source")),
                "is_role_mismatch": bool(source_access_classification.get("is_role_mismatch")),
                "is_movement_only": bool(source_access_classification.get("is_movement_only")),
            },
        )
        if shared_source:
            self._emit_event(
                sim_state,
                "shared_source_access_success" if net_dik_changed else "shared_source_access_verification",
                {
                    "source_id": source_id,
                    "reason": source_id if net_dik_changed else "verification_completed_no_new_dik",
                    "local_dik_changed": bool(dik_changed),
                    "team_dik_changed": bool(team_changed),
                    "new_information_ids": sorted(new_ids),
                    "new_data_ids": sorted(new_data_from_source),
                    "new_rule_ids": new_rule_ids,
                    "team_dik_added_ids": shared_team_delta["added"],
                    "team_dik_adopted_ids": shared_team_delta["adopted"],
                    "witness_step_satisfied": witness_step_satisfied,
                    "verification_completed": bool(verification_completed),
                    "source_access_classification": source_access_classification.get("classification"),
                },
            )
        self.inspect_session["state"] = "post_inspect_derivation_attempted"
        self.inspect_session["last_updated_at"] = now_ts
        if net_dik_changed:
            self.post_acquisition_stabilization_until = float(now_ts) + 8.0
            self._emit_event(
                sim_state,
                "post_acquisition_stabilization_started",
                {"source_id": source_id, "until": self.post_acquisition_stabilization_until},
            )
        self._release_source_slot(environment, source_id=source_id, emit=True, sim_state=sim_state, reason="inspection_completed")
        self._clear_inspect_pursuit(reason="inspection_succeeded", sim_state=sim_state, release_slot=False, environment=environment)
        return bool(net_dik_changed)

    @staticmethod
    def _categorize_readiness_blockers(readiness_after):
        blockers = set(readiness_after or set())
        if not blockers:
            return "none"
        if any(b in blockers for b in {"missing_task_prerequisite_rules", "insufficient_rule_knowledge"}):
            return "missing_rule"
        if "no_navigable_build_target" in blockers:
            return "missing_target"
        if any("artifact" in b or "externalization" in b for b in blockers):
            return "missing_artifact"
        if any("phase" in b for b in blockers):
            return "phase"
        return "other"

    def _categorize_post_inspect_outcome(self, dik_changed, derivation_triggered, rule_adopted, readiness_after):
        if not dik_changed:
            return "inspect_success_no_new_dik"
        if not derivation_triggered:
            return "inspect_success_dik_no_derivation"
        if not rule_adopted:
            return "inspect_success_rule_not_adopted"
        if not readiness_after:
            return "inspect_success_ready_for_action"
        blocker_category = self._categorize_readiness_blockers(readiness_after)
        mapping = {
            "missing_rule": "inspect_success_readiness_blocked_missing_rule",
            "missing_target": "inspect_success_readiness_blocked_missing_target",
            "missing_artifact": "inspect_success_readiness_blocked_missing_artifact",
            "phase": "inspect_success_readiness_blocked_phase",
            "other": "inspect_success_readiness_blocked_missing_rule",
        }
        return mapping.get(blocker_category, "inspect_success_readiness_blocked_missing_rule")

    def _readiness_dependency_signature(self, environment, sim_state=None):
        blockers = tuple(sorted(self._build_readiness_blockers(environment, sim_state=sim_state)))
        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        phase_idx = int(getattr(getattr(sim_state, "environment", None), "current_phase_index", 0) or 0)
        return f"phase:{phase_idx}|b:{'|'.join(blockers)}|d:{len(data_ids)}|i:{len(info_ids)}|k:{len(knowledge_ids)}"

    def _source_exhausted_without_dependency_change(self, source_id, environment, sim_state=None):
        source_state = self.source_exhaustion_state.get(source_id, {})
        exhausted = bool(source_state.get("exhausted_for_acquisition", source_state.get("exhausted")))
        if not exhausted:
            return False
        signature = self._readiness_dependency_signature(environment, sim_state=sim_state)
        exhausted_on = str(source_state.get("exhausted_dependency_signature") or "")
        return bool(exhausted_on and exhausted_on == signature)

    def _choose_post_inspect_followup_decision(self, environment, sim_state=None):
        handoff = dict(self.post_inspect_handoff or {})
        if (
            handoff.get("pending")
            and not bool(handoff.get("dik_changed"))
            and not bool(handoff.get("readiness_changed"))
            and str(handoff.get("source_id") or "")
            and self._source_exhausted_without_dependency_change(str(handoff.get("source_id")), environment, sim_state=sim_state)
        ):
            self._emit_event(
                sim_state,
                "exhausted_source_reinspect_suppressed",
                {
                    "source_id": str(handoff.get("source_id")),
                    "reason": "inspect_success_without_readiness_change_and_dependency_static",
                },
            )
            self.post_inspect_handoff["pending"] = False
        local_evidence = self._local_epistemic_evidence(environment, sim_state=sim_state, handoff=handoff)
        critical_sources = self._critical_unmet_source_targets(sim_state, environment)
        critical_sources = {
            source_id: priority
            for source_id, priority in critical_sources.items()
            if self._agent_can_target_information_source(source_id, environment)[0]
        }
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        role_source = f"{self.role}_Info"
        epistemic = self._epistemic_sufficiency(environment, sim_state=sim_state)
        meaningful_exchange_at = float((self.communication_state or {}).get("last_meaningful_exchange_time", -1.0) or -1.0)
        recent_meaningful_exchange = meaningful_exchange_at >= 0.0 and (now_ts - meaningful_exchange_at) <= 6.0
        role_source_handoff = str(handoff.get("source_id", "") or "") == role_source
        role_dik_changed = bool(handoff.get("dik_changed"))
        role_packet_ids = list(handoff.get("role_packet_dik_ids", []) or [])
        role_pending_share = bool(self.source_memory_state.get(role_source, {}).get("pending_role_share_ids"))
        if (
            role_source_handoff
            and role_dik_changed
            and bool(role_packet_ids)
            and role_pending_share
            and not recent_meaningful_exchange
            and self._can_attempt_verbal_plan_communication(sim_state)
        ):
            return BrainDecision(
                selected_action=ExecutableActionType.COMMUNICATE,
                reason_summary="Post-inspect role-packet uptake prioritized for team DIK integration.",
                confidence=0.83,
            )
        engineer_gap = self._cross_role_engineer_dependency_gap(sim_state=sim_state, environment=environment)
        engineer_local_justified = bool(
            local_evidence.get("has_missing_rule_blocker")
            or local_evidence.get("recent_failed_derivation")
            or local_evidence.get("received_engineering_request")
            or local_evidence.get("artifact_engineering_dependency")
            or local_evidence.get("role_grounding_complete_without_engineer")
        )
        if engineer_gap and engineer_local_justified:
            if self.role == "Engineer":
                engineer_mem = self.source_memory_state.get("Engineer_Info", {})
                cooldown_ready = float(engineer_mem.get("revisit_cooldown_until", 0.0) or 0.0) <= now_ts
                if "Engineer_Info" in environment.knowledge_packets and cooldown_ready:
                    return BrainDecision(
                        selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                        target_id="Engineer_Info",
                        reason_summary="Post-inspect cross-role witness gap: prioritize Engineer_Info grounding.",
                        confidence=0.9,
                    )
            if self.role != "Engineer" and self._can_attempt_verbal_plan_communication(sim_state):
                return BrainDecision(
                    selected_action=ExecutableActionType.COMMUNICATE,
                    reason_summary="Post-inspect cross-role witness gap: prompt engineer-side DIK integration.",
                    confidence=0.84,
                )
        role_missing = bool(epistemic.get("role_missing"))
        role_unseen = not bool(self.source_memory_state.get(role_source, {}).get("ever_inspected"))
        team_seen = bool(self.source_memory_state.get("Team_Info", {}).get("ever_inspected"))
        if role_missing and role_unseen and "Team_Info" in critical_sources and team_seen:
            critical_sources = dict(critical_sources)
            critical_sources.pop("Team_Info", None)
        if role_source in environment.knowledge_packets and (role_missing or role_unseen):
            role_mem = self.source_memory_state.get(role_source, {})
            role_cooldown_ready = float(role_mem.get("revisit_cooldown_until", 0.0) or 0.0) <= now_ts
            if role_cooldown_ready and not self._source_exhausted_without_dependency_change(role_source, environment, sim_state=sim_state):
                return BrainDecision(
                    selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    target_id=role_source,
                    reason_summary="Post-inspect pivot to missing role grounding source access.",
                    confidence=0.87,
                )
        if critical_sources:
            filtered_critical = dict(critical_sources)
            if role_source in filtered_critical and (role_missing or role_unseen):
                preferred = role_source
            elif "Team_Info" in filtered_critical and team_seen and (role_missing or role_unseen):
                preferred = role_source if role_source in environment.knowledge_packets else "Team_Info"
            else:
                preferred = "Team_Info" if "Team_Info" in filtered_critical else sorted(filtered_critical.keys())[0]
            preferred_mem = self.source_memory_state.get(preferred, {})
            cooldown_ready = float(preferred_mem.get("revisit_cooldown_until", 0.0) or 0.0) <= now_ts
            revisitable = bool(preferred_mem.get("revisitable_for_verification", True))
            preferred_allowed, _ = self._agent_can_target_information_source(preferred, environment)
            if (
                preferred in environment.knowledge_packets
                and preferred_allowed
                and (cooldown_ready or revisitable)
                and not self._source_exhausted_without_dependency_change(preferred, environment, sim_state=sim_state)
            ):
                return BrainDecision(
                    selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    target_id=preferred,
                    reason_summary="Post-inspect pivot to unmet critical witness source access.",
                    confidence=0.84,
                )
        if engineer_gap and not engineer_local_justified and self._can_attempt_verbal_plan_communication(sim_state):
            return BrainDecision(
                selected_action=ExecutableActionType.COMMUNICATE,
                reason_summary="Post-inspect weak advisory: cross-role engineer witness gap observed without direct local blocker.",
                confidence=0.62,
            )
        active_team_plan = self._get_active_team_plan(sim_state) if sim_state is not None else None
        assignment = self._get_my_team_plan_assignment(sim_state, active_team_plan) if isinstance(active_team_plan, dict) else None
        plan_adopted_locally = bool(
            active_team_plan
            and str((active_team_plan or {}).get("plan_id", "") or "")
            and str(self.team_plan_state.get("last_adopted_plan_id") or "") == str((active_team_plan or {}).get("plan_id", "") or "")
        )
        coordination_needed = bool(self._team_plan_requires_uptake(sim_state)) or bool(assignment and plan_adopted_locally)
        if coordination_needed and self._can_attempt_verbal_plan_communication(sim_state):
            return BrainDecision(
                selected_action=ExecutableActionType.COMMUNICATE,
                reason_summary="Post-inspect pivot to verbal team-plan/dependency coordination.",
                confidence=0.8,
            )
        if epistemic.get("construction_state_needs_recheck"):
            build_selection = self._select_build_target(environment, require_readiness=False, include_project=True, sim_state=sim_state)
            project = None
            if isinstance(build_selection, dict):
                project_id = build_selection.get("project_id")
                project = (getattr(environment, "construction", None) or object()).projects.get(project_id) if getattr(environment, "construction", None) is not None else None
            self.last_construction_state_check_time = now_ts
            if isinstance(project, dict) and (
                self._project_has_physical_build_progress(project) or bool(project.get("structurally_complete", False))
            ):
                return BrainDecision(
                    selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                    target_id=project.get("id"),
                    reason_summary="Post-inspect verification pivot: re-check physically progressed construction state and assumptions.",
                    confidence=0.77,
                )
            if isinstance(project, dict) and self._project_materially_ready_for_build(project) and self._project_has_incomplete_build_steps(project):
                return BrainDecision(
                    selected_action=ExecutableActionType.CONTINUE_CONSTRUCTION,
                    target_id=project.get("id"),
                    reason_summary="Post-inspect verification pivot: materials are staged but physical build has not started, so continue construction first.",
                    confidence=0.79,
                )
            return BrainDecision(
                selected_action=ExecutableActionType.REASSESS_PLAN,
                reason_summary="Post-inspect verification pivot deferred: no physically progressed project is ready to validate yet.",
                confidence=0.73,
            )
        if self._is_build_eligible(environment):
            build_selection = self._select_build_target(environment, require_readiness=True, include_project=True, sim_state=sim_state)
            if isinstance(build_selection, dict):
                project_id = build_selection.get("project_id")
                project = (getattr(environment, "construction", None) or object()).projects.get(project_id) if getattr(environment, "construction", None) is not None else None
                if isinstance(project, dict) and self._project_materially_ready_for_build(project):
                    if self._project_has_incomplete_build_steps(project):
                        return BrainDecision(
                            selected_action=ExecutableActionType.CONTINUE_CONSTRUCTION,
                            target_id=project_id,
                            reason_summary="Post-inspect readiness unlocked; continue executable construction handoff.",
                            confidence=0.84,
                        )
                    if bool(project.get("structurally_complete")):
                        has_rules, missing_rules = self._construction_rule_match(project_id, environment=environment, sim_state=sim_state, include_team=True)
                        if has_rules:
                            return BrainDecision(
                                selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                                target_id=project_id,
                                reason_summary="Post-inspect readiness unlocked; project physically complete and ready for validation.",
                                confidence=0.83,
                            )
                return BrainDecision(
                    selected_action=ExecutableActionType.START_CONSTRUCTION,
                    target_id=project_id,
                    reason_summary="Post-inspect readiness unlocked; pivoting to construction.",
                    confidence=0.81,
                )
        build_selection = self._select_build_target(environment, require_readiness=False, include_project=True)
        if isinstance(build_selection, dict):
            return BrainDecision(
                selected_action=ExecutableActionType.TRANSPORT_RESOURCES,
                target_id=build_selection.get("project_id"),
                reason_summary="Post-inspect pivot to logistics handoff.",
                confidence=0.74,
            )
        return BrainDecision(
            selected_action=ExecutableActionType.COMMUNICATE,
            reason_summary="Post-inspect fallback to communication handoff.",
            confidence=0.66,
        )

    def _can_attempt_verbal_plan_communication(self, sim_state):
        if sim_state is None:
            return False
        for other in getattr(sim_state, "agents", []):
            if other is self:
                continue
            dist = math.hypot(other.position[0] - self.position[0], other.position[1] - self.position[1])
            if dist <= COMMUNICATION_RADIUS:
                return True
        return False

    def _artifact_coordination_context_signature(self, environment, sim_state=None):
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        active_team_plan = self._get_active_team_plan(sim_state) if sim_state is not None else {}
        assignment_signature = self._team_plan_assignment_signature(active_team_plan or {})
        plan_event_time = float((active_team_plan or {}).get("event_time", 0.0) or 0.0)
        construction_sig = self._construction_state_signature(environment)
        blockers = tuple(sorted(self._build_readiness_blockers(environment, sim_state=sim_state)))
        blocker_category = self._categorize_readiness_blockers(set(blockers))
        return {
            "now_ts": now_ts,
            "assignment_signature": assignment_signature,
            "plan_id": str((active_team_plan or {}).get("plan_id", "") or ""),
            "plan_event_time": plan_event_time,
            "construction_signature": construction_sig,
            "dik_change_time": float(getattr(self, "last_dik_change_time", -1.0) or -1.0),
            "blockers": blockers,
            "blocker_category": blocker_category,
        }

    def externalization_candidates(self, sim_state, environment):
        """Grounded knowledge-externalization options for the Pilot (read-only). Each names a DIK element this agent holds
        (claim / evidence / design_note) or recognizes as a gap (uncertainty) that is not already on the shared workspace.
        Nothing here is chosen for the Pilot and nothing is invented: no held or recognized element, no option."""
        from modules.support_reasoning import load_support_reasoning, plan_relevant_dik_ids

        manager = getattr(sim_state, "team_knowledge_manager", None)
        on_board_info, on_board_rules, posted = set(), set(), set()
        for artifact in (manager.artifacts.values() if manager is not None else []):
            on_board_info |= {str(getattr(i, "id", i)) for i in (getattr(artifact, "carried_information", None) or [])}
            on_board_rules |= {str(r) for r in (getattr(artifact, "carried_rules", None) or [])}
            if artifact.artifact_type == "knowledge_note" and isinstance(artifact.content, dict):
                posted |= {(e.get("kind"), e.get("element_id"), e.get("project_id")) for e in artifact.content.get("entries", [])}
        task_id = getattr(getattr(sim_state, "task_model", None), "task_id", None) or "mars_colony"
        relevant = plan_relevant_dik_ids(load_support_reasoning(task_id))
        out = []
        evidence = sorted(i.id for i in self.mental_model["information"] if i.id in relevant and i.id not in on_board_info and ("evidence", i.id, None) not in posted)
        out += [{"kind": "evidence", "element_id": eid} for eid in evidence[:2]]
        rules = sorted({normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if str(normalize_rule_token(r)).startswith("K_")})
        out += [{"kind": "claim", "element_id": rid} for rid in [r for r in rules if r not in on_board_rules and ("claim", r, None) not in posted][:2]]
        gaps = sorted(str(g).partition(":")[2] for g in self.known_gaps if str(g).split(":")[0] in {"information", "data", "rule"})
        out += [{"kind": "uncertainty", "element_id": eid} for eid in [g for g in gaps if ("uncertainty", g, None) not in posted][:2]]
        task_model = getattr(sim_state, "task_model", None)
        construction = getattr(environment, "construction", None)
        for pid, project in sorted((getattr(construction, "projects", None) or {}).items()):
            if len([c for c in out if c["kind"] == "design_note"]) >= 2:
                break
            if not isinstance(project, dict) or str(project.get("status") or "") == "complete":
                continue
            for rule_id in project.get("expected_rules", []) or []:
                definition = (getattr(task_model, "rules", None) or {}).get(rule_id)
                for kid in (getattr(definition, "required_knowledge", None) or []):
                    if kid in rules and ("design_note", kid, pid) not in posted and not any(c["kind"] == "design_note" and c["element_id"] == kid and c.get("project_id") == pid for c in out):
                        out.append({"kind": "design_note", "element_id": kid, "project_id": pid})
                        break
        return out

    def _reference_tokens(self, element_id):
        return {f"information:{element_id}", f"data:{element_id}", f"rule:{normalize_rule_token(element_id)}"}

    def _execute_knowledge_externalization(self, action, environment, sim_state):
        """Write one grounded knowledge entry onto the shared workspace artifact. Returns the entry, or None when it is blocked."""
        args = dict(action.get("action_args") or {})
        kind, eid, pid = str(args.get("kind")), str(args.get("element_id")), args.get("project_id") or None
        held = self._held_tokens()
        references_held = bool(self._reference_tokens(eid) & held)
        if kind == "uncertainty":
            if references_held:
                self._emit_event(sim_state, "knowledge_externalization_blocked", {"kind": kind, "element_id": eid, "reason": "no_longer_a_gap"})
                return None
        elif not references_held:
            self._emit_event(sim_state, "knowledge_externalization_blocked", {"kind": kind, "element_id": eid, "reason": "reference_not_held"})
            return None
        manager = sim_state.team_knowledge_manager
        artifact = manager.artifacts.get("knowledge_workspace")
        created = artifact is None
        if created:
            artifact = manager.externalize_artifact(
                "knowledge_workspace", "knowledge_note", "Shared knowledge workspace", {"entries": []}, self.name, sim_state.time, contributors=[self.name],
            )
        entries = artifact.content.setdefault("entries", [])
        if any(e.get("kind") == kind and e.get("element_id") == eid and e.get("project_id") == pid for e in entries):
            self._emit_event(sim_state, "knowledge_externalization_blocked", {"kind": kind, "element_id": eid, "reason": "already_on_workspace"})
            return None
        entries.append({"kind": kind, "element_id": eid, "project_id": pid, "author": self.name, "time": float(sim_state.time)})
        if self.name not in artifact.contributors:
            artifact.contributors.append(self.name)
        artifact.knowledge_summary.append(f"{kind}:{eid}")
        carried = None
        if kind != "uncertainty":
            info = next((i for i in self.mental_model["information"] if i.id == eid), None)
            rule = next((r for r in self.mental_model["knowledge"].rules if normalize_rule_token(r) == normalize_rule_token(eid)), None)
            if info is not None and info not in artifact.carried_information:
                artifact.carried_information.append(info)
                carried = f"information:{eid}"
                self._stamp_artifact_versions(artifact, [info.id], sim_state)
            elif rule is not None and normalize_rule_token(rule) not in artifact.carried_rules:
                artifact.carried_rules.append(normalize_rule_token(rule))
                carried = f"rule:{normalize_rule_token(rule)}"
                self._stamp_artifact_versions(artifact, [normalize_rule_token(rule)], sim_state)
        if pid and getattr(environment, "construction", None) is not None:
            environment.construction.record_project_epistemic_externalization(
                pid, entry_type=kind, note=f"{kind}: {eid}", references=[eid], actor=self.name, sim_time=sim_state.time,
            )
        metrics = self.experimental_metrics
        if kind == "uncertainty":
            metrics["uncertainties_externalized"] = int(metrics.get("uncertainties_externalized", 0)) + 1
        else:
            metrics["externalization_episodes"] += 1
            metrics["knowledge_externalizations"] = int(metrics.get("knowledge_externalizations", 0)) + 1
            metrics["externalized_dik_elements"] = int(metrics.get("externalized_dik_elements", 0)) + 1
        self.artifact_coordination_state["last_externalized_time"] = float(sim_state.time)
        payload = {"artifact_id": artifact.artifact_id, "kind": kind, "element_id": eid, "project_id": pid, "carried": carried}
        self._emit_event(sim_state, "knowledge_externalized", payload)
        if not created:
            self._emit_event(sim_state, "shared_artifact_contribution", {**payload, "contributors": list(artifact.contributors)})
        return entries[-1]

    def _workspace_externalization_gap_exists(self, environment):
        construction = getattr(environment, "construction", None)
        projects = getattr(construction, "projects", {}) if construction is not None else {}
        required_categories = {"claim", "evidence", "uncertainty"}
        for project in projects.values():
            if not isinstance(project, dict):
                continue
            status = str(project.get("status") or "")
            if status in {"complete", "ready_for_validation"}:
                continue
            entries = list((project.get("epistemic_workspace") or {}).get("entries") or [])
            covered = {str(entry.get("entry_type") or "").strip().lower() for entry in entries}
            if len(required_categories - covered) > 0:
                return True
        return False

    @staticmethod
    def _artifact_version_signature(artifact):
        """Content/version identity of an artifact, excluding consultation bookkeeping (uptake, consulted_by)."""
        import hashlib
        import json

        content = artifact.content if isinstance(artifact.content, dict) else {}
        if artifact.artifact_type == "team_plan":
            # What a plan SAYS (status, goals, targets, assignments), not response bookkeeping (supporters, event times).
            content = {k: content.get(k) for k in ("status", "goal_ids", "goal_summary", "project_targets", "assignments_by_role", "blocked_reasons")}
        elif artifact.artifact_id.startswith("construction:"):
            content = {}  # the summary line carries the state; provenance timelines only grow
        payload = json.dumps(
            {
                "summary": "" if artifact.artifact_type == "team_plan" else artifact.summary,  # a plan summary embeds its own id
                "validation": artifact.validation_state,
                "content": content,
                "knowledge": list(artifact.knowledge_summary or []),
                "carried": sorted(str(getattr(i, "id", i)) for i in (getattr(artifact, "carried_information", None) or [])) + sorted("rule:" + str(r) for r in (getattr(artifact, "carried_rules", None) or [])),
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _artifact_preference_key(artifact):
        return (
            artifact.artifact_type == "team_plan" and str((artifact.content or {}).get("status", "")).lower() == "committed",
            artifact.artifact_type == "team_plan",
            artifact.validation_state == "validated",
            artifact.uptake_count,
        )

    def _artifact_consult_reasons(self, aid, artifact, held_info, blocker_category, goal):
        """Why reading this artifact now could teach the agent something (empty list = nothing new)."""
        signature = self._artifact_version_signature(artifact)
        seen = self.artifact_consult_sig_memory.get(signature)
        reasons = []
        carried_new = sorted(str(i.id) for i in (getattr(artifact, "carried_information", None) or []) if getattr(i, "id", None) not in held_info)
        held_rule_ids = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules}
        carried_new += sorted("rule:" + str(r) for r in (getattr(artifact, "carried_rules", None) or []) if normalize_rule_token(r) not in held_rule_ids)
        if seen is None:
            reasons.append("artifact_changed_since_consult" if aid in self.artifact_consult_memory else "unseen")
        if carried_new:
            reasons.append("carries_unheld_dik")
        if seen is not None and not reasons:
            if blocker_category and str(blocker_category) not in {"none", ""} and seen.get("blocker_category") != blocker_category:
                reasons.append("blocker_context_changed")
            elif goal and seen.get("goal") != goal:
                reasons.append("goal_context_changed")
        return reasons, carried_new

    def _planless_consult(self):
        return (
            str(getattr(self.current_plan, "trigger_reason", "") or "") == "no_active_plan"
            or str((self.control_state or {}).get("last_transition_reason", "") or "") == "no_active_plan"
        )

    def _consult_assessment(self, environment, sim_state=None):
        """Read-only: would consulting a team artifact now tell this agent anything new?

        Useful when an artifact is unseen, changed since this agent last read it, carries information the agent does
        not hold, or the agent's blocker/goal context changed since the last read. Otherwise the consultation is
        redundant (same version, nothing to gain). Mutates nothing.
        """
        artifacts = {
            aid: a
            for aid, a in dict(getattr(getattr(sim_state, "team_knowledge_manager", None), "artifacts", {}) or {}).items()
            if not (a.artifact_type == "team_plan" and isinstance(a.content, dict) and a.content.get("status") in {"expired", "superseded"})
        }
        if self._planless_consult():
            # With no active plan only a team plan can be consulted (others are skipped at execution), so only those count.
            artifacts = {aid: a for aid, a in artifacts.items() if a.artifact_type == "team_plan" and not self._in_cooldown("planless_consult_artifact", aid, sim_state=sim_state)}
        if not artifacts:
            return {"has_artifacts": False, "useful": False, "reasons": [], "artifact_id": None, "suppression_reason": "no_artifacts"}
        _, held_info, _ = self._held_dik_ids()
        context = self._artifact_coordination_context_signature(environment, sim_state=sim_state)
        blocker_category = context.get("blocker_category")
        goal = str(self.goal or "")
        rows = []
        for aid, artifact in artifacts.items():
            reasons, carried_new = self._artifact_consult_reasons(aid, artifact, held_info, blocker_category, goal)
            rows.append((aid, artifact, reasons, carried_new))
        useful = [r for r in rows if r[2]]
        pool = useful or rows
        best = sorted(pool, key=lambda r: self._artifact_preference_key(r[1]), reverse=True)[0]
        aid, artifact, reasons, carried_new = best
        return {
            "has_artifacts": True,
            "useful": bool(reasons),
            "artifact_id": aid,
            "reasons": list(reasons),
            "artifact_changed_since_consult": "artifact_changed_since_consult" in reasons,
            "carries_unheld_dik": carried_new,
            "artifact_type": artifact.artifact_type,
            "blocker_relevant": "blocker_context_changed" in reasons,
            "goal_relevant": "goal_context_changed" in reasons,
            "suppression_reason": None if reasons else "same_version_no_new_context",
        }

    def _artifact_action_is_redundant(self, action_type, environment, sim_state=None, artifact_id=None):
        state = self.artifact_coordination_state
        context = self._artifact_coordination_context_signature(environment, sim_state=sim_state)
        closure_active_elsewhere = False
        for project in getattr(environment.construction, "projects", {}).values():
            if not isinstance(project, dict):
                continue
            if str(project.get("status")) != "ready_for_validation":
                continue
            owner = str(project.get("closure_owner") or "")
            closure_status = str(project.get("closure_status") or "")
            if owner and owner != self.name and closure_status in {"assigned", "in_progress"}:
                closure_active_elsewhere = True
                break
        if closure_active_elsewhere and action_type in {
            ExecutableActionType.CONSULT_TEAM_ARTIFACT.value,
            ExecutableActionType.EXTERNALIZE_PLAN.value,
        }:
            return True
        last_ctx = state.get("last_context_signature") or {}
        now_ts = context["now_ts"]
        if action_type == ExecutableActionType.CONSULT_TEAM_ARTIFACT.value:
            same_artifact = bool(artifact_id) and str(state.get("last_consulted_artifact_id")) == str(artifact_id)
            recent_consult = same_artifact and (now_ts - float(state.get("last_consulted_time", -999.0) or -999.0)) <= 4.0
            no_novelty = (
                context["dik_change_time"] <= float(state.get("last_consulted_time", -999.0) or -999.0)
                and context["assignment_signature"] == last_ctx.get("assignment_signature")
                and context["plan_event_time"] == last_ctx.get("plan_event_time")
                and context["construction_signature"] == last_ctx.get("construction_signature")
                and context["blocker_category"] == last_ctx.get("blocker_category")
            )
            return bool(recent_consult and no_novelty)
        if action_type == ExecutableActionType.EXTERNALIZE_PLAN.value:
            recent_externalization = (now_ts - float(state.get("last_externalized_time", -999.0) or -999.0)) <= 6.0
            same_signature = state.get("last_externalized_plan_signature") == (
                context["plan_id"],
                context["plan_event_time"],
                context["assignment_signature"],
                context["construction_signature"],
                context["blocker_category"],
            )
            no_novelty = (
                context["dik_change_time"] <= float(state.get("last_externalized_time", -999.0) or -999.0)
                and context["assignment_signature"] == last_ctx.get("assignment_signature")
                and context["plan_event_time"] == last_ctx.get("plan_event_time")
                and context["construction_signature"] == last_ctx.get("construction_signature")
            )
            return bool(recent_externalization and same_signature and no_novelty)
        return False

    def _adopt_artifact_information(self, artifact, sim_state):
        """Artifact-mediated acquisition: take the information objects the author externalized that this agent lacks."""
        gained = 0
        _, held_info, _ = self._held_dik_ids()
        dik_on = self._dik_errors_active() or bool(getattr(artifact, "carried_variants", None))
        carried_variants = dict(getattr(artifact, "carried_variants", None) or {})
        author_role = self._agent_role_by_name(sim_state, artifact.author) if dik_on else ""
        for info in list(getattr(artifact, "carried_information", None) or []):
            if getattr(info, "id", None) in held_info:
                if dik_on:
                    self._encode_dik_version(info.id, carried_variants.get(info.id, 0), sim_state, via="artifact", source=artifact.author, source_role=author_role, newly_acquired=False)
                continue
            self.mental_model["information"].add(info)
            if dik_on:
                self._encode_dik_version(info.id, carried_variants.get(info.id, 0), sim_state, via="artifact", source=artifact.author, source_role=author_role, newly_acquired=True)
            gained += 1
            self.known_gaps.discard(f"information:{info.id}")
            if self.name not in info.acquired_by:
                info.acquired_by[self.name] = {"mode": "artifact", "from": artifact.author, "artifact_id": artifact.artifact_id}
            DIK_LOG.append({"time": getattr(sim_state, "time", 0.0), "agent": self.name, "type": "Information", "id": info.id, "mode": "artifact", "from": artifact.author})
            self._emit_event(sim_state, "dik_acquired_from_artifact", {"agent": self.name, "information_id": info.id, "artifact_id": artifact.artifact_id, "author": artifact.author})
        held_rules = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules}
        for rule in list(getattr(artifact, "carried_rules", None) or []):
            rid = normalize_rule_token(rule)
            if rid in held_rules:
                if dik_on:
                    self._encode_dik_version(rid, carried_variants.get(rid, 0), sim_state, via="artifact", source=artifact.author, source_role=author_role, newly_acquired=False)
                continue
            self.mental_model["knowledge"].add_rule(rule, [artifact.artifact_id])
            if dik_on:
                self._encode_dik_version(rid, carried_variants.get(rid, 0), sim_state, via="artifact", source=artifact.author, source_role=author_role, newly_acquired=True)
            gained += 1
            self.known_gaps.discard(f"rule:{normalize_rule_token(rule)}")
            self.known_gaps.discard(f"missing_expected_rule:{normalize_rule_token(rule)}")
            DIK_LOG.append({"time": getattr(sim_state, "time", 0.0), "agent": self.name, "type": "Knowledge", "id": rule, "mode": "artifact", "from": artifact.author})
            self._emit_event(sim_state, "dik_acquired_from_artifact", {"agent": self.name, "rule_id": normalize_rule_token(rule), "artifact_id": artifact.artifact_id, "author": artifact.author})
        if gained:
            self.last_dik_change_time = float(getattr(sim_state, "time", 0.0))
        return gained

    def _attach_carried_information(self, artifact, sim_state):
        """The author externalizes the plan-relevant information it holds (task-declared); fidelity may drop one item."""
        from modules.support_reasoning import load_support_reasoning, plan_relevant_dik_ids

        if artifact is None:
            return
        artifact.carried_information = self._author_carried_information(sim_state)
        self._stamp_artifact_versions(artifact, [i.id for i in artifact.carried_information], sim_state)

    def _author_carried_information(self, sim_state):
        from modules.support_reasoning import load_support_reasoning, plan_relevant_dik_ids

        relevant = plan_relevant_dik_ids(load_support_reasoning(getattr(getattr(sim_state, "task_model", None), "task_id", None) or "mars_colony"))
        held = sorted((i for i in self.mental_model["information"] if getattr(i, "id", None) in relevant), key=lambda i: str(i.id))
        fidelity = (self._hook_value("construction_fidelity", "start_construction", "fidelity_score", default=0.5) + self._trait_value("rule_accuracy")) / 2.0
        if held and fidelity < 0.5:
            held = held[:-1]
        return held

    def _contribute_to_live_plan_artifact(self, sim_state):
        """Single-active-plan rule refused a competing plan: the author's externalised knowledge still goes on the workspace, attached to the
        plan already there. The plan itself (goals, targets, assignments, status) is untouched. Returns the DIK ids newly added."""
        manager = getattr(sim_state, "team_knowledge_manager", None)
        live = [a for a in (manager.artifacts.values() if manager is not None else []) if a.artifact_type == "team_plan" and isinstance(a.content, dict) and a.content.get("status") in {"proposed", "committed"}]
        if not live:
            return []
        target = live[0]
        have = {str(getattr(i, "id", i)) for i in (getattr(target, "carried_information", None) or [])}
        added = [i for i in self._author_carried_information(sim_state) if str(getattr(i, "id", i)) not in have]
        if added:
            target.carried_information = sorted([*(getattr(target, "carried_information", None) or []), *added], key=lambda i: str(getattr(i, "id", i)))
            self._stamp_artifact_versions(target, [str(getattr(i, "id", i)) for i in added], sim_state)
            if self.name not in target.contributors:
                target.contributors.append(self.name)
        return [str(getattr(i, "id", i)) for i in added]

    def _record_artifact_consult(self, artifact_id, environment, sim_state=None, dik_gained=0, useful=False):
        artifact = getattr(getattr(sim_state, "team_knowledge_manager", None), "artifacts", {}).get(artifact_id)
        if artifact is not None:
            ctx = self._artifact_coordination_context_signature(environment, sim_state=sim_state)
            self.artifact_consult_sig_memory[self._artifact_version_signature(artifact)] = {"blocker_category": ctx.get("blocker_category"), "goal": str(self.goal or ""), "time": ctx["now_ts"]}
            self.artifact_consult_memory[artifact_id] = {
                "signature": self._artifact_version_signature(artifact),
                "time": ctx["now_ts"],
                "blocker_category": ctx.get("blocker_category"),
                "goal": str(self.goal or ""),
                "dik_gained": int(dik_gained),
            }
        state = self.artifact_coordination_state
        state["last_consult_useful"] = bool(useful)
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if str(state.get("last_consulted_artifact_id")) == str(artifact_id):
            state["consecutive_same_artifact_consults"] = int(state.get("consecutive_same_artifact_consults", 0) or 0) + 1
        else:
            state["consecutive_same_artifact_consults"] = 1
        state["last_consulted_artifact_id"] = artifact_id
        state["last_consulted_time"] = now_ts
        state["last_consulted_signature"] = self._artifact_coordination_context_signature(environment, sim_state=sim_state)
        state["last_context_signature"] = dict(state["last_consulted_signature"])
        state["repeated_suppressed_artifact_action_count"] = 0
        state["escape_hatch_pending"] = False

    def _record_plan_externalization(self, environment, sim_state=None):
        state = self.artifact_coordination_state
        context = self._artifact_coordination_context_signature(environment, sim_state=sim_state)
        state["last_externalized_time"] = context["now_ts"]
        state["last_externalized_plan_signature"] = (
            context["plan_id"],
            context["plan_event_time"],
            context["assignment_signature"],
            context["construction_signature"],
            context["blocker_category"],
        )
        state["last_context_signature"] = dict(context)
        state["repeated_suppressed_artifact_action_count"] = 0
        state["escape_hatch_pending"] = False

    def _record_artifact_suppression(self, artifact_id, sim_state=None):
        state = self.artifact_coordination_state
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if str(state.get("last_suppressed_artifact_id")) == str(artifact_id):
            state["repeated_suppressed_artifact_action_count"] = int(state.get("repeated_suppressed_artifact_action_count", 0) or 0) + 1
        else:
            state["repeated_suppressed_artifact_action_count"] = 1
        state["last_suppressed_artifact_id"] = artifact_id
        state["last_suppressed_time"] = now_ts

    def _should_force_artifact_escape_hatch(self, artifact_id, sim_state=None):
        state = self.artifact_coordination_state
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        repeated = int(state.get("repeated_suppressed_artifact_action_count", 0) or 0)
        same_artifact = str(state.get("last_suppressed_artifact_id")) == str(artifact_id)
        last_progress = float(state.get("last_non_artifact_progress_time", -1.0) or -1.0)
        no_recent_progress = last_progress < 0.0 or (now_ts - last_progress) >= 3.0
        return bool(same_artifact and repeated >= 2 and no_recent_progress)

    def _choose_whiteboard_escape_decision(self, environment, sim_state=None):
        role_source = f"{self.role}_Info"
        if role_source in environment.knowledge_packets:
            role_mem = self.source_memory_state.get(role_source, {})
            if not bool(role_mem.get("ever_inspected")):
                return BrainDecision(
                    selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    target_id=role_source,
                    reason_summary="Whiteboard escape hatch: force missing role brief inspection.",
                    confidence=0.86,
                )
        if self._can_attempt_verbal_plan_communication(sim_state):
            return BrainDecision(
                selected_action=ExecutableActionType.COMMUNICATE,
                reason_summary="Whiteboard escape hatch: force verbal coordination after repeated suppression.",
                confidence=0.78,
            )
        return BrainDecision(
            selected_action=ExecutableActionType.REASSESS_PLAN,
            reason_summary="Whiteboard escape hatch: reassess away from redundant artifact loop.",
            confidence=0.74,
        )



    def _held_dik_ids(self):
        data_ids = {d.id for d in self.mental_model["data"]}
        info_ids = {i.id for i in self.mental_model["information"]}
        knowledge_ids = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules}
        return data_ids, info_ids, knowledge_ids

    def _snapshot_dik_provenance(self, sim_state=None):
        held_data_ids, held_information_ids, held_rule_ids = self._held_dik_ids()
        _, _, team_rule_ids = self._team_validated_ids(sim_state=sim_state)
        return {
            "held_data_ids_at_build": sorted(held_data_ids),
            "held_information_ids_at_build": sorted(held_information_ids),
            "held_rule_ids_at_build": sorted(held_rule_ids),
            "team_rule_snapshot_ids": sorted(normalize_rule_token(r) for r in team_rule_ids if normalize_rule_token(r)),
        }

    def _refresh_construction_provenance(self, environment, project_id, *, sim_state=None, event="construction_update"):
        construction = getattr(environment, "construction", None)
        if construction is None or not hasattr(construction, "update_project_provenance"):
            return
        snapshot = self._snapshot_dik_provenance(sim_state=sim_state)
        construction.update_project_provenance(
            project_id,
            event=event,
            actor=self.name,
            sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
            held_data_ids=snapshot["held_data_ids_at_build"],
            held_information_ids=snapshot["held_information_ids_at_build"],
            held_rule_ids=snapshot["held_rule_ids_at_build"],
            team_rule_snapshot_ids=snapshot["team_rule_snapshot_ids"],
        )

    def _team_validated_ids(self, sim_state=None):
        if sim_state is None or not hasattr(sim_state, "team_knowledge_manager"):
            return set(), set(), set()
        keys = set(sim_state.team_knowledge_manager.validated_knowledge.keys())
        data_ids = {k.split(":", 1)[1] for k in keys if isinstance(k, str) and k.startswith("data:") and ":" in k}
        info_ids = {k.split(":", 1)[1] for k in keys if isinstance(k, str) and k.startswith("information:") and ":" in k}
        rule_ids = {k.split(":", 1)[1] for k in keys if isinstance(k, str) and k.startswith("rule:") and ":" in k}
        return data_ids, info_ids, rule_ids

    def _create_dik_object_from_element(self, element, source_id):
        tags = [element.role_scope, element.phase_scope, element.element_type]
        if element.element_type == "data":
            return Data(element.element_id, element.description, source=source_id, tags=tags)
        if element.element_type == "information":
            return Information(element.element_id, element.description, source=source_id, tags=tags)
        return None

    def _apply_task_derivations(self, sim_state=None, trigger_source=None):
        if not getattr(self, "task_model", None):
            return

        now = getattr(self, "current_time", 0.0)
        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        team_data_ids, team_info_ids, team_rule_ids = self._team_validated_ids(sim_state=sim_state)
        held_ids = data_ids | info_ids | knowledge_ids | team_data_ids | team_info_ids | team_rule_ids

        ready_count = 0
        attempted_count = 0
        for derivation in self.task_model.derivations.values():
            if not derivation.enabled or derivation.derivation_id in self.executed_derivations:
                continue

            required = set(derivation.required_inputs)
            if required and not required.issubset(held_ids):
                if sim_state is not None and trigger_source is not None:
                    self._emit_event(
                        sim_state,
                        "derivation_blocked_missing_prereq",
                        {
                            "derivation_id": derivation.derivation_id,
                            "missing_required_inputs": sorted(required - held_ids),
                            "trigger_source": trigger_source,
                        },
                    )
                continue
            if derivation.min_required_count and len(required & held_ids) < derivation.min_required_count:
                continue

            ready_count += 1
            if sim_state is not None:
                self._emit_event(
                    sim_state,
                    "derivation_prerequisites_satisfied",
                    {
                        "derivation_id": derivation.derivation_id,
                        "required_inputs": sorted(required),
                        "trigger_source": trigger_source,
                    },
                )

            output_id = derivation.output_element_id
            element = self.task_model.dik_elements.get(output_id)
            if element is None or not element.enabled:
                if sim_state is not None:
                    self._emit_event(
                        sim_state,
                        "derivation_ready_but_not_attempted",
                        {
                            "derivation_id": derivation.derivation_id,
                            "reason": "output_disabled_or_missing",
                            "output_element_id": output_id,
                            "trigger_source": trigger_source,
                        },
                    )
                continue

            attempted_count += 1
            hook_target = "transform_information_to_knowledge" if (derivation.output_type == "knowledge" or element.element_type == "knowledge") else "transform_data_to_information"
            prior_attempts = int(self.derivation_attempt_counts.get(derivation.derivation_id, 0))
            retry_bonus = min(0.12, 0.03 * prior_attempts)
            context_modifier = self._derivation_context_modifier(derivation)
            derivation_allowed, attempt_payload = self._attempt_epistemic_transition(
                hook_target=hook_target,
                sim_state=sim_state,
                event_payload={
                    "derivation_id": derivation.derivation_id,
                    "output_element_id": output_id,
                    "required_inputs": sorted(required),
                    "trigger_source": trigger_source,
                    "attempt_index": prior_attempts + 1,
                },
                attempt_event="derivation_attempted",
                failed_event="derivation_failed",
                context_modifier=context_modifier,
                retry_bonus=retry_bonus,
            )
            self.derivation_attempt_counts[derivation.derivation_id] = prior_attempts + 1
            if not derivation_allowed:
                self.activity_log.append(
                    f"Derivation attempt failed {derivation.derivation_id} "
                    f"(p={attempt_payload['success_probability']:.2f}, roll={attempt_payload['stochastic_roll']:.2f})"
                )
                continue

            produced = False
            rule_ready_not_adopted = False
            if derivation.output_type == "knowledge" or element.element_type == "knowledge":
                if output_id not in self.mental_model["knowledge"].rules:
                    if sim_state is not None:
                        self._emit_event(
                            sim_state,
                            "rule_candidate_generated",
                            {
                                "derivation_id": derivation.derivation_id,
                                "rule_id": output_id,
                                "required_inputs": sorted(required),
                                "trigger_source": trigger_source,
                            },
                        )
                    self.mental_model["knowledge"].add_rule(output_id, sorted(required), inferred_by_agents=[self.name])
                    produced = True
                else:
                    rule_ready_not_adopted = True
            elif derivation.output_type == "information" or element.element_type == "information":
                if output_id not in info_ids:
                    info_obj = self._create_dik_object_from_element(element, source_id=f"DRV:{derivation.derivation_id}")
                    if info_obj is not None:
                        self.mental_model["information"].add(info_obj)
                        produced = True
            elif derivation.output_type == "data" or element.element_type == "data":
                if output_id not in data_ids:
                    data_obj = self._create_dik_object_from_element(element, source_id=f"DRV:{derivation.derivation_id}")
                    if data_obj is not None:
                        self.mental_model["data"].add(data_obj)
                        produced = True

            if produced and self.dik_belief_variants:
                self._inherit_wrong_inputs(output_id, sorted(required), sim_state)
            if produced:
                event = {
                    "time": now,
                    "agent": self.name,
                    "derivation_id": derivation.derivation_id,
                    "output_element_id": output_id,
                    "derivation_kind": derivation.derivation_kind,
                    "required_inputs": sorted(required),
                    "trigger_source": trigger_source,
                }
                self.executed_derivations.add(derivation.derivation_id)
                self.derivation_events.append(event)
                self.derivation_attempt_counts.pop(derivation.derivation_id, None)
                self.activity_log.append(f"Executed derivation {derivation.derivation_id} -> {output_id}")
                DIK_LOG.append({
                    "time": now,
                    "agent": self.name,
                    "type": "Derivation",
                    "id": derivation.derivation_id,
                    "mode": "derived",
                    "from": sorted(required),
                })
                self.last_dik_change_time = now
                if sim_state is not None:
                    self._emit_event(sim_state, "derivation_succeeded", event)
                    sim_state.logger.log_event(now, "dik_derivation_executed", event)
                    if output_id in self.mental_model["knowledge"].rules:
                        self._emit_event(sim_state, "rule_adopted", {"rule_id": output_id, "adoption_mode": "derived", "derivation_id": derivation.derivation_id})
            else:
                if sim_state is not None:
                    self._emit_event(
                        sim_state,
                        "derivation_attempted_no_output",
                        {
                            "derivation_id": derivation.derivation_id,
                            "output_element_id": output_id,
                            "reason": "output_already_held_or_not_materialized",
                            "trigger_source": trigger_source,
                        },
                    )
                    if rule_ready_not_adopted:
                        self._emit_event(
                            sim_state,
                            "rule_ready_but_not_adopted",
                            {
                                "derivation_id": derivation.derivation_id,
                                "rule_id": output_id,
                                "reason": "rule_already_present",
                                "trigger_source": trigger_source,
                            },
                        )

        if sim_state is not None and ready_count > 0 and attempted_count == 0:
            self._emit_event(
                sim_state,
                "derivation_ready_but_not_attempted",
                {
                    "ready_count": ready_count,
                    "reason": "ready_derivations_filtered_before_execution",
                    "trigger_source": trigger_source,
                },
            )

    def _build_readiness_score(self):
        info_count = len(self.mental_model["information"])
        knowledge_count = len(self.mental_model["knowledge"].rules)
        inspected_sources = sum(1 for state in self.source_inspection_state.values() if state == "inspected")
        artifact_count = len([p for p in self.memory_seen_packets if isinstance(p, str) and p.startswith("whiteboard:")])
        return info_count + (2 * knowledge_count) + inspected_sources + min(artifact_count, 1)

    def _effective_knowledge_for_readiness(self, sim_state=None):
        info_ids = {i.id for i in self.mental_model["information"]}
        knowledge_ids = {str(r).strip() for r in self.mental_model["knowledge"].rules if str(r).strip()}
        rule_ids = {normalize_rule_token(r) for r in knowledge_ids}
        _, team_info_ids, team_rule_ids = self._team_validated_ids(sim_state=sim_state)
        info_ids.update(team_info_ids)
        rule_ids.update(normalize_rule_token(r) for r in team_rule_ids)
        if getattr(self, "task_model", None):
            for rule in self.task_model.rules.values():
                if not rule.enabled:
                    continue
                needed_k = {k for k in rule.required_knowledge if k}
                needed_i = {i for i in rule.required_information if i}
                if needed_k.issubset(knowledge_ids) and needed_i.issubset(info_ids):
                    rule_ids.add(rule.rule_id)
        return info_ids, rule_ids

    @staticmethod
    def _is_typed_start(decision):
        return decision.selected_action == ExecutableActionType.START_CONSTRUCTION and bool(str(decision_action_args(decision).get("structure_type") or "").strip())

    def _construction_project_for_action(self, decision, action, environment, *, probe_only=False):
        if self._is_typed_start(decision) and action.get("project_id") in environment.construction.projects:
            return action.get("project_id")  # the project this START committed to create
        requested_project_id = decision.target_id or action.get("project_id")
        if requested_project_id in environment.construction.projects:
            return requested_project_id
        if requested_project_id:
            # Resolution never creates a project: creation belongs to the committed typed START only.
            resolved_project_id = environment.construction.resolve_project_id(
                requested_project_id,
                create_if_missing=False,
                unambiguous_only=True,
            )
            if resolved_project_id:
                return resolved_project_id
            if probe_only:
                return None
        unfinished_projects = [p for p in environment.construction.projects.values() if isinstance(p, dict) and str(p.get("status")) != "complete"]
        if len(unfinished_projects) > 1:
            # Several unfinished projects and no exact target: the Mecha does not pick one for the Pilot.
            return None
        if decision.selected_action in {ExecutableActionType.VALIDATE_CONSTRUCTION, ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION}:
            if probe_only:
                return None
            closure_project_id = self._live_project_closure_commitment(environment)
            if closure_project_id:
                return closure_project_id
            ready_projects = [
                p for p in environment.construction.projects.values()
                if isinstance(p, dict) and str(p.get("status")) == "ready_for_validation"
            ]
            if ready_projects:
                ready_projects.sort(key=lambda p: str(p.get("id", "")))
                return ready_projects[0].get("id")
            return None
        build_selection = self._select_build_target(
            environment,
            require_readiness=False,
            include_project=True,
            action_type=getattr(decision.selected_action, "value", decision.selected_action),
            requested_project_id=requested_project_id,
            require_supplied_target=probe_only,
        )
        if isinstance(build_selection, dict):
            return build_selection.get("project_id")
        return None

    def _project_still_viable_for_binding(self, environment, project_id, *, include_complete=False):
        if str(project_id or "") == "bridge_bc":
            bridge = getattr(environment.construction, "bridges", {}).get("bridge_bc")
            return bridge is not None and (include_complete or str(getattr(bridge, "status", "")) != "complete")
        project = environment.construction.projects.get(project_id) if project_id else None
        if not isinstance(project, dict):
            return False
        status = str(project.get("status") or "")
        if status == "complete" and not include_complete:
            return False
        return True

    def _acquire_project_focus_for_action(self, environment, *, action_type=None, requested_project_id=None, sim_state=None, reason=None):
        """Ground the project the Pilot named; never choose one for it. Returns None when there is no viable named project."""
        reason_tag = str(reason or "project_focus_acquire")
        requested = str(requested_project_id or "")
        if requested and self._project_still_viable_for_binding(environment, requested):
            self._emit_event(sim_state, "project_focus_reacquired_for_action", {"project_id": requested, "source": "requested", "reason": reason_tag})
            return requested
        signature = (requested, str(action_type), reason_tag)
        if getattr(self, "_last_focus_not_substituted", None) != signature:
            self._last_focus_not_substituted = signature
            self._emit_event(
                sim_state,
                "project_focus_not_substituted",
                {"requested_project_id": requested or None, "action_type": action_type, "reason": reason_tag},
            )
        return None

    def _bind_project_to_decision_if_needed(self, decision, environment, *, sim_state=None, reason=None):
        project_actions = {
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
        }
        if decision.selected_action not in project_actions:
            return decision
        if self._is_typed_start(decision):
            return decision  # an explicit new-project START is not a project the Mecha may rebind to another one
        project_id = decision.target_id
        if not self._project_still_viable_for_binding(environment, project_id):
            project_id = self._acquire_project_focus_for_action(
                environment,
                action_type=decision.selected_action.value,
                requested_project_id=decision.target_id,
                sim_state=sim_state,
                reason=reason,
            )
        if project_id and str(project_id) != str(decision.target_id or ""):
            if reason == "readiness_unlocked":
                self._emit_event(
                    sim_state,
                    "readiness_unlock_bound_to_project",
                    {"project_id": project_id, "selected_action": decision.selected_action.value},
                )
            return BrainDecision(
                selected_action=decision.selected_action,
                target_id=project_id,
                target_zone=decision.target_zone,
                goal_update=decision.goal_update,
                reason_summary=decision.reason_summary,
                confidence=decision.confidence,
                next_steps=list(decision.next_steps or []),
                plan_steps=list(decision.plan_steps or []),
                assumptions=list(decision.assumptions or []),
                requests_for_context=list(decision.requests_for_context or []),
            )
        return decision

    def _no_active_plan_successor_for_materially_satisfied_project(self, decision, environment, *, sim_state=None):
        if decision.selected_action != ExecutableActionType.TRANSPORT_RESOURCES:
            return decision
        project_id = decision.target_id or self._acquire_project_focus_for_action(
            environment,
            action_type=ExecutableActionType.TRANSPORT_RESOURCES.value,
            requested_project_id=decision.target_id,
            sim_state=sim_state,
            reason="no_active_plan_successor_probe",
        )
        if not self._project_still_viable_for_binding(environment, project_id):
            return decision
        if self._bridge_needs_transport(environment, project_id):
            return decision  # unfinished capacity-unlock bridge: real transport work, not a satisfied project
        project = environment.construction.projects.get(project_id) if project_id else None
        if self._project_needs_transport(project):
            return decision

        self._emit_event(
            sim_state,
            "materially_satisfied_transport_fallback_blocked",
            {"project_id": project_id, "selected_action": decision.selected_action.value},
        )

        def _project_action_viable(action_type):
            probe = BrainDecision(selected_action=action_type, target_id=project_id, confidence=max(0.74, float(decision.confidence or 0.0)))
            translated_probe = {
                "type": "construct" if action_type in {
                    ExecutableActionType.START_CONSTRUCTION,
                    ExecutableActionType.CONTINUE_CONSTRUCTION,
                    ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
                    ExecutableActionType.VALIDATE_CONSTRUCTION,
                } else "idle",
                "decision_action": action_type.value,
                "project_id": project_id,
            }
            blockers, _ = self._construction_action_blockers(probe, translated_probe, environment, sim_state=sim_state)
            partitioned = self._partition_action_blockers(blockers)
            return not bool(partitioned["hard_blockers"])

        next_action = None
        if (
            self._project_materially_ready_for_build(project)
            and self._project_has_incomplete_build_steps(project)
            and _project_action_viable(ExecutableActionType.CONTINUE_CONSTRUCTION)
        ):
            next_action = ExecutableActionType.CONTINUE_CONSTRUCTION
        elif (
            self._project_materially_ready_for_build(project)
            and self._project_has_incomplete_build_steps(project)
            and _project_action_viable(ExecutableActionType.START_CONSTRUCTION)
        ):
            next_action = ExecutableActionType.START_CONSTRUCTION
        elif (
            isinstance(project, dict)
            and (
                bool(project.get("structurally_complete"))
                or _observed_status(project) in {"ready_for_validation", "needs_repair"}
            )
            and _project_action_viable(ExecutableActionType.VALIDATE_CONSTRUCTION)
        ):
            next_action = ExecutableActionType.VALIDATE_CONSTRUCTION
        else:
            epistemic_fallback = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
            if epistemic_fallback.selected_action != ExecutableActionType.TRANSPORT_RESOURCES:
                self._emit_event(
                    sim_state,
                    "project_phase_successor_selected",
                    {
                        "project_id": project_id,
                        "from_action": decision.selected_action.value,
                        "to_action": epistemic_fallback.selected_action.value,
                        "successor_phase": "epistemic_fallback",
                    },
                )
                self._emit_event(
                    sim_state,
                    "no_active_plan_transport_replaced_by_successor_phase",
                    {"project_id": project_id, "successor_action": epistemic_fallback.selected_action.value},
                )
                return epistemic_fallback
            next_action = ExecutableActionType.REASSESS_PLAN

        self._emit_event(
            sim_state,
            "project_phase_successor_selected",
            {
                "project_id": project_id,
                "from_action": decision.selected_action.value,
                "to_action": next_action.value,
                "successor_phase": "construction_or_validation" if next_action in {
                    ExecutableActionType.START_CONSTRUCTION,
                    ExecutableActionType.CONTINUE_CONSTRUCTION,
                    ExecutableActionType.VALIDATE_CONSTRUCTION,
                } else "fallback",
            },
        )
        self._emit_event(
            sim_state,
            "no_active_plan_transport_replaced_by_successor_phase",
            {"project_id": project_id, "successor_action": next_action.value},
        )
        return BrainDecision(
            selected_action=next_action,
            target_id=project_id if next_action in {
                ExecutableActionType.START_CONSTRUCTION,
                ExecutableActionType.CONTINUE_CONSTRUCTION,
                ExecutableActionType.VALIDATE_CONSTRUCTION,
            } else None,
            target_zone=decision.target_zone,
            goal_update="advance_project_phase_after_material_satisfaction",
            reason_summary="No-active-plan transport fallback replaced by project-phase successor for materially satisfied focus.",
            confidence=max(0.78, float(decision.confidence or 0.0)),
        )

    def _suppress_reassess_when_project_work_available(self, decision, environment, *, sim_state=None):
        if decision.selected_action != ExecutableActionType.REASSESS_PLAN:
            return decision
        requested = str(decision.target_id or "")
        project_id = requested if self._project_still_viable_for_binding(environment, requested) else self._acquire_project_focus_for_action(
            environment,
            action_type=ExecutableActionType.TRANSPORT_RESOURCES.value,
            requested_project_id=None,
            sim_state=sim_state,
            reason="reassess_suppression_probe",
        )
        if not project_id:
            return decision
        construction = getattr(environment, "construction", None)
        if project_id == "bridge_bc":
            unlock = construction.get_next_capacity_unlock() if construction and hasattr(construction, "get_next_capacity_unlock") else None
            if isinstance(unlock, dict) and str(unlock.get("bridge_id") or "") == "bridge_bc":
                preferred = ExecutableActionType.TRANSPORT_RESOURCES if int(unlock.get("delivered_resources",0) or 0) < int(unlock.get("required_resources",0) or 0) else ExecutableActionType.CONTINUE_CONSTRUCTION
                self._emit_event(sim_state, "reassess_plan_suppressed_for_project_work", {"agent": self.name, "project_id": "bridge_bc", "preferred_action": preferred.value, "reason": "bridge_unlock_needed"})
                return BrainDecision(selected_action=preferred,target_id="bridge_bc",target_zone=decision.target_zone,goal_update="unlock_capacity_bridge",reason_summary="Bridge unlock work exists; suppressed reassess_plan.",confidence=max(0.8,float(decision.confidence or 0.0)))
            return decision
        project = (construction.projects or {}).get(project_id) if construction else None
        if not isinstance(project, dict):
            return decision
        preferred = None
        reason = None
        if self._project_needs_transport(project) and self._brick_source_available(environment):
            preferred = ExecutableActionType.TRANSPORT_RESOURCES
            reason = "material_incomplete"
        elif self._project_materially_ready_for_build(project) and self._project_has_incomplete_build_steps(project):
            preferred = ExecutableActionType.CONTINUE_CONSTRUCTION
            reason = "resource_complete_build_incomplete"
        elif bool(project.get("structurally_complete")):
            readiness = construction.evaluate_project_validation_readiness(project_id) if construction else {}
            if bool(readiness.get("validation_ready", False)):
                preferred = ExecutableActionType.VALIDATE_CONSTRUCTION
                reason = "validation_ready"
        if preferred is None:
            return decision
        self._emit_event(
            sim_state,
            "reassess_plan_suppressed_for_project_work",
            {
                "agent": self.name,
                "project_id": project_id,
                "project_type": project.get("type"),
                "delivered_resources": dict(project.get("delivered_resources") or {}),
                "required_resources": dict(project.get("required_resources") or {}),
                "resource_complete": bool(project.get("resource_complete")),
                "physical_build_progress": float(project.get("progress", 0.0) or 0.0),
                "structurally_complete": bool(project.get("structurally_complete")),
                "preferred_action": preferred.value,
                "reason": reason,
            },
        )
        return BrainDecision(
            selected_action=preferred,
            target_id=project_id,
            target_zone=decision.target_zone,
            goal_update="execute_project_work",
            reason_summary="Concrete project work exists; suppressed reassess_plan.",
            confidence=max(0.8, float(decision.confidence or 0.0)),
        )

    def _rule_dependency_support_class(self, rule_id):
        rid = normalize_rule_token(rule_id)
        if not rid:
            return ""
        if rid.endswith("_SUPPORT_DEPENDENCY"):
            return "SUPPORT_DEPENDENCY"
        return ""

    def _project_semantic_support_rule_ids(self, project, *, local_rules=None, team_rules=None):
        support_rule_ids = set()
        support_rule_ids.update({normalize_rule_token(r) for r in (local_rules or set()) if normalize_rule_token(r)})
        support_rule_ids.update({normalize_rule_token(r) for r in (team_rules or set()) if normalize_rule_token(r)})
        provenance = (project or {}).get("provenance") or {}
        support_rule_ids.update({normalize_rule_token(r) for r in provenance.get("held_rule_ids_at_build", []) if normalize_rule_token(r)})
        support_rule_ids.update({normalize_rule_token(r) for r in provenance.get("team_rule_snapshot_ids", []) if normalize_rule_token(r)})
        workspace = dict((project or {}).get("epistemic_workspace") or {})
        for entry in list(workspace.get("entries") or []):
            refs = list((entry or {}).get("references") or [])
            support_rule_ids.update({normalize_rule_token(r) for r in refs if normalize_rule_token(r)})
            rules = list((entry or {}).get("rules") or [])
            support_rule_ids.update({normalize_rule_token(r) for r in rules if normalize_rule_token(r)})
        discussion = dict((project or {}).get("validation_discussion") or {})
        for item in list(discussion.get("support_items") or []):
            refs = list((item or {}).get("references") or [])
            support_rule_ids.update({normalize_rule_token(r) for r in refs if normalize_rule_token(r)})
            payload_refs = list(((item or {}).get("payload") or {}).get("references") or [])
            support_rule_ids.update({normalize_rule_token(r) for r in payload_refs if normalize_rule_token(r)})
        return {r for r in support_rule_ids if r}

    # Compares agent-held rule support against project-embedded evidence.
    # This distinction is central to MITM: team members can believe a rule is
    # satisfied while the project workspace still lacks explicit support artifacts.
    def _construction_rule_match(self, project_id, environment=None, sim_state=None, include_team=True):
        project = None
        if environment is not None and getattr(environment, "construction", None) is not None:
            project = environment.construction.projects.get(project_id)
        elif sim_state is not None and getattr(sim_state, "environment", None) is not None:
            project = sim_state.environment.construction.projects.get(project_id)
        expected = {
            normalize_rule_token(r)
            for r in ((project or {}).get("expected_rules") or [])
            if normalize_rule_token(r)
        }
        if not expected:
            return True, []
        local_rules = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        team_rules = set()
        if include_team:
            _, _, team_rule_ids = self._team_validated_ids(sim_state=sim_state)
            team_rules = {normalize_rule_token(r) for r in team_rule_ids if normalize_rule_token(r)}
        held_rules = local_rules | team_rules
        semantic_support = self._project_semantic_support_rule_ids(project, local_rules=local_rules, team_rules=team_rules)
        construction = getattr(environment, "construction", None) if environment is not None else None
        if construction is None and sim_state is not None:
            construction = getattr(getattr(sim_state, "environment", None), "construction", None)
        if construction is not None and hasattr(construction, "get_project_rule_evidence"):
            evidence = construction.get_project_rule_evidence(project_id)
            semantic_support.update(
                {
                    normalize_rule_token(r)
                    for r in (evidence or {}).get("supported_rules", [])
                    if normalize_rule_token(r)
                }
            )
        semantic_classes = {self._rule_dependency_support_class(r) for r in semantic_support if self._rule_dependency_support_class(r)}
        missing = []
        semantically_satisfied = []
        for expected_rule in sorted(expected):
            if expected_rule in held_rules:
                continue
            if expected_rule in semantic_support:
                continue
            support_class = self._rule_dependency_support_class(expected_rule)
            if support_class and support_class in semantic_classes:
                semantically_satisfied.append(expected_rule)
                continue
            missing.append(expected_rule)
        if semantically_satisfied and sim_state is not None:
            self._emit_event(
                sim_state,
                "validation_semantic_dependency_support_applied",
                {
                    "project_id": project_id,
                    "expected_rule_ids": sorted(semantically_satisfied),
                    "support_classes": sorted({self._rule_dependency_support_class(r) for r in semantically_satisfied if self._rule_dependency_support_class(r)}),
                },
            )
        return len(missing) == 0, sorted(missing)


    def _cross_role_engineer_dependency_gap(self, sim_state=None, environment=None):
        """Diagnostic-only advisory for runtime witness coverage (not a direct behavior mandate)."""
        if sim_state is None:
            return False
        env = environment or getattr(sim_state, "environment", None)
        if env is None:
            return False
        if "Engineer_Info" not in getattr(env, "knowledge_packets", {}):
            return False

        role_seen = set()
        for agent in getattr(sim_state, "agents", []):
            role = str(getattr(agent, "role", "") or "")
            source_id = f"{role}_Info"
            mem = getattr(agent, "source_memory_state", {}).get(source_id, {})
            state = getattr(agent, "source_inspection_state", {}).get(source_id)
            if bool(mem.get("ever_inspected")) or state == "inspected":
                role_seen.add(role)

        if "Engineer" in role_seen:
            return False
        if not {"Architect", "Botanist"}.issubset(role_seen):
            return False

        audit = getattr(sim_state, "runtime_witness_audit", None)
        if audit is None:
            return False
        for target in getattr(audit, "targets", {}).values():
            for step in target.get("ordered_witness_steps", []) or []:
                status = str(getattr(step, "status", ""))
                raw = str(getattr(step, "raw_step", ""))
                if status == "completed":
                    continue
                if raw.startswith("communicate_integrate:cross_role_dependency") or raw.startswith("source_access:Engineer_Info"):
                    return True
        return False

    def _partition_action_blockers(self, blockers):
        hard_blockers = []
        epistemic_advisories = []
        hard_tokens = {
            "no_navigable_build_target",
            "unknown_project",
            "missing_project_binding",
            "project_already_complete",
            "materials_not_staged",
            "no_detected_mismatch",
            "epistemic_sufficiency_low_for_construction",
            "epistemic_sufficiency_low_for_repair",
            "repair_project_rules_not_held",
            "epistemic_sufficiency_low_for_validation",
        }
        for blocker in list(blockers or []):
            token = str(blocker or "")
            if token in hard_tokens:
                hard_blockers.append(token)
                continue
            if token.startswith("project_status_") or token.startswith("illegal_project_status:"):
                hard_blockers.append(token)
                continue
            if token.startswith("specification_required") or token in {"design_slot_not_available", "design_option_not_offered"}:
                hard_blockers.append(token)  # the Pilot's specification choice is missing or malformed: reported back, never filled in
                continue
            epistemic_advisories.append(token)
        return {"hard_blockers": sorted(set(hard_blockers)), "epistemic_advisories": sorted(set(epistemic_advisories))}

    def _classify_validation_blockers(self, blockers):
        epistemic_blockers = []
        non_epistemic_blockers = []
        known_non_epistemic = {
            "no_navigable_build_target",
            "unknown_project",
            "missing_project_binding",
            "project_already_complete",
            "no_detected_mismatch",
        }
        for blocker in list(blockers or []):
            token = str(blocker or "")
            if (
                token.startswith("missing_")
                or token.startswith("insufficient_")
                or token.startswith("stale_epistemic_")
                or token.startswith("epistemic_")
                or token.startswith("plan_method_not_grounded")
            ):
                epistemic_blockers.append(token)
                continue
            if token.startswith("project_status_") or token.startswith("illegal_project_status:"):
                non_epistemic_blockers.append(token)
                continue
            if token in known_non_epistemic:
                non_epistemic_blockers.append(token)
                continue
            non_epistemic_blockers.append(token)
        return {
            "epistemic_blockers": sorted(set(epistemic_blockers)),
            "non_epistemic_blockers": sorted(set(non_epistemic_blockers)),
        }

    def _local_epistemic_evidence(self, environment, sim_state=None, handoff=None, blockers=None):
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        role_source = f"{self.role}_Info"
        handoff_state = dict(handoff or self.post_inspect_handoff or {})
        blocker_tokens = set(blockers or handoff_state.get("blockers") or self._build_readiness_blockers(environment, sim_state=sim_state))
        normalized_blockers = {str(b) for b in blocker_tokens}
        recent_dik_change = self.last_dik_change_time >= 0.0 and (now_ts - float(self.last_dik_change_time or 0.0)) <= 6.0
        recent_events = list((self.progress_tracker or {}).get("recent_events", [])[-8:])
        recent_failed_derivation = any("no_progress::derivation" in str(e.get("kind", "")) for e in recent_events)
        last_msg_types = set((self.communication_state or {}).get("last_received_epistemic_types", []) or [])
        last_msg_time = float((self.communication_state or {}).get("last_received_epistemic_time", -1.0) or -1.0)
        recent_epistemic_request = bool(last_msg_types.intersection({"TKRQ", "TKP", "TIP", "TDP"})) and last_msg_time >= 0.0 and (now_ts - last_msg_time) <= 8.0
        last_exchange = dict((self.communication_state or {}).get("last_exchange_effects", {}) or {})
        role_mem = self.source_memory_state.get(role_source, {})
        engineer_mem = self.source_memory_state.get("Engineer_Info", {})
        pending_role_share = list(role_mem.get("pending_role_share_ids", []) or [])
        adopted_plan_id = str(self.team_plan_state.get("last_adopted_plan_id") or "")
        role_grounding_complete_without_engineer = bool(
            role_mem.get("ever_inspected")
            and not bool(pending_role_share)
            and not bool(engineer_mem.get("ever_inspected"))
            and bool(adopted_plan_id)
        )
        artifact_engineering_dependency = False
        if adopted_plan_id:
            assignment = self.team_plan_state.get("assignment")
            artifact_text = str(assignment or "").lower()
            artifact_engineering_dependency = "engineer" in artifact_text or "dependency" in artifact_text
        return {
            "recent_dik_change": bool(recent_dik_change),
            "recent_failed_derivation": bool(recent_failed_derivation),
            "has_missing_rule_blocker": any(
                tok in normalized_blockers for tok in {"missing_validation_rule_knowledge", "missing_task_prerequisite_rules", "insufficient_rule_knowledge"}
            ) or any(tok.startswith("missing_expected_rule:") for tok in normalized_blockers),
            "pending_role_share_count": len(pending_role_share),
            "recent_epistemic_request": bool(recent_epistemic_request),
            "received_engineering_request": bool(recent_epistemic_request and any("engineer" in str(x).lower() for entry in self.request_ledger.open_records() for x in list(entry.get("requested_ids", ()))[:8])),
            "recent_meaningful_comm": bool(last_exchange.get("meaningful")),
            "recent_comm_no_effect": int(self.communication_state.get("no_effect_streak", 0) or 0) > 0,
            "needs_source_revisit": bool(role_mem.get("revisitable_for_verification", True)) and float(role_mem.get("memory_confidence", 1.0) or 1.0) < 0.45,
            "artifact_engineering_dependency": bool(artifact_engineering_dependency),
            "role_grounding_complete_without_engineer": bool(role_grounding_complete_without_engineer),
            "adopted_team_plan": bool(adopted_plan_id),
        }

    def _commit_typed_start(self, decision, environment, sim_state=None):
        """Committed creation of the project an explicit typed START asks for: (project_id, blockers).

        The single runtime path that creates a Pilot-started structure. Readiness is checked first so a blocked START
        creates nothing; the project type is the Pilot's ``structure_type``, never a default. Idempotent per decision:
        re-translating the same decision reuses the project it already created.
        """
        construction = environment.construction
        committed = getattr(decision, "_committed_project_id", None)
        if committed and committed in construction.projects:
            return committed, []
        structure_type = str(decision_action_args(decision).get("structure_type") or "").strip().lower()
        blockers = self._build_readiness_blockers(environment, sim_state=sim_state, typed_start_target=decision.target_id)
        if self.current_plan is not None and self.current_plan.plan_method_status == "low_trust":
            if any(str(n).startswith("missing_") for n in (self.current_plan.validation_notes or [])):
                blockers.append("plan_method_not_grounded")
        hard = self._partition_action_blockers(blockers)["hard_blockers"]
        if hard:
            return None, sorted(set(blockers))
        start_args = decision_action_args(decision)
        size_arg = str(start_args.get("size_units") or "").strip()
        project_id, status = construction.start_new_project(
            decision.target_id, structure_type, author=self.name,
            size_units=int(size_arg) if size_arg.isdigit() else None, vip_floor=str(start_args.get("vip_floor") or "").strip().lower() == "true",
        )
        if status != "created":
            return None, [str(status)]
        setattr(decision, "_committed_project_id", project_id)
        self._emit_event(
            sim_state,
            "project_created_by_start",
            {"agent": self.name, "role": self.role, "project_id": project_id, "structure_type": structure_type, "target_id": decision.target_id, "site_id": construction.projects[project_id].get("site_id")},
        )
        return project_id, []

    # Construction blockers expose *why* progress stopped (material, rule/evidence,
    # support connector, or validation readiness). Repeated blocker events are
    # analytically meaningful: they indicate repair loops rather than random delay.
    def _construction_action_blockers(self, decision, action, environment, sim_state=None, *, probe_only=False):
        blockers = []
        project_id = self._construction_project_for_action(decision, action, environment, probe_only=probe_only)
        if project_id is None:
            blockers.append("no_navigable_build_target")
            return blockers, None
        project = environment.construction.projects.get(project_id)
        if not isinstance(project, dict):
            blockers.append("unknown_project")
            return blockers, project_id

        action_type = decision.selected_action
        if action_type in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION}:
            blockers.extend(self._build_readiness_blockers(environment, sim_state=sim_state))
            if self.current_plan is not None and self.current_plan.plan_method_status == "low_trust":
                notes = set(self.current_plan.validation_notes or [])
                if any(n.startswith("missing_") for n in notes):
                    blockers.append("plan_method_not_grounded")
            if project.get("status") == "complete":
                blockers.append("project_already_complete")
            if (action_type == ExecutableActionType.START_CONSTRUCTION and not self._is_typed_start(decision)
                    and not bool(project.get("build_ready", False)) and not self._project_has_physical_build_progress(project)):
                blockers.append("materials_not_staged")  # an existing project cannot be physically started before its materials are staged
            construction = environment.construction
            if construction.has_specification(project) and bool(project.get("build_ready", False)) and not self._is_typed_start(decision):
                pending = construction.pending_specification(project_id)
                if pending is not None:
                    args = decision_action_args(decision)
                    if not args.get("design_slot") or not args.get("design_option"):
                        blockers.append(f"specification_required:{pending['slot_id']}")  # never filled in for the Pilot
                    else:
                        blockers.extend(construction.check_design_choice(project_id, args.get("design_slot"), args.get("design_option")))
        elif action_type == ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION:
            closure_project_id = self._live_project_closure_commitment(environment, sim_state=sim_state)
            closure_active_for_project = bool(project_id and closure_project_id and project_id == closure_project_id)
            grounding_gaps = self._repair_epistemic_blockers(environment, sim_state=sim_state, project_id=project_id)
            blockers.extend(grounding_gaps)
            if grounding_gaps:
                blockers.append("repair_project_rules_not_held")  # hard: the specific missing rules stay visible as knowledge gaps
            # A repair needs an OBSERVED indication of error (a failed validation, or a diagnosed mismatch), not the hidden flag.
            mismatch_detected = environment.construction.observed_validation_failure(project) or any(
                "mismatch with construction" in str(e).lower() for e in self.activity_log[-8:]
            )
            if not mismatch_detected and not closure_active_for_project:
                blockers.append("no_detected_mismatch")
            if environment.construction.has_specification(project):
                args = decision_action_args(decision)
                if not args.get("design_slot") or not args.get("design_option"):
                    blockers.append("specification_required:repair")
                else:
                    blockers.extend(environment.construction.check_design_choice(project_id, args.get("design_slot"), args.get("design_option"), for_repair=True))
        elif action_type == ExecutableActionType.VALIDATE_CONSTRUCTION:
            if not self._project_has_physical_build_progress(project) and not bool(project.get("structurally_complete", False)):
                blockers.append("physical_build_not_started")
            local_rules = getattr(self.mental_model.get("knowledge"), "rules", []) if isinstance(self.mental_model, dict) else []
            _info_ids, rule_ids = self._effective_knowledge_for_readiness(sim_state=sim_state)
            readiness = environment.construction.evaluate_project_validation_readiness(
                project_id,
                actor=self.name,
                agent_supported_rules=set(local_rules or []).union(set(rule_ids or set())),
            )
            blockers.extend(list(readiness.get("blockers") or []))
            if any(str(b).startswith("missing_expected_rule:") for b in blockers):
                blockers.append("missing_validation_rule_knowledge")

        if blockers and action_type == ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION and not probe_only:
            self.experimental_metrics["repair_blocked"] += 1
        return sorted(set(blockers)), project_id

    def _repair_epistemic_blockers(self, environment, sim_state=None, project_id=None):
        """Project-specific repair grounding (read-only).

        A repair is executable when the failure of THIS project was observed (caller checks) and the agent currently holds
        the task rules needed to reason about that project's validity. Global source-memory sufficiency is deliberately
        NOT a gate (it may shape the Pilot's reacquisition preference elsewhere). The blocker names only missing rule ids,
        never the hidden construction error. Acquiring the rules stays a Pilot choice (INSPECT / CONSULT / REQUEST).
        """
        project = environment.construction.projects.get(str(project_id or "")) if project_id else None
        _info_ids, rule_ids = self._effective_knowledge_for_readiness(sim_state=sim_state)
        held = {normalize_rule_token(r) for r in (rule_ids or set()) if normalize_rule_token(r)}
        expected = [normalize_rule_token(r) for r in ((project or {}).get("expected_rules") or []) if normalize_rule_token(r)]
        if expected:
            return sorted("missing_expected_rule:" + r for r in expected if r not in held)
        return [] if held else ["insufficient_rule_knowledge"]

    def _build_readiness_blockers(self, environment, sim_state=None, *, typed_start_target=None):
        blockers = []
        info_ids, rule_ids = self._effective_knowledge_for_readiness(sim_state=sim_state)
        epistemic = self._epistemic_sufficiency(environment, sim_state=sim_state)
        closure_project_id = self.project_closure_state.get("project_id") if self.project_closure_state.get("active") else None
        refresh_state = dict(self.project_closure_state.get("last_blocker_relevant_refresh") or {})
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        active_project = self._select_build_target(environment, require_readiness=False, include_project=True, sim_state=sim_state)
        active_project_id = str((active_project or {}).get("project_id") or "")
        refresh_project_id = str(refresh_state.get("project_id") or "")
        project_local_refresh_active = bool(
            refresh_project_id
            and refresh_project_id in {str(closure_project_id or ""), active_project_id}
            and float(refresh_state.get("expires_at", 0.0) or 0.0) >= now_ts
        )
        if len(info_ids) < 2:
            blockers.append("insufficient_information_inspection")
        if len(rule_ids) < 1:
            blockers.append("insufficient_rule_knowledge")
        if epistemic.get("role_missing"):
            blockers.append("missing_role_grounding")
        if self._cross_role_engineer_dependency_gap(sim_state=sim_state, environment=environment):
            blockers.append("missing_cross_role_engineer_grounding")
        if epistemic.get("stale_grounding") and not project_local_refresh_active:
            blockers.append("stale_epistemic_grounding")
        elif epistemic.get("stale_grounding") and project_local_refresh_active:
            blockers.append("stale_epistemic_grounding_project_deferred")

        if getattr(self, "task_model", None):
            role_rules = [
                r.rule_id for r in self.task_model.rules.values()
                if r.enabled and r.role_scope in {"team", self.role.lower()}
            ]
            if role_rules and not set(role_rules).intersection(rule_ids):
                blockers.append("missing_task_prerequisite_rules")
        if not any(state == "inspected" for state in self.source_inspection_state.values()):
            blockers.append("no_inspected_information_source")
        if typed_start_target is not None:
            # A new-project START needs a reachable build site, not an already-existing project.
            if environment.get_interaction_target_position(typed_start_target, from_position=self.position) is None:
                blockers.append("no_navigable_build_target")
        elif self._select_build_target(environment, require_readiness=False) is None:
            blockers.append("no_navigable_build_target")
        return blockers

    def _is_build_eligible(self, environment, sim_state=None):
        return self._build_readiness_score() >= self._readiness_threshold() and not self._build_readiness_blockers(environment, sim_state=sim_state)

    def _brick_source_available(self, environment):
        """A brick source remains, or this agent is already carrying a brick to deliver."""
        if int(((self.transport_state or {}).get("carrying") or {}).get("quantity", 0) or 0) > 0:
            return True
        nodes = getattr(getattr(environment, "construction", None), "resource_nodes", None)
        if not isinstance(nodes, dict):
            return True
        return any(int(getattr(pile, "quantity", 0) or 0) > 0 for pile in nodes.values())

    @staticmethod
    def _bridge_needs_transport(environment, bridge_id):
        """A capacity-unlock bridge (not a project dict) still needs bricks until it is complete."""
        bridge = (getattr(getattr(environment, "construction", None), "bridges", {}) or {}).get(str(bridge_id or ""))
        if bridge is None:
            return False
        return str(getattr(bridge, "status", "")) != "complete" and int(getattr(bridge, "delivered_resources", 0) or 0) < int(getattr(bridge, "required_resources", 0) or 0)

    def _project_needs_transport(self, project):
        if not isinstance(project, dict):
            return False
        status = str(project.get("status", "") or "")
        if status in {"ready_for_validation", "complete"}:
            return False
        pending = (project.get("material_need") or {}).get("need") or {}
        staged_typed = project.get("staged_materials") or {}
        if any(int(q) > int(staged_typed.get(m, 0) or 0) for m, q in pending.items()):
            return True  # waiting on a typed material (task package v2)
        required = int(project.get("required_resources", {}).get("bricks", 0) or 0)
        delivered = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
        if bool(project.get("resource_complete", False)):
            return False
        if required > 0 and delivered >= required:
            return False
        return True

    def _project_has_incomplete_build_steps(self, project):
        if not isinstance(project, dict):
            return False
        if str(project.get("status") or "") == "complete":
            return False
        steps = list(project.get("build_steps") or [])
        if not steps:
            # If explicit steps are unavailable, treat any non-complete
            # materially ready project as still needing structural work.
            return True
        return any(not bool(step.get("completed")) for step in steps)

    def _project_materially_ready_for_build(self, project):
        if not isinstance(project, dict):
            return False
        required = int(project.get("required_resources", {}).get("bricks", 0) or 0)
        delivered = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
        return bool(project.get("resource_complete", False)) or (required > 0 and delivered >= required)

    def _project_has_physical_build_progress(self, project):
        if not isinstance(project, dict):
            return False
        steps = list(project.get("build_steps") or [])
        if not steps:
            return bool(project.get("structurally_complete", False))
        return any(bool(step.get("completed")) for step in steps)

    def _execute_connect_structures(self, action, sim_state):
        """Committed path for connect_structures: re-check legality, then add the connector graph edge."""
        construction = getattr(getattr(sim_state, "environment", None), "construction", None)
        args = dict(action.get("action_args") or {})
        connector_id, from_id, to_id = (str(args.get(k) or "") for k in ("connector_project_id", "endpoint_a_id", "endpoint_b_id"))
        if construction is None or not (connector_id and from_id and to_id):
            self._emit_event(sim_state, "connection_attempt_failed", {"reason": "malformed_action_args", "action_args": args})
            return False
        legal, blockers = construction.check_connection(connector_id, from_id, to_id)
        payload = {"connector_project_id": connector_id, "from_project_id": from_id, "to_project_id": to_id}
        if not legal:
            self._emit_event(sim_state, "connection_attempt_failed", {**payload, "reason": ",".join(blockers)})
            return False
        attached, reason = construction.attach_connector(
            connector_id,
            from_project_id=from_id,
            to_project_id=to_id,
            actor=self.name,
            sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
        )
        if attached:
            sites = {str((construction.projects.get(pid) or {}).get("site_id") or "") for pid in (from_id, to_id)}
            payload["cross_site_connection"] = len(sites) > 1
        self._emit_event(sim_state, "connection_attempt_succeeded" if attached else "connection_attempt_failed", {**payload, "reason": reason})
        return bool(attached)

    def _execution_lock_active_for_project(self, project_id=None):
        state = self.execution_lock_state
        if not bool(state.get("execution_lock_active")):
            return False
        if project_id is None:
            return True
        return str(state.get("locked_project_id") or "") == str(project_id or "")

    def _release_execution_lock(self, sim_state=None, *, reason):
        state = self.execution_lock_state
        if not bool(state.get("execution_lock_active")):
            return
        state["lock_interrupt_reason"] = str(reason or "released")
        self._emit_event(
            sim_state,
            "execution_lock_interrupted",
            {"project_id": state.get("locked_project_id"), "reason": state["lock_interrupt_reason"]},
        )
        self._emit_event(
            sim_state,
            "execution_lock_released",
            {"project_id": state.get("locked_project_id"), "reason": state["lock_interrupt_reason"]},
        )
        state.update(
            {
                "execution_lock_active": False,
                "locked_project_id": None,
                "lock_started_tick": -1,
                "lock_reason": None,
                "lock_target_site_or_zone": None,
                "lock_progress_baseline": 0,
                "lock_last_progress_tick": -1,
                "lock_step_count": 0,
                "move_to_site_started": False,
            }
        )

    def _start_execution_lock(self, environment, project_id, *, sim_state=None, reason="project_actionable"):
        if str(project_id or "") == "bridge_bc":
            # The bridge is not a construction project dict, so there is no project lock to take.
            return False
        project = environment.construction.projects.get(project_id) if project_id else None
        if not isinstance(project, dict):
            return False
        target = environment.get_interaction_target_position(project_id, from_position=self.position)
        if target is None:
            return False
        now_tick = int(self.sim_step_count)
        state = self.execution_lock_state
        if self._execution_lock_active_for_project(project_id):
            state["lock_step_count"] = int(state.get("lock_step_count", 0) or 0) + 1
            self._emit_event(
                sim_state,
                "execution_lock_extended",
                {"project_id": project_id, "reason": reason, "lock_step_count": state["lock_step_count"]},
            )
            return True
        if bool(state.get("execution_lock_active")):
            self._release_execution_lock(sim_state, reason="switch_project")
        completed_steps = sum(1 for step in list(project.get("build_steps") or []) if bool(step.get("completed")))
        state.update(
            {
                "execution_lock_active": True,
                "locked_project_id": str(project_id),
                "lock_started_tick": now_tick,
                "lock_reason": str(reason),
                "lock_target_site_or_zone": str(project.get("site_id") or project.get("target_id") or ""),
                "lock_progress_baseline": completed_steps,
                "lock_last_progress_tick": now_tick,
                "lock_step_count": 0,
                "lock_interrupt_reason": None,
                "move_to_site_started": False,
            }
        )
        self._emit_event(
            sim_state,
            "execution_lock_started",
            {"project_id": project_id, "reason": reason, "target": target},
        )
        distance = math.hypot(float(target[0]) - float(self.position[0]), float(target[1]) - float(self.position[1]))
        if distance > 0.65:
            state["move_to_site_started"] = True
            self._emit_event(
                sim_state,
                "execution_lock_move_to_site_started",
                {"project_id": project_id, "distance": round(distance, 3)},
            )
        return True

    def _execution_lock_viable_project(self, environment, project_id, *, sim_state=None):
        if str(project_id or "") == "bridge_bc":
            bridge = getattr(environment.construction, "bridges", {}).get("bridge_bc")
            return bridge is not None and str(getattr(bridge, "status", "")) != "complete"
        project = environment.construction.projects.get(project_id) if project_id else None
        if not isinstance(project, dict):
            return False
        if str(project.get("status") or "") in {"complete", "ready_for_validation"}:
            return False
        if not self._project_has_incomplete_build_steps(project):
            return False
        if not self._project_materially_ready_for_build(project):
            return False
        probe = BrainDecision(selected_action=ExecutableActionType.CONTINUE_CONSTRUCTION, target_id=project_id, confidence=0.8)
        blockers, _ = self._construction_action_blockers(
            probe,
            {"type": "idle", "decision_action": ExecutableActionType.CONTINUE_CONSTRUCTION.value, "project_id": project_id},
            environment,
            sim_state=sim_state,
        )
        partitioned = self._partition_action_blockers(blockers)
        return not bool(partitioned["hard_blockers"])

    def _maintain_execution_lock(self, environment, *, sim_state=None):
        state = self.execution_lock_state
        if not bool(state.get("execution_lock_active")):
            return
        project_id = state.get("locked_project_id")
        project = environment.construction.projects.get(project_id) if project_id else None
        if not isinstance(project, dict):
            self._release_execution_lock(sim_state, reason="project_invalid_or_unbound")
            return
        if str(project.get("status") or "") in {"complete", "ready_for_validation"}:
            self._release_execution_lock(sim_state, reason=f"project_phase_changed:{project.get('status')}")
            return
        if not self._project_has_incomplete_build_steps(project):
            self._release_execution_lock(sim_state, reason="build_sequence_exhausted")
            return
        if not self._execution_lock_viable_project(environment, project_id, sim_state=sim_state):
            self._release_execution_lock(sim_state, reason="real_blocker_or_nonviable_path")
            return
        no_progress_limit = 8
        last_progress_tick = int(state.get("lock_last_progress_tick", state.get("lock_started_tick", 0)) or 0)
        if int(self.sim_step_count) - last_progress_tick >= no_progress_limit:
            self._release_execution_lock(sim_state, reason="bounded_no_progress_timeout")

    def _apply_execution_lock_bias(self, decision, environment, *, sim_state=None):
        state = self.execution_lock_state
        if not bool(state.get("execution_lock_active")):
            return decision
        project_id = state.get("locked_project_id")
        if not project_id:
            return decision
        # Pilot authority: a lock records which project the Pilot was working; it does not turn another action into
        # taskwork on that project. The Pilot may re-select the locked project itself.
        return decision

    def _select_build_target(self, environment, require_readiness=False, include_project=False, action_type=None, requested_project_id=None, sim_state=None, *, allow_project_creation=False, require_supplied_target=False):
        if not hasattr(environment, "interaction_targets") or not hasattr(environment, "construction"):
            return None
        candidates = []
        seen_sites = set()
        decision_action = str(action_type or "")
        transport_selection = decision_action == ExecutableActionType.TRANSPORT_RESOURCES.value
        validation_selection = decision_action in {
            ExecutableActionType.VALIDATE_CONSTRUCTION.value,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION.value,
        }
        if requested_project_id:
            resolved_requested_project_id = environment.construction.resolve_project_id(
                requested_project_id,
                create_if_missing=allow_project_creation,
                unambiguous_only=True,
            )
            if resolved_requested_project_id:
                requested_project = environment.construction.projects.get(resolved_requested_project_id)
                if isinstance(requested_project, dict) and (
                    not transport_selection or self._project_needs_transport(requested_project)
                ):
                    point = environment.get_interaction_target_position(
                        requested_project_id,
                        from_position=self.position,
                    ) or environment.get_interaction_target_position(
                        resolved_requested_project_id,
                        from_position=self.position,
                    ) or environment.get_interaction_target_position(
                        requested_project.get("target_id"),
                        from_position=self.position,
                    )
                    if point is not None:
                        if include_project:
                            return {"project_id": resolved_requested_project_id, "target": point}
                        return point
            if require_supplied_target:
                return None

        if transport_selection and requested_project_id:
            requested_project = environment.construction.projects.get(requested_project_id)
            if isinstance(requested_project, dict) and self._project_needs_transport(requested_project):
                point = environment.get_interaction_target_position(requested_project_id, from_position=self.position)
                if point is not None:
                    if include_project:
                        return {"project_id": requested_project_id, "target": point}
                    return point

        for target_name, target in environment.interaction_targets.items():
            if target.get("kind") != "build":
                continue
            site_id = target.get("site_id") or environment.construction.PROJECT_TO_SITE.get(target_name)
            if site_id and site_id in seen_sites:
                continue
            if site_id:
                seen_sites.add(site_id)
            point = environment.get_interaction_target_position(target_name, from_position=self.position)
            if point is None:
                continue
            project_id = environment.construction.resolve_project_id(target_name, create_if_missing=allow_project_creation)
            if not project_id:
                continue
            project = environment.construction.projects.get(project_id, {})
            if transport_selection and not self._project_needs_transport(project):
                self._emit_event(
                    sim_state,
                    "project_transport_target_suppressed",
                    {
                        "project_id": project_id,
                        "status": project.get("status"),
                        "resource_complete": bool(project.get("resource_complete", False)),
                        "required_resources": int(project.get("required_resources", {}).get("bricks", 0) or 0),
                        "delivered_resources": int(project.get("delivered_resources", {}).get("bricks", 0) or 0),
                        "failure_category": "materially_satisfied_pruned",
                    },
                )
                if requested_project_id and str(requested_project_id) == str(project_id):
                    self._emit_event(
                        sim_state,
                        "transport_suppressed_stale_or_unbound",
                        {"agent": self.name, "project_id": project_id, "failure_category": "materials_already_satisfied_pruned"},
                    )
                continue
            required = project.get("required_resources", {}).get("bricks", 0)
            delivered = project.get("delivered_resources", {}).get("bricks", 0)
            remaining = max(0, required - delivered)
            status = _observed_status(project)
            if validation_selection:
                if status == "ready_for_validation":
                    score = -1000 + remaining
                elif status == "needs_repair":
                    score = -200 + remaining
                else:
                    score = 500 + remaining
            else:
                score = remaining + (0 if status == "in_progress" else 100)
            candidates.append((score, project_id, point))

        if not candidates:
            return None
        if require_readiness and not self._is_build_eligible(environment):
            return None

        candidates.sort(key=lambda row: row[0])
        _score, target_name, point = candidates[0]
        if include_project:
            return {"project_id": target_name, "target": point}
        return point

    def _next_goal_key(self):
        return self.goal_manager.next_goal_key()

    def _coerce_goal_status(self, status):
        from modules.goal_state import coerce_goal_status

        return coerce_goal_status(status)

    def _coerce_goal_source(self, source):
        from modules.goal_state import coerce_goal_source

        return coerce_goal_source(source)

    def _goal_priority(self, status, priority):
        from modules.goal_state import goal_priority

        return goal_priority(status, priority)

    def _log_goal_transition(self, sim_state, goal, reason, extra=None):
        self.goal_manager.log_goal_transition(sim_state, goal, reason, extra=extra)

    def _upsert_goal_record(self, **kwargs):
        return self.goal_manager.upsert_goal_record(**kwargs)

    def _refresh_goal_stack_view(self):
        self.goal_manager.refresh_goal_stack_view()

    def current_goal(self):
        return self.goal_manager.current_goal()

    def update_current_goal(self):
        self.goal_manager.refresh_goal_stack_view()

    def push_goal(self, goal, target=None):
        self.goal_manager.push_goal(goal, target=target)

    def pop_goal(self):
        self.goal_manager.pop_goal()

    def _get_active_team_plan(self, sim_state):
        if sim_state is None:
            return None
        summary = sim_state.team_knowledge_manager.summarize() if hasattr(sim_state, "team_knowledge_manager") else {}
        active = summary.get("active_team_plan")
        if isinstance(active, dict) and active:
            return dict(active)
        return None

    def _get_my_team_plan_assignment(self, sim_state, plan_summary=None):
        summary = dict(plan_summary or self._get_active_team_plan(sim_state) or {})
        assignments = dict(summary.get("assignments_by_role", {}) or {})
        assignment = assignments.get(self.role)
        if isinstance(assignment, str):
            return {"task": assignment}
        if isinstance(assignment, dict):
            return assignment
        return None

    @staticmethod
    def _plan_copy_is_complete(summary):
        """A transferred plan can be taken up only if it carries what an assignment needs: id, committed status, assignments, and is unexpired."""
        s_ = summary or {}
        return bool(s_.get("plan_id")) and str(s_.get("status", "")).lower() == "committed" and isinstance(s_.get("assignments_by_role"), dict) and bool(s_.get("assignments_by_role"))

    def _message_uptake_candidate(self, sim_state):
        """A committed plan this agent received WITH its contents by communication (never a bare 'a plan exists')."""
        now = float(sim_state.time)
        best = None
        for pid, entry in (self.team_plan_state.get("known_plans") or {}).items():
            summary = entry.get("summary") or {}
            if entry.get("source") != "message" or not self._plan_copy_is_complete(summary):
                continue
            if summary.get("expires_at") is not None and now >= float(summary["expires_at"]):
                continue
            if str(self.team_plan_state.get("last_adopted_plan_id") or "") == pid and float(summary.get("plan_event_time") or 0.0) <= float(self.team_plan_state.get("last_adopted_plan_event_time", 0.0) or 0.0):
                continue  # this exact version is already taken up
            if best is None or float(summary.get("plan_event_time") or 0.0) > float(best.get("plan_event_time") or 0.0):
                best = summary
        return best

    def _plan_uptake_candidate(self, sim_state):
        """(summary, source) of a committed plan this agent has legitimately acquired and not yet taken up, else (None, None).

        source 'artifact': the agent consulted the current version on the shared workspace. source 'message': it received the plan contents
        by communication. Either suffices; no redundant artifact read is required after a complete message transfer.
        """
        if self._team_plan_requires_uptake_via_artifact(sim_state):
            active = self._get_active_team_plan(sim_state)
            if isinstance(active, dict):
                return active, "artifact"
        msg = self._message_uptake_candidate(sim_state)
        if msg is not None:
            return msg, "message"
        return None, None

    def _team_plan_requires_uptake(self, sim_state):
        return self._plan_uptake_candidate(sim_state)[0] is not None

    def _team_plan_requires_uptake_via_artifact(self, sim_state):
        plan_summary = self._get_active_team_plan(sim_state)
        if not plan_summary:
            return False
        if str(plan_summary.get("status", "")).lower() != "committed":
            return False
        plan_id = str(plan_summary.get("plan_id", "") or "")
        if not plan_id:
            return False
        artifact = sim_state.team_knowledge_manager.artifacts.get(f"team_plan:{plan_id}")
        if artifact is None or self._artifact_version_signature(artifact) not in self.artifact_consult_sig_memory:
            return False  # epistemic integrity: recognition of a committed plan comes from reading it, not from the store
        current = str(self.team_plan_state.get("last_adopted_plan_id") or "")
        if current != plan_id:
            return True
        plan_event_time = float(plan_summary.get("plan_event_time", 0.0) or 0.0)
        last_adopted_event_time = float(self.team_plan_state.get("last_adopted_plan_event_time", 0.0) or 0.0)
        current_signature = self._team_plan_assignment_signature(plan_summary)
        last_signature = self.team_plan_state.get("last_assignment_signature")
        if plan_event_time > last_adopted_event_time:
            self._emit_event(
                sim_state,
                "team_plan_reuptake_due_to_revision",
                {
                    "plan_id": plan_id,
                    "agent": self.name,
                    "agent_role": self.role,
                    "plan_event_time": plan_event_time,
                    "assignment": self._get_my_team_plan_assignment(sim_state, plan_summary),
                    "target_project": self._extract_team_plan_target_project(plan_summary),
                    "reason": "plan_event_time_newer_than_last_adoption",
                },
            )
            return True
        if current_signature != last_signature:
            self._emit_event(
                sim_state,
                "team_plan_assignment_revision_detected",
                {
                    "plan_id": plan_id,
                    "agent": self.name,
                    "agent_role": self.role,
                    "plan_event_time": plan_event_time,
                    "assignment": self._get_my_team_plan_assignment(sim_state, plan_summary),
                    "target_project": self._extract_team_plan_target_project(plan_summary),
                    "reason": "role_assignment_signature_changed",
                },
            )
            return True
        return False

    def _extract_team_plan_target_project(self, plan_summary):
        assignment = self._get_my_team_plan_assignment(None, plan_summary)
        _semantic, explicit_project_target = self._normalize_team_plan_assignment(assignment)
        project_targets = list((plan_summary or {}).get("project_targets", []) or [])
        return explicit_project_target or (project_targets[0] if project_targets else None)

    def _team_plan_assignment_signature(self, plan_summary):
        summary = dict(plan_summary or {})
        plan_id = str(summary.get("plan_id", "") or "")
        plan_event_time = float(summary.get("plan_event_time", 0.0) or 0.0)
        assignment = self._get_my_team_plan_assignment(None, summary)
        target_project = self._extract_team_plan_target_project(summary)
        payload = {"plan_id": plan_id, "plan_event_time": plan_event_time, "assignment": assignment, "target_project": target_project}
        try:
            return json.dumps(payload, sort_keys=True, default=str)
        except Exception:
            return str(payload)

    def _record_team_plan_response_immediately(self, sim_state, *, plan_summary, response_type, response_reason):
        if sim_state is None or not isinstance(plan_summary, dict):
            return
        plan_id = str(plan_summary.get("plan_id", "") or "")
        assignment = self._get_my_team_plan_assignment(sim_state, plan_summary)
        target_project = self._extract_team_plan_target_project(plan_summary)
        event_map = {
            "agree": "team_plan_agreed",
            "disagree": "team_plan_disagreed",
            "request_clarification": "team_plan_clarification_requested",
            "assignment_accept": "team_plan_assignment_accepted",
            "assignment_decline": "team_plan_assignment_declined",
        }
        self._emit_event(
            sim_state,
            event_map.get(response_type, "team_plan_updated"),
            {
                "plan_id": plan_id,
                "agent": self.name,
                "agent_role": self.role,
                "plan_event_time": float(plan_summary.get("plan_event_time", 0.0) or 0.0),
                "assignment": assignment,
                "target_project": target_project,
                "reason": response_reason,
            },
        )
        self._emit_event(
            sim_state,
            "team_plan_response_emitted_immediately",
            {
                "plan_id": plan_id,
                "agent": self.name,
                "agent_role": self.role,
                "plan_event_time": float(plan_summary.get("plan_event_time", 0.0) or 0.0),
                "assignment": assignment,
                "target_project": target_project,
                "reason": f"{response_type}:{response_reason}",
            },
        )

    def _normalize_team_plan_assignment(self, assignment):
        text = ""
        project_target = None
        if isinstance(assignment, dict):
            text = str(assignment.get("task") or assignment.get("type") or assignment.get("action") or "").lower()
            project_target = assignment.get("project_target") or assignment.get("target_project") or assignment.get("target")
        else:
            text = str(assignment or "").lower()
        explicit_type = str(assignment.get("action_type") or "") if isinstance(assignment, dict) else ""
        if explicit_type:
            for semantic_name, types in self._ASSIGNMENT_ACTIONS.items():
                if explicit_type in types:
                    return semantic_name, project_target
        if any(token in text for token in {"validate", "verification", "check"}):
            return "validate", project_target
        if "connect" in text:
            return "connect", project_target
        if any(token in text for token in {"transport", "logistics", "deliver"}):
            return "transport", project_target
        if any(token in text for token in {"repair", "correct", "fix"}):
            return "repair", project_target
        if any(token in text for token in {"consult", "inspect", "refresh", "observe"}):
            return "epistemic_refresh", project_target
        if any(token in text for token in {"build", "construct", "continue"}):
            return "build", project_target
        return "support", project_target

    def _evaluate_team_plan_fit(self, sim_state, plan_summary):
        """Explicit response to a PROPOSED plan, or ("", reason) when this agent gives none (silence is never support).

        coordination_propensity (with goal_alignment) governs whether the agent engages with the plan at all. An engaged agent supports
        only what it can itself ground in its own legal actions; a plan it cannot ground is answered with a clarification request or a
        decline. No knowledge is granted and nothing is forced.
        """
        assignment = self._get_my_team_plan_assignment(sim_state, plan_summary)
        plan_status = str((plan_summary or {}).get("status", "")).lower()
        policy = getattr(sim_state, "team_plan_policy", {}) or {}
        engagement = (self._trait_value("coordination_propensity") + self._trait_value("goal_alignment")) / 2.0
        if not plan_status:
            return "request_clarification", "missing_plan_status"
        if str((plan_summary or {}).get("proposed_by") or "") == self.name:
            return "", "own_proposal"
        if engagement < float(policy.get("response_engagement_min", 0.25)):
            self._emit_event(sim_state, "team_plan_response_withheld", {"plan_id": (plan_summary or {}).get("plan_id"), "agent_role": self.role, "reason": "below_engagement_threshold", "engagement": round(engagement, 3)})
            return "", "below_engagement_threshold"
        if assignment is None:
            return "agree", "plan_aligns_without_direct_assignment"
        semantic, project_target = self._normalize_team_plan_assignment(assignment)
        if semantic == "support":
            return "request_clarification", "assignment_underspecified"
        grounded, reason = self._assignment_grounding(assignment, project_target)
        if grounded:
            return "assignment_accept", reason
        if reason == "repair_not_groundable_by_my_knowledge":
            return "request_clarification", reason
        return "assignment_decline", reason

    def _team_plan_response_signature(self, sim_state, plan_summary, response_type):
        summary = dict(plan_summary or {})
        plan_id = str(summary.get("plan_id", "") or "")
        plan_event_time = float(summary.get("plan_event_time", 0.0) or 0.0)
        assignment_signature = self._team_plan_assignment_signature(summary)
        payload = {
            "plan_id": plan_id,
            "plan_event_time": plan_event_time,
            "assignment_signature": assignment_signature,
            "response_type": str(response_type or ""),
        }
        try:
            return json.dumps(payload, sort_keys=True, default=str)
        except Exception:
            return str(payload)

    def _should_emit_team_plan_response(self, sim_state, plan_summary, response_type):
        if not response_type:
            return False  # no explicit response (silence is not agreement and is not recorded as a response)
        plan_id = str((plan_summary or {}).get("plan_id", "") or "")
        if not plan_id:
            return True
        signature = self._team_plan_response_signature(sim_state, plan_summary, response_type)
        by_plan = self.team_plan_state.setdefault("last_response_signature_by_plan", {})
        return by_plan.get(plan_id) != signature

    def _mark_team_plan_response_emitted(self, sim_state, plan_summary, response_type):
        plan_id = str((plan_summary or {}).get("plan_id", "") or "")
        if not plan_id:
            return
        signature = self._team_plan_response_signature(sim_state, plan_summary, response_type)
        by_plan = self.team_plan_state.setdefault("last_response_signature_by_plan", {})
        by_plan[plan_id] = signature

    def _record_team_plan_commitment_tick(self, sim_state):
        if sim_state is None:
            return
        now_ts = float(getattr(sim_state, "time", 0.0))
        commit_until = float(self.team_plan_state.get("team_plan_commit_until", 0.0) or 0.0)
        if commit_until > 0.0 and now_ts <= commit_until:
            self.post_acquisition_stabilization_until = max(float(self.post_acquisition_stabilization_until or 0.0), commit_until)
        elif commit_until > 0.0 and not bool(self.team_plan_state.get("commitment_expired_emitted")):
            self.team_plan_state["commitment_expired_emitted"] = True
            self._emit_event(
                sim_state,
                "team_plan_commitment_expired",
                {"plan_id": self.team_plan_state.get("last_adopted_plan_id"), "agent_role": self.role, "reason": "commitment_window_elapsed"},
            )

    def _adopt_committed_team_plan(self, sim_state, plan_summary, reason="consulted_committed_team_plan", source="artifact"):
        if sim_state is None or not isinstance(plan_summary, dict):
            return
        plan_id = str(plan_summary.get("plan_id", "") or "")
        if not plan_id:
            return
        plan_event_time = float(plan_summary.get("plan_event_time", 0.0) or 0.0)
        assignment_signature = self._team_plan_assignment_signature(plan_summary)
        last_signature = self.team_plan_state.get("last_assignment_signature")
        if last_signature and assignment_signature != last_signature:
            self._emit_event(
                sim_state,
                "team_plan_assignment_revision_detected",
                {
                    "plan_id": plan_id,
                    "agent": self.name,
                    "agent_role": self.role,
                    "plan_event_time": plan_event_time,
                    "assignment": self._get_my_team_plan_assignment(sim_state, plan_summary),
                    "target_project": self._extract_team_plan_target_project(plan_summary),
                    "reason": "assignment_signature_changed_before_adoption",
                },
            )
        artifact_id = f"team_plan:{plan_id}"
        if source != "message":
            sim_state.team_knowledge_manager.adopt_artifact(artifact_id, self.name, sim_state.time)
            self.memory_seen_packets.add(artifact_id)
        if plan_id not in (self.team_plan_state.get("known_plans") or {}):
            self._note_known_plan(sim_state, plan_summary, via="consulted")
        previous_adopted = str(self.team_plan_state.get("last_adopted_plan_id") or "")
        if previous_adopted and previous_adopted != plan_id:
            self._retire_assignment(sim_state, "superseded", "newer_plan_adopted", event="team_plan_assignment_superseded")
        self.team_plan_state["adopted_plan_summary"] = dict(plan_summary)
        self.team_plan_state["adopted_plan_closed"] = False
        self.team_plan_state["next_review_at"] = plan_summary.get("review_at")
        self.team_plan_state["revision_due"] = None
        self.team_plan_state["last_adopted_plan_id"] = plan_id
        self.team_plan_state["last_adopted_plan_event_time"] = plan_event_time
        self.team_plan_state["last_adopted_at"] = float(sim_state.time)
        self.team_plan_state["last_assignment_signature"] = assignment_signature
        self.team_plan_state["adoption_reasons"][plan_id] = str(reason)
        consult_signal = self._hook_value("action_utility", "consult_team_artifact", "utility_weight", default=0.5)
        commitment_signal = (self._trait_value("goal_alignment") + consult_signal) / 2.0
        self.team_plan_state["team_plan_commit_until"] = float(sim_state.time) + (12.0 + 10.0 * commitment_signal)
        self.team_plan_state["team_plan_assignment_commit_until"] = float(sim_state.time) + (8.0 + 8.0 * commitment_signal)
        self.team_plan_state["commitment_expired_emitted"] = False
        self._emit_event(
            sim_state,
            "team_plan_adopted_locally",
            {"plan_id": plan_id, "agent_role": self.role, "project_targets": list(plan_summary.get("project_targets", []) or []), "reason": reason, "acquisition_source": source},
        )
        self._emit_event(
            sim_state,
            "team_plan_commitment_started",
            {"plan_id": plan_id, "agent_role": self.role, "team_plan_commit_until": self.team_plan_state["team_plan_commit_until"], "team_plan_assignment_commit_until": self.team_plan_state["team_plan_assignment_commit_until"], "reason": reason},
        )

        goal_summary = str(plan_summary.get("goal_summary", "") or "").strip()
        goal_id = f"team_plan:{plan_id}"
        goal_label = goal_summary or f"execute team plan {plan_id}"
        self._upsert_goal_record(
            label=goal_label,
            goal_id=goal_id,
            source="teammate_or_artifact_influenced",
            status="active",
            priority=0.78 + (0.15 * float(self.goal_alignment)),
            goal_level="phase",
            goal_type="coordination",
            evidence=[artifact_id],
            sim_state=sim_state,
            reason="team_plan_adoption_goal_redirect",
        )
        self._refresh_goal_stack_view()
        self._emit_event(sim_state, "team_plan_goal_redirect_applied", {"plan_id": plan_id, "goal_id": goal_id, "goal_label": goal_label, "agent_role": self.role, "reason": reason})

        assignment = self._get_my_team_plan_assignment(sim_state, plan_summary)
        if assignment is None:
            self._emit_event(sim_state, "team_plan_assignment_applied", {"plan_id": plan_id, "agent_role": self.role, "assignment": None, "grounded": False, "reason": "no_assignment_for_my_role"})
            return
        semantic, explicit_project_target = self._normalize_team_plan_assignment(assignment)
        project_targets = list(plan_summary.get("project_targets", []) or [])
        preferred_target_id = explicit_project_target or None
        grounded, ground_reason = self._assignment_grounding(assignment, preferred_target_id)
        existing_state = self.team_plan_state.get("assignment_state") or {}
        if existing_state.get("plan_id") == plan_id and existing_state.get("signature") == assignment_signature:
            return  # already adopted this exact assignment; a re-read must not revive a finished or retired one
        action_types = list(self._assignment_action_types(assignment))
        criterion = self._assignment_criterion_for(sim_state, action_types, preferred_target_id, since=float(sim_state.time))
        already_met = criterion["status"] == "met"  # the obligation was resolved before this agent could take it up
        if already_met:
            grounded, ground_reason = False, "criterion_already_satisfied"
        self.team_plan_state["assignment"] = assignment
        self.team_plan_state["assignment_target"] = preferred_target_id
        self.team_plan_state["assignment_state"] = {
            "plan_id": plan_id, "signature": assignment_signature, "action_types": action_types, "target": preferred_target_id,
            "status": "applied" if grounded else ("invalidated" if already_met else "ungrounded"), "applied_at": float(sim_state.time), "deviations": 0, "absent_streak": 0, "last_deviation_key": None,
            "aligned_actions": 0, "criterion_kind": criterion["kind"], "grounding_reason": ground_reason, "gap_tokens": [],
        }
        # No movement target, intent category or commitment window is set here: the assignment reaches the Pilot as a preference on the
        # matching legal affordance (see plan_assignment_annotation); the Pilot may follow, defer or deviate.
        self._emit_event(
            sim_state,
            "team_plan_assignment_applied",
            {"plan_id": plan_id, "agent_role": self.role, "assignment": assignment, "assignment_semantic": semantic, "project_targets": project_targets, "target_project": preferred_target_id, "grounded": bool(grounded), "reason": ground_reason},
        )
        if already_met:
            self._emit_event(sim_state, "team_plan_assignment_invalidated", {"plan_id": plan_id, "agent_role": self.role, "stage": "adoption", "reason": ground_reason, "criterion": criterion, "retired": True})
            self._report_assignment_outcome(sim_state, self.team_plan_state["assignment_state"], "invalidated", ground_reason)
        elif not grounded:
            # Not retired: the assignment stays open and visible as ungrounded; the missing repair knowledge is a recognized gap (nothing is granted),
            # and it is grounded later if the agent's own acquisitions make the action legal.
            self._emit_event(sim_state, "team_plan_assignment_blocked", {"plan_id": plan_id, "agent_role": self.role, "stage": "adoption", "reason": ground_reason, "retired": False})
            self._note_assignment_gaps(sim_state, self.team_plan_state["assignment_state"])
        if hasattr(sim_state.team_knowledge_manager, "record_team_plan_response"):
            ack_type = "assignment_accept" if grounded else "assignment_decline"
            ack_signature = f"{assignment_signature}:{ack_type}"
            if self.team_plan_state.get("last_assignment_ack_signature") != ack_signature:
                sim_state.team_knowledge_manager.record_team_plan_response(plan_id=plan_id, responder=self.name, response_type=ack_type, sim_time=sim_state.time, role=self.role, reason=ground_reason)
                self.team_plan_state["last_assignment_ack_signature"] = ack_signature
                self._emit_event(sim_state, "team_plan_assignment_acknowledged", {"plan_id": plan_id, "agent": self.name, "agent_role": self.role, "plan_event_time": plan_event_time, "assignment": assignment, "target_project": preferred_target_id, "grounded": bool(grounded), "reason": ground_reason})

    # ------------------------------------------------------------------ team-plan lifecycle (agent side)
    # PROPOSE -> CONSULT/RESPOND -> (store commits on explicit support) -> LOCAL ADOPTION -> Pilot PREFERENCE -> EXECUTE -> REASSESS.
    # Assignments are built only from this agent's own legal affordances; adoption grounds the assignment against the adopter's own
    # affordances; a grounded assignment becomes a Pilot-visible preference (never a forced action); every outcome is reported.
    _ASSIGNMENT_ACTIONS = {
        "repair": ("repair_or_correct_construction",),
        "validate": ("validate_construction",),
        "connect": ("connect_structures",),
        "build": ("start_construction", "continue_construction"),
        "transport": ("transport_resources",),
        "epistemic_refresh": ("inspect_information_source", "consult_team_artifact"),
    }
    _ASSIGNMENT_PRIORITY = ("repair_or_correct_construction", "validate_construction", "connect_structures", "continue_construction", "start_construction", "transport_resources")
    _ASSIGNMENT_TASK_WORD = {
        "repair_or_correct_construction": "repair", "validate_construction": "validate", "connect_structures": "connect",
        "continue_construction": "build", "start_construction": "build", "transport_resources": "transport",
    }

    def _team_plan_opportunity(self, sim_state, active_plan):
        if not active_plan:
            return True
        if not self.team_plan_state.get("revision_due"):
            return False
        # Only one proposed-or-committed plan exists: a revision may replace it only by naming it as the plan it supersedes.
        adopted = str((self.team_plan_state.get("adopted_plan_summary") or {}).get("plan_id") or "")
        return bool(adopted) and str(active_plan.get("plan_id") or "") == adopted

    def _assignment_action_types(self, assignment):
        if isinstance(assignment, dict) and assignment.get("action_type"):
            explicit = str(assignment["action_type"])
            for types in self._ASSIGNMENT_ACTIONS.values():
                if explicit in types:
                    return tuple(types)
            return (explicit,)
        semantic, _target = self._normalize_team_plan_assignment(assignment)
        return tuple(self._ASSIGNMENT_ACTIONS.get(semantic, ()))

    def _assignment_grounding(self, assignment, project_target):
        """Can THIS agent execute the assignment now? Judged only against its own legal affordances (no hidden truth, no role gate)."""
        types = set(self._assignment_action_types(assignment))
        if not types:
            return False, "assignment_underspecified"
        affordances = list(getattr(self, "_last_pilot_affordances", None) or [])
        same_type = [a for a in affordances if a.get("action_type") in types]
        if not same_type:
            return False, "no_matching_legal_action_for_me"
        if project_target and str(project_target) != "active_construction":
            same_type = [a for a in same_type if str(a.get("target_id") or "") == str(project_target)]
            if not same_type:
                return False, "assigned_target_not_available_for_that_action"
        if all(a.get("repair_ready") is False for a in same_type):
            return False, "repair_not_groundable_by_my_knowledge"
        if all(a.get("reachable") is False for a in same_type):
            return False, "assigned_target_unreachable"
        return True, "grounded_in_my_legal_actions"

    def _build_plan_assignments(self, sim_state):
        """Concrete role assignments from the PROPOSER's own legal affordances (the roster is common knowledge; teammate legality is not)."""
        affordances = list(getattr(self, "_last_pilot_affordances", None) or [])
        candidates, seen = [], set()
        for action_type in self._ASSIGNMENT_PRIORITY:
            for a in affordances:
                target = str(a.get("target_id") or "")
                if a.get("action_type") != action_type or not target or a.get("repair_ready") is False or a.get("reachable") is False:
                    continue
                key = (self._ASSIGNMENT_TASK_WORD[action_type] == "build" and "build" or action_type, target)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({"task": self._ASSIGNMENT_TASK_WORD[action_type], "action_type": action_type, "project_target": target, "basis": "proposer_legal_affordance"})
        roles = [self.role] + sorted({str(x.role) for x in getattr(sim_state, "agents", []) if str(x.role) != self.role})
        assignments = {role: candidate for role, candidate in zip(roles, candidates)}
        return assignments or {self.role: "lead_next_action"}

    _OPEN_ASSIGNMENT_STATES = frozenset({"applied", "started"})
    _KNOWN_PLAN_FIELDS = ("plan_id", "status", "goal_summary", "project_targets", "assignments_by_role", "proposed_by", "review_at", "expires_at", "supersedes_plan_id", "plan_event_time", "committed_at", "success_criteria")

    def plan_assignment_annotation(self, action_type, target_id):
        """Read-only: does this affordance match the committed assignment this agent adopted and can still ground?"""
        state = self.team_plan_state.get("assignment_state")
        if not state or state.get("status") not in self._OPEN_ASSIGNMENT_STATES:
            return None
        if str(action_type) not in set(state.get("action_types") or ()):
            return None
        if state.get("target") and str(target_id or "") != str(state["target"]):
            return None
        return {"plan_id": state.get("plan_id"), "criterion_kind": state.get("criterion_kind"), "aligned_actions": int(state.get("aligned_actions", 0)), "assignment_status": state.get("status")}

    # ---- what this agent KNOWS of team plans (read via consult, received by message, or authored): the only source of plan content a Pilot sees
    def _note_known_plan(self, sim_state, summary, via):
        plan_id = str((summary or {}).get("plan_id") or "")
        if not plan_id or sim_state is None:
            return
        known = self.team_plan_state.setdefault("known_plans", {})
        copy = json.loads(json.dumps({k: (summary or {}).get(k) for k in self._KNOWN_PLAN_FIELDS}, default=str))
        previous = (known.get(plan_id) or {}).get("summary") or {}
        if previous and previous.get("plan_event_time") is not None and copy.get("plan_event_time") is not None and float(copy["plan_event_time"]) < float(previous["plan_event_time"]):
            return  # an older version relayed by a teammate never replaces a newer copy this agent already holds
        # acquisition source: the shared artifact (read or authored) or communication
        known[plan_id] = {"summary": copy, "read_at": float(sim_state.time), "via": str(via), "source": "message" if str(via) == "message" else "artifact"}
        for stale in sorted(known, key=lambda k: known[k]["read_at"])[:-6]:
            known.pop(stale, None)

    def _known_plan_entry(self, sim_state):
        known = self.team_plan_state.get("known_plans") or {}
        if not known:
            return None
        now = float(sim_state.time)
        adopted = str(self.team_plan_state.get("last_adopted_plan_id") or "")
        if adopted in known:
            return known[adopted]
        live = [e for e in known.values() if e["summary"].get("expires_at") is None or now < float(e["summary"]["expires_at"])]
        pool = live or list(known.values())
        return max(pool, key=lambda e: e["read_at"])

    def known_plan_summary_for_sharing(self, sim_state):
        """What this agent can legitimately tell a teammate about a plan: its own acquired copy, never the live store."""
        entry = self._known_plan_entry(sim_state) if sim_state is not None else None
        if not entry:
            return None
        now = float(sim_state.time)
        expires = entry["summary"].get("expires_at")
        return dict(entry["summary"]) if expires is None or now < float(expires) else None

    def _unread_live_plan_artifact(self, sim_state):
        """True when a live team-plan artifact sits on the shared workspace in a version this agent has not read (existence only, no content)."""
        manager = getattr(sim_state, "team_knowledge_manager", None)
        if manager is None:
            return False
        for aid, artifact in manager.artifacts.items():
            content = artifact.content if isinstance(artifact.content, dict) else {}
            if artifact.artifact_type != "team_plan" or content.get("status") not in {"proposed", "committed"}:
                continue
            if self._artifact_version_signature(artifact) in self.artifact_consult_sig_memory:
                continue
            held = ((self.team_plan_state.get("known_plans") or {}).get(str(content.get("plan_id"))) or {}).get("summary") or {}
            if held and held.get("status") == content.get("status") and held.get("assignments_by_role") == content.get("assignments_by_role"):
                continue  # this agent already holds this version (e.g. it authored it)
            return True
        return False

    def _assignment_criterion_for(self, sim_state, action_types, target, since=None):
        """Task-level success criterion of an assignment, evaluated against what the agent can observe of the project (read-only)."""
        types = set(action_types or ())
        kind = ("transport" if "transport_resources" in types else "repair" if "repair_or_correct_construction" in types else
                "validate" if "validate_construction" in types else "build" if types & {"start_construction", "continue_construction"} else
                "connect" if "connect_structures" in types else "epistemic")
        out = {"kind": kind, "target": target, "status": "indeterminate", "detail": "action_completion_is_the_criterion"}
        construction = getattr(getattr(sim_state, "environment", None), "construction", None)
        project = (construction.projects.get(str(target)) if construction is not None and target else None)
        if not isinstance(project, dict):
            return out
        required = int((project.get("required_resources") or {}).get("bricks", 0) or 0)
        delivered = int((project.get("delivered_resources") or {}).get("bricks", 0) or 0)
        failed = bool(construction.observed_validation_failure(project))
        status = str(construction.observable_status(project) or "")
        if kind == "transport":
            met = bool(project.get("resource_complete")) or (required > 0 and delivered >= required)
            out.update(status="met" if met else "open", detail=f"material {delivered}/{required}")
        elif kind == "repair":
            out.update(status="open" if failed else "met", detail="observed_failure_stands" if failed else "repair_obligation_resolved")
        elif kind == "validate":
            attempted_at = project.get("last_validation_attempt_time")
            attempted_since = since is not None and attempted_at is not None and float(attempted_at) > float(since)  # an earlier failed attempt is not this obligation
            met = status == "complete" or bool(project.get("validated_complete")) or attempted_since
            out.update(status="met" if met else "open", detail="validation_result_observed" if met else "validation_pending")
        elif kind == "build":
            met = bool(project.get("structurally_complete")) or status in {"ready_for_validation", "complete"}
            out.update(status="met" if met else "open", detail="physically_complete" if met else "build_steps_remaining")
        return out

    def _assignment_criterion(self, sim_state, state):
        return self._assignment_criterion_for(sim_state, state.get("action_types"), state.get("target"), since=state.get("applied_at"))

    def team_plan_context(self, sim_state):
        """Controller-neutral team-plan view (schema team_plan_context/1): everything a Pilot may legitimately know about plans.

        Built ONLY from this agent's acquired copy of a plan (consulted, received, authored) and its own assignment lifecycle; the live
        store is never exposed. A plan the agent has not read appears only as an existence flag. Any Pilot (baseline, LLM, other) gets
        the same facts; none reads TeamKnowledgeManager. Affordance markers (`plan_assignment`) are added by the context builder.
        """
        now = float(sim_state.time)
        st = self.team_plan_state
        entry = self._known_plan_entry(sim_state)
        known_plan = None
        if entry:
            summary = dict(entry["summary"])
            expires = summary.get("expires_at")
            status_when_read = summary.pop("status", None)
            known_plan = {**summary, "status_when_read": status_when_read, "read_at": entry["read_at"], "read_via": entry["via"], "age_s": round(now - entry["read_at"], 1),
                          "expired": bool(expires is not None and now >= float(expires))}
        state = st.get("assignment_state") or {}
        adopted_id = str(st.get("last_adopted_plan_id") or "") or None
        mine = None
        if state and known_plan and state.get("plan_id") == known_plan.get("plan_id"):
            open_like = state.get("status") in self._OPEN_ASSIGNMENT_STATES | {"ungrounded"}
            mine = {
                "assignment": st.get("assignment"), "status": state.get("status"), "grounded": state.get("status") in self._OPEN_ASSIGNMENT_STATES,
                "grounding_reason": state.get("grounding_reason"), "action_types": list(state.get("action_types") or ()), "target": state.get("target"),
                "success_criterion": self._assignment_criterion(sim_state, state) if open_like else None,
                "progress": {"aligned_actions": int(state.get("aligned_actions", 0)), "deviations": int(state.get("deviations", 0)), "started": state.get("status") == "started" or int(state.get("aligned_actions", 0)) > 0},
                "recognized_gap_tokens": list(state.get("gap_tokens") or ()),
            }
        review_at = st.get("next_review_at")
        return {
            "schema": "team_plan_context/1",
            "known_plan": known_plan,
            "unread_live_plan_artifact": bool(self._unread_live_plan_artifact(sim_state)),
            "adopted": bool(adopted_id and known_plan and adopted_id == known_plan.get("plan_id") and not st.get("adopted_plan_closed")),
            "adopted_plan_id": adopted_id,
            "my_assignment": mine,
            "review": {"next_review_at": review_at, "review_due": bool(review_at is not None and now >= float(review_at)), "expires_at": (known_plan or {}).get("expires_at"),
                       "expired": bool((known_plan or {}).get("expired")), "revision_due": st.get("revision_due")},
        }

    def _report_assignment_outcome(self, sim_state, state, outcome, reason):
        manager = getattr(sim_state, "team_knowledge_manager", None)
        if manager is not None and hasattr(manager, "record_assignment_outcome"):
            manager.record_assignment_outcome(plan_id=str(state.get("plan_id")), role=str(self.role), outcome=outcome, sim_time=float(sim_state.time), agent=self.name, reason=reason)

    def _retire_assignment(self, sim_state, status, reason, *, event=None, revision=None, **extra):
        state = self.team_plan_state.get("assignment_state")
        if not state or state.get("status") not in self._OPEN_ASSIGNMENT_STATES | {"ungrounded"}:
            return
        state["status"] = status
        if event:
            self._emit_event(sim_state, event, {"plan_id": state.get("plan_id"), "agent_role": self.role, "assignment_actions": list(state.get("action_types") or ()), "target_project": state.get("target"), "reason": reason, "retired": True, "aligned_actions": int(state.get("aligned_actions", 0)), **extra})
        if status in {"completed", "blocked", "invalidated"}:
            self._report_assignment_outcome(sim_state, state, status, reason)
        if revision:
            self.team_plan_state["revision_due"] = revision

    def _note_assignment_gaps(self, sim_state, state):
        """An ungrounded repair is a RECOGNIZED knowledge gap (the missing rule ids the Mecha already states on the repair affordance); nothing is granted."""
        types = set(state.get("action_types") or ())
        tokens = set()
        for a in list(getattr(self, "_last_pilot_affordances", None) or []):
            if a.get("action_type") in types and a.get("repair_ready") is False and (not state.get("target") or str(a.get("target_id") or "") == str(state["target"])):
                tokens |= {str(b) for b in (a.get("repair_blockers") or [])}
        if tokens and tokens != set(state.get("gap_tokens") or ()):
            state["gap_tokens"] = sorted(tokens)
            self._record_known_gaps_from_blockers(sorted(tokens), sim_state=sim_state, project_id=state.get("target"))

    def _note_plan_assignment_selection(self, sim_state, decision, context):
        state = self.team_plan_state.get("assignment_state")
        if not state or state.get("status") not in self._OPEN_ASSIGNMENT_STATES:
            return
        matched = (decision.selected_action.value in set(state.get("action_types") or ())) and (not state.get("target") or str(decision.target_id or "") == str(state["target"]))
        if matched:
            state["absent_streak"] = 0
            if state["status"] == "applied":
                state["status"] = "started"
                self._emit_event(sim_state, "team_plan_assignment_started", {"plan_id": state["plan_id"], "agent_role": self.role, "action": decision.selected_action.value, "target_project": decision.target_id, "reason": "pilot_selected_assigned_action"})
            return
        offered = any(a.get("plan_assignment_plan_id") for a in (context.action_affordances or []))
        if offered:
            state["absent_streak"] = 0
            key = (decision.selected_action.value, str(decision.target_id or ""))
            if state.get("last_deviation_key") != key:
                state["last_deviation_key"] = key
                state["deviations"] = int(state.get("deviations", 0)) + 1
                self._emit_event(sim_state, "team_plan_assignment_deviated", {"plan_id": state["plan_id"], "agent_role": self.role, "action": decision.selected_action.value, "target_project": decision.target_id, "assigned_actions": list(state.get("action_types") or ()), "assigned_target": state.get("target"), "reason": "pilot_chose_other_legal_action", "retired": False})
            return
        state["absent_streak"] = int(state.get("absent_streak", 0)) + 1
        if state["absent_streak"] >= 2:
            self._retire_assignment(sim_state, "blocked", "assigned_action_no_longer_legal_for_me", event="team_plan_assignment_blocked", revision="assignment_blocked")
            self._emit_event(sim_state, "team_plan_reassessed", {"plan_id": state["plan_id"], "agent_role": self.role, "trigger": "assignment_blocked", "outcome": "revision_due"})

    def _note_plan_assignment_completion(self, sim_state, payload):
        """A completed matching action is PARTIAL PROGRESS toward the assignment; it retires the assignment only when its success criterion is met."""
        state = self.team_plan_state.get("assignment_state")
        if not state or state.get("status") not in self._OPEN_ASSIGNMENT_STATES:
            return
        done = str(getattr(payload.get("decision_action"), "value", payload.get("decision_action")) or "")
        if done not in set(state.get("action_types") or ()):
            return
        if state.get("target") and str(payload.get("project_id") or "") not in {"", str(state["target"])}:
            return
        state["aligned_actions"] = int(state.get("aligned_actions", 0)) + 1
        criterion = self._assignment_criterion(sim_state, state)
        self._emit_event(sim_state, "team_plan_aligned_action_completed", {"plan_id": state["plan_id"], "agent_role": self.role, "action": done, "target_project": payload.get("project_id"), "aligned_actions": state["aligned_actions"], "criterion_status": criterion["status"], "criterion_detail": criterion["detail"]})
        if criterion["status"] in {"met", "indeterminate"}:
            self._complete_assignment(sim_state, criterion, via="aligned_action")

    def _complete_assignment(self, sim_state, criterion, via):
        state = self.team_plan_state.get("assignment_state") or {}
        plan_id = state.get("plan_id")
        self._retire_assignment(sim_state, "completed", "success_criterion_met" if criterion["status"] == "met" else "assigned_action_completed", event="team_plan_assignment_completed",
                                criterion=criterion, via=via, contributed=int(state.get("aligned_actions", 0)) > 0)
        self._emit_event(sim_state, "team_plan_reassessed", {"plan_id": plan_id, "agent_role": self.role, "trigger": "assignment_completed", "outcome": "continue_plan_open_until_review"})

    def _tick_assignment(self, sim_state):
        """Per-tick lifecycle of this agent's own assignment: late grounding of an ungrounded one, and its success criterion (it may be
        met by anyone's work, not only this agent's action)."""
        state = self.team_plan_state.get("assignment_state")
        if not state:
            return
        status = state.get("status")
        if status == "ungrounded":
            criterion = self._assignment_criterion(sim_state, state)
            if criterion["status"] == "met":
                self._retire_assignment(sim_state, "invalidated", "criterion_satisfied_before_grounding", event="team_plan_assignment_invalidated", criterion=criterion)
                return
            grounded, reason = self._assignment_grounding(self.team_plan_state.get("assignment"), state.get("target"))
            if grounded:
                state["status"], state["grounding_reason"] = "applied", reason
                self._emit_event(sim_state, "team_plan_assignment_applied", {"plan_id": state["plan_id"], "agent_role": self.role, "assignment": self.team_plan_state.get("assignment"), "target_project": state.get("target"), "grounded": True, "reason": "grounded_later:" + reason})
                self._emit_event(sim_state, "team_plan_assignment_grounded_later", {"plan_id": state["plan_id"], "agent_role": self.role, "reason": reason})
            else:
                state["grounding_reason"] = reason
                self._note_assignment_gaps(sim_state, state)
            return
        if status in self._OPEN_ASSIGNMENT_STATES:
            criterion = self._assignment_criterion(sim_state, state)
            if criterion["status"] == "met":
                self._complete_assignment(sim_state, criterion, via="criterion_observed")

    def _team_plan_lifecycle_tick(self, sim_state):
        """Time-driven reassessment of the plan this agent adopted, from its own adopted copy (no read of the live store)."""
        summary = self.team_plan_state.get("adopted_plan_summary")
        if not summary or self.team_plan_state.get("adopted_plan_closed"):
            return
        now = float(sim_state.time)
        plan_id = str(summary.get("plan_id"))
        if summary.get("expires_at") is not None and now >= float(summary["expires_at"]):
            self.team_plan_state["adopted_plan_closed"] = True
            self._retire_assignment(sim_state, "expired", "plan_expiry_reached", event="team_plan_assignment_expired", revision="plan_expired")
            self._emit_event(sim_state, "team_plan_reassessed", {"plan_id": plan_id, "agent_role": self.role, "trigger": "expiry_reached", "outcome": "plan_expired_revision_due"})
            self.team_plan_state["revision_due"] = "plan_expired"
            return
        self._tick_assignment(sim_state)
        review_at = self.team_plan_state.get("next_review_at")
        if review_at is not None and now >= float(review_at):
            state = self.team_plan_state.get("assignment_state") or {}
            mine = state.get("plan_id") == plan_id
            self.team_plan_state["next_review_at"] = now + float((getattr(sim_state, "team_plan_policy", {}) or {}).get("review_after_s", 20.0))
            # A review never replaces a plan on its own: an agent whose part is finished (or who had none) leaves the plan standing for the
            # roles still working on it. The slot frees when the plan completes/blocks/expires, or an agent whose assignment blocked
            # (or whose plan expired) explicitly supersedes it.
            outcome = "continue" if (not mine or state.get("status") in self._OPEN_ASSIGNMENT_STATES | {"ungrounded"}) else f"own_assignment_{state.get('status')}_plan_stands"
            self._emit_event(sim_state, "team_plan_reassessed", {"plan_id": plan_id, "agent_role": self.role, "trigger": "review_time_reached", "outcome": outcome, "assignment_status": state.get("status") if mine else None})

    def _seed_task_defined_goals(self, sim_state=None):
        if not self.task_model:
            return
        mission_goal_key = None
        phase_goal_keys = {}
        for g in self.task_model.goals.values():
            if not g.enabled:
                continue
            status = "candidate"
            source = "task_defined"
            if g.goal_id in set(self.initial_goal_seeds or []):
                status = "active"
            elif g.goal_level == "mission":
                status = "queued"

            parent_goal_key = None
            goal_level = (g.goal_level or "").strip().lower()
            if goal_level == "mission":
                parent_goal_key = None
            elif goal_level == "phase":
                parent_goal_key = mission_goal_key
            else:
                parent_goal_key = mission_goal_key

            rec = self._upsert_goal_record(
                label=g.label,
                goal_id=g.goal_id,
                source=source,
                status=status,
                priority=0.9 if g.goal_level == "mission" else 0.6,
                evidence=[f"goal_level={g.goal_level}", f"phase_scope={g.phase_scope}"],
                completion_conditions=[g.success_conditions] if g.success_conditions else [],
                activation_conditions=["phase_alignment", "prerequisite_rules"],
                parent_goal_key=parent_goal_key,
                goal_level=g.goal_level,
                goal_type="canonical",
                trust_tier="canonical",
                sim_state=sim_state,
                reason="task_goal_seeded",
            )
            if goal_level == "mission":
                mission_goal_key = rec.goal_key
            elif goal_level == "phase":
                phase_goal_keys[g.goal_id] = rec.goal_key

        for key in list(self.goal_order):
            goal = self.goal_registry.get(key)
            if not goal or goal.goal_level != "support" or goal.parent_goal_key:
                continue
            goal.parent_goal_key = mission_goal_key
        self._refresh_goal_stack_view()
    def _should_request_explanation(self):
        mode = (self.planner_cadence.explanation_mode or "never").lower()
        next_call = self.planner_call_count + 1
        if mode == "always":
            return True
        if mode == "every_n_calls":
            return next_call % max(1, self.planner_cadence.explanation_every_n_calls) == 0
        if mode == "probability":
            return self._rng.random() < self.planner_cadence.explanation_probability
        return False

    def _phase_matches(self, phase_scope, current_phase_name):
        scope = str(phase_scope or "all").strip().lower()
        if scope in {"", "all"}:
            return True
        phase = str(current_phase_name or "").strip().lower()
        if scope == "planning":
            return "phase 1" in phase or "plan" in phase
        if scope == "phase1":
            return "phase 1" in phase
        if scope == "phase2":
            return "phase 2" in phase
        return scope in phase

    def _goal_definition_for(self, goal_id):
        if not self.task_model:
            return None
        return self.task_model.goals.get(goal_id)

    def _canonical_readiness_goal_id(self):
        if not self.task_model:
            return None

        candidate_ids = []
        if self.current_plan is not None:
            candidate_ids.extend([gid for gid in (self.current_plan.associated_goal_ids or []) if gid])
        candidate_ids.extend([g.get("goal_id") for g in self.goal_stack if g.get("goal_id")])

        for level in ("mission", "phase", "role", "support"):
            for goal_id in candidate_ids:
                definition = self.task_model.goals.get(goal_id)
                if not definition or not definition.enabled:
                    continue
                if str(definition.goal_level).strip().lower() == level:
                    return goal_id
        return None

    def _activate_support_goal(self, label, reason, sim_state=None, priority=0.7, source="derived_from_rule"):
        goal_id = f"SUPPORT_{str(label).strip().upper()}"
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        activation_state = self.support_goal_activation_state.setdefault(goal_id, {"last_reason": None, "last_time": -999.0})
        existing_goal = self.goal_registry.get(goal_id)
        duplicate_reason = (
            existing_goal is not None
            and existing_goal.status in {"active", "queued", "candidate"}
            and str(activation_state.get("last_reason")) == str(reason)
            and (now_ts - float(activation_state.get("last_time", -999.0))) <= max(1.0, self.support_goal_update_interval_s)
        )
        if duplicate_reason:
            self._emit_event(
                sim_state,
                "support_goal_activation_deduplicated",
                {"goal_id": goal_id, "label": label, "reason": reason},
            )
            return existing_goal
        mission_goal = next((g for g in self.goal_registry.values() if g.goal_level == "mission"), None)
        goal = self._upsert_goal_record(
            label=label,
            goal_id=goal_id,
            source=source,
            status="active",
            priority=priority,
            evidence=[reason],
            parent_goal_key=mission_goal.goal_key if mission_goal else None,
            activation_conditions=["runtime_trigger"],
            goal_level="support",
            goal_type="runtime_support",
            trust_tier="normal",
            sim_state=sim_state,
            reason="support_goal_activated",
        )
        activation_state["last_reason"] = str(reason)
        activation_state["last_time"] = now_ts
        self.activity_log.append(f"Support goal active: {goal.label} ({reason})")
        return goal

    def _baseline_epistemic_sources_completed(self):
        team_done = self.source_inspection_state.get("Team_Info") == "inspected"
        role_source = f"{self.role}_Info"
        role_done = self.source_inspection_state.get(role_source) == "inspected"
        return bool(team_done and role_done)

    def _has_meaningful_consultable_artifact(self, sim_state):
        if sim_state is None or not hasattr(sim_state, "team_knowledge_manager"):
            return False
        manager = sim_state.team_knowledge_manager
        if not getattr(manager, "artifacts", {}):
            return False
        meaningful_events = {
            "externalized_artifact",
            "construction_externalized",
            "construction_artifact_updated",
            "artifact_uptake",
        }
        return any(str(update.get("event") or "") in meaningful_events for update in list(manager.recent_updates or [])[-8:])

    def _support_goal_executable(self, goal, sim_state, environment):
        if goal is None:
            return False, "missing_goal"
        label = str(goal.label or "").strip().lower()
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        nonexec = max(
            [int(v or 0) for k, v in self.support_goal_nonexec_counts.items() if str(k).startswith(f"{goal.goal_id}:")] or [0]
        )
        if label == "acquire_missing_dik":
            if nonexec >= 4:
                return False, "repeated_non_executable_support_goal"
            return bool(self._candidate_information_sources(environment, sim_state=sim_state)), "missing_accessible_information_source"
        if label == "unblock_inspection":
            if nonexec >= 4:
                return False, "repeated_non_executable_support_goal"
            repeated_stall = any(v >= 3 for v in self.inspect_stall_counts.values())
            return (
                repeated_stall and bool(self._candidate_information_sources(environment, sim_state=sim_state)),
                "no_inspection_stall_or_accessible_source",
            )
        if label == "consult_artifact":
            executable = self._baseline_epistemic_sources_completed() and self._has_meaningful_consultable_artifact(sim_state)
            return executable, "artifact_not_grounded"
        if label == "refresh_assumptions":
            epistemic = self._epistemic_sufficiency(environment, sim_state=sim_state)
            needs_refresh = bool(
                epistemic.get("role_missing")
                or epistemic.get("stale_grounding")
                or epistemic.get("poor_progress")
                or epistemic.get("construction_state_needs_recheck")
            )
            return needs_refresh and bool(self._candidate_information_sources(environment, sim_state=sim_state)), "assumptions_currently_fresh"
        if label == "integrate_new_derivation":
            if not self.derivation_events:
                return False, "no_recent_derivation"
            last_ts = float(self.derivation_events[-1].get("time", -999.0) or -999.0)
            return (now_ts - last_ts) <= 20.0, "derivation_stale"
        if label in {"repair_detected_mismatch", "validate_externalization"}:
            mismatch_detected = any("mismatch with construction" in str(e).lower() for e in self.activity_log[-8:])
            if mismatch_detected:
                return True, "ok"
            construction = getattr(environment, "construction", None)
            for project in (getattr(construction, "projects", {}) or {}).values():
                if _observed_status(project) in {"needs_repair", "ready_for_validation"}:
                    return True, "ok"
            return False, "no_live_construction_mismatch"
        return True, "ok"

    def _update_goal_states_from_runtime(self, sim_state, environment):
        if not self.task_model:
            self._refresh_goal_stack_view()
            return
        self._refresh_source_memory_state(environment, sim_state=sim_state)
        phase_name = (environment.get_current_phase() or {}).get("name", "")
        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        phase_changed = bool(self.last_phase_name and self.last_phase_name != phase_name)

        for key in list(self.goal_order):
            goal = self.goal_registry.get(key)
            if goal is None:
                continue
            definition = self._goal_definition_for(goal.goal_id)
            if definition is None:
                continue

            in_scope = self._phase_matches(definition.phase_scope, phase_name)
            if not in_scope and goal.status in {"active", "candidate", "queued"}:
                goal.status = "inactive"
                goal.last_transition_reason = "phase_out_of_scope"
                self._log_goal_transition(sim_state, goal, "phase_out_of_scope")
                continue
            if in_scope and goal.status == "inactive":
                goal.status = "candidate"
                goal.last_transition_reason = "phase_in_scope"
                self._log_goal_transition(sim_state, goal, "phase_in_scope")

            prereq_rules = set(definition.prerequisite_rules)
            if prereq_rules and not prereq_rules.intersection(knowledge_ids):
                if goal.status in {"active", "candidate", "queued"}:
                    goal.status = "blocked"
                    goal.blocking_reasons = sorted(set((goal.blocking_reasons or []) + ["missing_prerequisite_rules"]))
                    goal.last_transition_reason = "goal_blocked_prerequisites"
                    self._log_goal_transition(sim_state, goal, "goal_blocked_prerequisites")
                continue

            if goal.status == "blocked":
                reasons = set(goal.blocking_reasons or [])
                reasons.discard("missing_prerequisite_rules")
                goal.blocking_reasons = sorted(reasons)
                goal.status = "candidate"
                goal.last_transition_reason = "goal_unblocked_prerequisites"
                self._log_goal_transition(sim_state, goal, "goal_unblocked_prerequisites")

            if goal.status in {"candidate", "queued"} and in_scope:
                goal.status = "active"
                goal.last_transition_reason = "goal_activated_by_scope"
                self._log_goal_transition(sim_state, goal, "goal_activated_by_scope")

            success = (definition.success_conditions or "").lower()
            if "artifact" in success and any(str(p).startswith("whiteboard:") for p in self.memory_seen_packets):
                if goal.status not in {"satisfied", "invalidated", "abandoned"}:
                    goal.status = "satisfied"
                    goal.last_transition_reason = "goal_satisfied_artifact_evidence"
                    self._log_goal_transition(sim_state, goal, "goal_satisfied_artifact_evidence")
            if "dik" in success and (len(info_ids) + len(knowledge_ids)) >= 3 and goal.status in {"active", "candidate", "queued"}:
                goal.status = "satisfied"
                goal.last_transition_reason = "goal_satisfied_dik_evidence"
                self._log_goal_transition(sim_state, goal, "goal_satisfied_dik_evidence")

            if phase_changed and goal.goal_level == "phase" and in_scope and goal.status == "active":
                goal.priority = self._goal_priority(goal.status, min(1.0, goal.priority + 0.1))
                self._log_goal_transition(sim_state, goal, "goal_reprioritized_phase_transition")

        role_source = f"{self.role}_Info"
        missing_baseline_sources = {
            source_id
            for source_id in ("Team_Info", role_source)
            if source_id in environment.knowledge_packets
            and self._has_packet_access(source_id)
            and not bool(self.source_memory_state.get(source_id, {}).get("ever_inspected"))
        }
        critical_needs = self._critical_unmet_source_targets(sim_state, environment)
        epistemic = self._epistemic_sufficiency(environment, sim_state=sim_state)
        info_pressure = float(min(3.0, len(critical_needs) + len(missing_baseline_sources)))
        missing_dik = len(self.known_gaps) > 0 or (len(info_ids) + len(knowledge_ids)) < 2 or bool(missing_baseline_sources) or bool(critical_needs)
        if missing_dik:
            info_goal = self._activate_support_goal(
                "acquire_missing_dik",
                "missing_dik_detected",
                sim_state=sim_state,
                priority=min(0.94, 0.82 + (0.04 * info_pressure)),
                source="derived_from_rule",
            )
            if info_goal is not None and info_goal.status in {"active", "candidate", "queued"}:
                info_goal.priority = self._goal_priority(info_goal.status, min(0.95, 0.78 + (0.05 * info_pressure)))

        closure_project_id = self._live_project_closure_commitment(environment, sim_state=sim_state)
        closure_project = environment.construction.projects.get(closure_project_id) if closure_project_id else None
        closure_guarded = bool(
            closure_project_id
            and isinstance(closure_project, dict)
            and str(closure_project.get("status")) == "ready_for_validation"
        )
        if any("mismatch with construction" in e.lower() for e in self.activity_log[-6:]):
            if closure_guarded:
                self._emit_event(
                    sim_state,
                    "mismatch_support_goal_deferred_for_closure",
                    {"project_id": closure_project_id, "reason": "closure_commitment_active"},
                )
            else:
                self._activate_support_goal("repair_detected_mismatch", "construction_mismatch_detected", sim_state=sim_state, priority=0.85, source="derived_from_rule")
                self._activate_support_goal("validate_externalization", "validation_needed_after_mismatch", sim_state=sim_state, priority=0.8, source="derived_from_rule")
        blocked_projects = []
        for project in getattr(environment.construction, "projects", {}).values():
            if not isinstance(project, dict):
                continue
            status = _observed_status(project)
            if status == "needs_repair":
                blocked_projects.append(str(project.get("id")))
                continue
            if status == "ready_for_validation" and (
                str(project.get("closure_status") or "") in {"assigned", "in_progress", "failed"}
                or int(project.get("closure_attempt_count", 0) or 0) >= 1
            ):
                blocked_projects.append(str(project.get("id")))
        if blocked_projects:
            self._emit_event(
                sim_state,
                "blocked_project_support_pressure_applied",
                {"project_ids": sorted({p for p in blocked_projects if p}), "count": len(blocked_projects)},
            )
            self._activate_support_goal(
                "validate_externalization",
                "blocked_project_support_pressure",
                sim_state=sim_state,
                priority=0.9,
                source="derived_from_rule",
            )
            self._activate_support_goal(
                "repair_detected_mismatch",
                "blocked_project_support_pressure",
                sim_state=sim_state,
                priority=0.88,
                source="derived_from_rule",
            )

        if getattr(self, "derivation_events", []):
            last = self.derivation_events[-1]
            has_concrete_project_work = any(
                isinstance(project, dict)
                and (
                    (
                        int(project.get("required_resources", {}).get("bricks", 0) or 0)
                        > int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
                    )
                    or (
                        bool(project.get("resource_complete"))
                        and float(project.get("physical_build_progress", 0.0) or 0.0) <= 0.0
                    )
                )
                for project in getattr(environment.construction, "projects", {}).values()
            )
            if has_concrete_project_work:
                self._emit_event(
                    sim_state,
                    "support_goal_activation_deferred",
                    {"goal_id": "SUPPORT_INTEGRATE_NEW_DERIVATION", "reason": "concrete_project_work_available"},
                )
            else:
                self._activate_support_goal("integrate_new_derivation", f"derivation:{last.get('derivation_id')}", sim_state=sim_state, priority=0.65, source="derived_from_rule")

        if (
            sim_state is not None
            and self._baseline_epistemic_sources_completed()
            and self._has_meaningful_consultable_artifact(sim_state)
        ):
            consult_signal = (
                self._trait_value("artifact_consultation_tendency")
                + self._trait_value("goal_alignment")
                + self._hook_value("action_utility", "consult_team_artifact", "utility_weight", default=0.5)
            ) / 3.0
            consult_priority = min(
                0.95,
                0.5
                + (0.3 * consult_signal),
            )
            self._activate_support_goal(
                "consult_artifact",
                "teammate/shared-artifact influenced",
                sim_state=sim_state,
                priority=consult_priority,
                source="teammate_or_artifact_influenced",
            )
        else:
            for goal in self.goal_registry.values():
                if goal.goal_id == "SUPPORT_CONSULT_ARTIFACT" and goal.status in {"active", "queued", "candidate"}:
                    goal.status = "inactive"
                    goal.last_transition_reason = "consult_artifact_deferred_until_baseline_epistemic_ready"
                    self._log_goal_transition(sim_state, goal, "consult_artifact_deferred_until_baseline_epistemic_ready")

        stalled_teammates = self._stalled_teammates(sim_state)
        if stalled_teammates:
            help_signal = (
                self._trait_value("help_tendency")
                + self._hook_value("action_utility", "request_assistance", "utility_weight", default=0.5)
                + self._hook_value("decision_bias", "assist_stalled_teammate", "priority_weight", default=0.5)
            ) / 3.0
            assist_priority = min(
                0.95,
                0.56
                + (0.3 * help_signal),
            )
            self._activate_support_goal(
                "assist_teammate",
                f"stalled_teammate_detected:{','.join(stalled_teammates[:2])}",
                sim_state=sim_state,
                priority=assist_priority,
                source="derived_from_rule",
            )
            self.active_intent["min_commit_until"] = max(
                float(self.active_intent.get("min_commit_until", 0.0) or 0.0),
                float(sim_state.time) + (8.0 + 8.0 * help_signal),
            )

        repeated_stall = any(v >= 3 for v in self.inspect_stall_counts.values())
        if repeated_stall:
            self._activate_support_goal("unblock_inspection", "repeated_inspection_stall", sim_state=sim_state, priority=0.75, source="derived_from_rule")
        if epistemic.get("refresh_pressure", 0.0) >= 0.42:
            refresh_priority = min(0.9, 0.64 + (0.22 * float(epistemic.get("refresh_pressure", 0.0))))
            self._activate_support_goal(
                "refresh_assumptions",
                "epistemic_grounding_stale_or_low_confidence",
                sim_state=sim_state,
                priority=refresh_priority,
                source="derived_from_rule",
            )

        for goal in self.goal_registry.values():
            if goal.goal_level != "support" or goal.status not in {"active", "candidate", "queued"}:
                continue
            executable, reason = self._support_goal_executable(goal, sim_state, environment)
            if executable:
                self.support_goal_nonexec_counts[goal.goal_id] = 0
                continue
            recurrence_key = f"{goal.goal_id}:{reason}"
            nonexec_count = int(self.support_goal_nonexec_counts.get(recurrence_key, 0) or 0) + 1
            self.support_goal_nonexec_counts[recurrence_key] = nonexec_count
            self.support_goal_nonexec_counts[goal.goal_id] = int(self.support_goal_nonexec_counts.get(goal.goal_id, 0) or 0) + 1
            demotion_threshold = 2 if str(goal.label or "").strip().lower() == "integrate_new_derivation" else 3
            next_status = "inactive" if nonexec_count >= demotion_threshold else "candidate"
            if goal.status != next_status:
                goal.status = next_status
                goal.last_transition_reason = "support_goal_demoted_non_executable"
                self._log_goal_transition(
                    sim_state,
                    goal,
                    "support_goal_demoted_non_executable",
                    extra={"nonexec_count": nonexec_count, "nonexec_reason": reason},
                )
            self._emit_event(
                sim_state,
                "support_goal_suppressed",
                {"goal_id": goal.goal_id, "label": goal.label, "reason": reason, "nonexec_count": nonexec_count, "recurrence_key": recurrence_key},
            )
            self._register_no_progress(
                sim_state,
                kind="support_goal_non_executable",
                detail={"goal_id": goal.goal_id, "reason": reason, "nonexec_count": nonexec_count},
            )
            if (
                nonexec_count >= 3
                and self.project_closure_state.get("active")
                and str(goal.label or "").strip().lower() in {
                    "acquire_missing_dik",
                    "consult_artifact",
                    "refresh_assumptions",
                    "validate_externalization",
                    "repair_detected_mismatch",
                    "assist_teammate",
                }
            ):
                project_id = self.project_closure_state.get("project_id")
                self._queue_project_state_communication_obligation(
                    project_id=project_id,
                    state_event="validation_uncertainty",
                    sim_state=sim_state,
                    detail={"goal_id": goal.goal_id, "reason": reason, "nonexec_count": nonexec_count},
                    priority="high",
                )
                if sim_state is not None and hasattr(sim_state.environment, "construction"):
                    sim_state.environment.construction.record_validation_dialogue_event(
                        project_id,
                        event_type="validation_uncertainty_externalized",
                        actor=self.name,
                        payload={"goal_id": goal.goal_id, "reason": reason, "nonexec_count": nonexec_count},
                        sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                    )
                self._force_recovery_pivot(
                    sim_state,
                    to_action=ExecutableActionType.COMMUNICATE.value,
                    reason=f"support_goal_stagnation_recovery:{goal.goal_id}",
                    ttl_s=5.0,
                )
                self._emit_event(
                    sim_state,
                    "validation_question_stagnation_detected",
                    {"project_id": project_id, "goal_id": goal.goal_id, "nonexec_reason": reason, "nonexec_count": nonexec_count},
                )

        if info_pressure > 0:
            self._emit_event(
                sim_state,
                "grounded_info_goal_preferred",
                {
                    "info_pressure": info_pressure,
                    "critical_source_count": len(critical_needs),
                    "missing_baseline_source_count": len(missing_baseline_sources),
                },
            )

        self._refresh_goal_stack_view()
    def _task_method_status(self, phase_name=None):
        """Task-defined plan methods this agent can pursue, with how well its OWN held DIK supports each (read-only).

        weight 0.0: required information/data missing (no competence, no pursuit); 0.35: information and data held but
        some required rules/knowledge are not (the existing 'low_trust' state); 1.0: everything required is held.
        World truth never contributes; role_scope and phase_scope come from the task package.
        """
        if not self.task_model:
            return []
        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        role = str(self.role or "").lower()
        out = []
        for method in self.task_model.plan_methods.values():
            if not method.enabled:
                continue
            if method.role_scope and role not in method.role_scope:
                continue
            if phase_name is not None and not self._phase_matches(method.phase_scope, phase_name):
                continue
            missing_info = [i for i in method.required_information if i and i not in info_ids]
            missing_data = [d for d in method.required_data if d and d not in data_ids]
            missing_rules = [r for r in method.required_rules if r and r not in knowledge_ids]
            missing_knowledge = [k for k in method.required_knowledge if k and k not in knowledge_ids]
            if missing_info or missing_data:
                weight = 0.0
            elif missing_rules or missing_knowledge:
                weight = 0.35
            else:
                weight = 1.0
            out.append(
                {
                    "method_id": method.method_id,
                    "goal_id": method.goal_id,
                    "role_scope": list(method.role_scope),
                    "weight": weight,
                    "missing": {"information": missing_info, "data": missing_data, "rules": missing_rules, "knowledge": missing_knowledge},
                    "candidate_actions": [s.strip() for raw in method.candidate_steps for s in raw.split(">") if s.strip()],
                    "action_bindings": {k: dict(v) for k, v in method.action_bindings.items()},
                }
            )
        return out

    def _validate_plan_method_grounding(self, response, context):
        notes = []
        status = "accepted"
        method_id = response.plan.plan_method_id
        if not method_id:
            return status, notes
        method = self.task_model.plan_methods.get(method_id) if self.task_model else None
        if method is None or not method.enabled:
            return "rejected_unknown_method", [f"unknown_plan_method:{method_id}"]

        goal_ids = [g.goal_id for g in response.plan.ordered_goals if getattr(g, "goal_id", None)]
        if goal_ids and method.goal_id not in goal_ids:
            notes.append(f"method_goal_mismatch:{method.goal_id}")
            status = "low_trust"

        phase = context.world_snapshot.get("phase_profile", {}).get("name") or context.world_snapshot.get("phase_state", {}).get("name")
        if not self._phase_matches(method.phase_scope, phase):
            notes.append("phase_scope_mismatch")
            status = "low_trust"

        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        missing_rules = [r for r in method.required_rules if r and r not in knowledge_ids]
        missing_knowledge = [k for k in method.required_knowledge if k and k not in knowledge_ids]
        missing_information = [i for i in method.required_information if i and i not in info_ids]
        missing_data = [d for d in method.required_data if d and d not in data_ids]
        if missing_rules or missing_knowledge or missing_information or missing_data:
            status = "low_trust"
            if missing_rules:
                notes.append(f"missing_rules:{'|'.join(missing_rules[:4])}")
            if missing_knowledge:
                notes.append(f"missing_knowledge:{'|'.join(missing_knowledge[:4])}")
            if missing_information:
                notes.append(f"missing_information:{'|'.join(missing_information[:4])}")
            if missing_data:
                notes.append(f"missing_data:{'|'.join(missing_data[:4])}")

        legal_actions = {a.get("action_type") for a in context.action_affordances}
        illegal_steps = [s.action_type.value for s in response.plan.ordered_actions if s.action_type.value not in legal_actions]
        if illegal_steps:
            status = "low_trust"
            notes.append(f"illegal_plan_steps:{'|'.join(illegal_steps[:4])}")

        if method.required_data and not (set(method.required_data) & set(data_ids)):
            notes.append("required_data_not_grounded")
            status = "low_trust"

        artifact_types = {
            str((a.metadata or {}).get("type", "")).strip().lower()
            for a in getattr(getattr(context, "task_artifact_state", None), "artifacts", [])
        }
        if "consult_team_artifact" in {s.action_type.value for s in response.plan.ordered_actions} and not artifact_types:
            notes.append("consult_without_available_artifact")
            status = "low_trust"
        return status, notes

    def _validate_and_ground_response_plan(self, response, context, request_packet):
        if not self.task_model:
            return response
        method_status, notes = self._validate_plan_method_grounding(response, context)
        if method_status == "rejected_unknown_method":
            fallback_method = None
            for m in self.task_model.plan_methods.values():
                if not m.enabled:
                    continue
                if response.plan.ordered_goals and m.goal_id == response.plan.ordered_goals[0].goal_id:
                    fallback_method = m.method_id
                    break
            replacement = response.plan.ordered_actions[0] if response.plan.ordered_actions else None
            action = replacement.action_type.value if replacement else "wait"
            response = AgentBrainResponse.from_dict(
                {
                    "response_id": f"planmethod-fallback-{request_packet.request_id}",
                    "agent_id": self.agent_id,
                    "plan": {
                        "plan_id": response.plan.plan_id,
                        "plan_horizon": max(1, response.plan.plan_horizon),
                        "ordered_goals": [g.__dict__ for g in response.plan.ordered_goals],
                        "ordered_actions": [{"step_index": 0, "action_type": action, "expected_purpose": "fallback after unknown method"}],
                        "next_action": {"step_index": 0, "action_type": action, "expected_purpose": "fallback after unknown method"},
                        "plan_method_id": fallback_method,
                        "confidence": min(0.5, float(response.plan.confidence)),
                        "notes": list(response.plan.notes) + ["unknown_method_fallback"],
                    },
                    "explanation": response.explanation,
                }
            )
            method_status = "mapped_fallback"
            notes = notes + ["plan_method_mapped_to_fallback"]
        setattr(response.plan, "_method_status", method_status)
        setattr(response.plan, "_method_notes", notes)
        return response

    def _make_planner_trace_id(self, request_id):
        return f"trace-{request_id}"

    def _exception_payload(self, exc):
        if exc is None:
            return None
        return {"type": type(exc).__name__, "message": str(exc), "repr": repr(exc)}

    def _append_planner_trace(self, sim_state, payload):
        if sim_state is None or not hasattr(sim_state, "logger"):
            return
        sim_state.logger.append_planner_trace(payload)

    def _build_brain_request(self, sim_state, context, request_explanation, trigger_reason, request_id=None):
        phase = context.world_snapshot.get("phase_profile", {}).get("name", context.world_snapshot.get("phase_state", {}).get("name", "default"))
        observations = [str(e) for e in context.history_bands.get("near_preceding_events", [])[-4:]]
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {}
        bootstrap_summary = None
        accepted = self.dik_integration_state.get("accepted_updates", {}) if isinstance(self.dik_integration_state, dict) else {}
        accepted_information = [item.get("candidate_id") for item in accepted.get("information", []) if isinstance(item, dict)]
        accepted_knowledge = [item.get("candidate_id") for item in accepted.get("knowledge", []) if isinstance(item, dict)]
        accepted_rules = [item.get("candidate_id") for item in accepted.get("rules", []) if isinstance(item, dict)]
        control_snapshot = self.get_control_state_snapshot()
        compact_control_snapshot = {
            "mode": control_snapshot.get("mode"),
            "previous_mode": control_snapshot.get("previous_mode"),
            "mode_dwell_steps": control_snapshot.get("mode_dwell_steps"),
            "last_transition_reason": control_snapshot.get("last_transition_reason"),
            "recovery_active": bool(control_snapshot.get("recovery_active")),
            "top_features": dict(control_snapshot.get("top_features") or {}),
            "policy_snapshot": dict(control_snapshot.get("policy_snapshot") or {}),
            "method_state": dict(control_snapshot.get("method_state") or {}),
        }
        afforded_actions = list(context.action_affordances)
        afforded_ids = [str(a.get("action_type")) for a in afforded_actions if isinstance(a, dict) and a.get("action_type")]
        expected_ids = planner_expected_action_ids()
        missing_expected = sorted(expected_ids - set(afforded_ids))
        family_counts = {}
        for action_id in afforded_ids:
            family_counts[action_id] = int(family_counts.get(action_id, 0) or 0) + 1
        offered = [
            [a.get("action_type"), a.get("target_id"), bool(a.get("reachable", True)), round(float(a.get("utility", 0.0) or 0.0), 2)]
            for a in afforded_actions
            if isinstance(a, dict)
        ]
        offered_args = [
            [a.get("action_type"), a.get("target_id"), dict(a.get("action_args"))]
            for a in afforded_actions
            if isinstance(a, dict) and a.get("action_args")
        ]
        signature = hashlib.sha1(json.dumps([sorted(offered, key=str), sorted(offered_args, key=str)], default=str).encode("utf-8")).hexdigest()[:10]
        self.last_affordance_signature = signature
        if signature != getattr(self, "_emitted_affordance_signature", None):
            self._emitted_affordance_signature = signature
            self._emit_event(
                sim_state,
                "action_affordances_generated",
                {
                    "affordance_signature": signature,
                    "affordance_count": len(afforded_actions),
                    "unique_action_types": sorted(set(afforded_ids)),
                    "action_type_counts": family_counts,
                    "missing_expected_actions": missing_expected,
                    "offered": offered,
                    "offered_args": offered_args,
                },
            )
            for action_id in missing_expected[:6]:
                self._emit_event(
                    sim_state,
                    "action_affordance_absent_reason",
                    {"action_type": action_id, "reason": "not_in_context_action_affordances", "affordance_signature": signature},
                )
        request = AgentBrainRequest(
            request_id=request_id or f"{self.agent_id}-{uuid.uuid4().hex[:8]}",
            tick=self.sim_step_count,
            sim_time=float(sim_state.time),
            agent_id=self.agent_id,
            display_name=self.display_name,
            agent_label=self.agent_label,
            task_id=getattr(getattr(sim_state, "task_model", None), "task_id", "unknown"),
            phase=str(phase),
            local_context_summary=f"trigger={trigger_reason};build={context.individual_cognitive_state.get('build_readiness',{}).get('status')};accepted_dik={len(accepted_information)+len(accepted_knowledge)+len(accepted_rules)}",
            local_observations=observations,
            working_memory_summary={
                "data": list(context.individual_cognitive_state.get("data_summary", [])[:8]),
                "information": list(context.individual_cognitive_state.get("information_summary", [])[:8]),
                "knowledge": list(context.individual_cognitive_state.get("knowledge_summary", [])[:8]),
                "known_gaps": list(context.individual_cognitive_state.get("known_gaps", [])[:8]),
                "accepted_llm_information_updates": accepted_information[:8],
                "accepted_llm_knowledge_updates": accepted_knowledge[:8],
                "accepted_llm_rule_supports": accepted_rules[:8],
            },
            inbox_summary=list(context.team_state.get("recent_communications", [])[-4:]),
            current_goal_stack=list(context.individual_cognitive_state.get("goal_stack", [])),
            current_plan_summary=dict(context.individual_cognitive_state.get("active_plan", {})),
            allowed_actions=list(context.action_affordances),
            planning_horizon_config={"max_steps": self.brain_config.get("plan_horizon", 3)},
            request_explanation=request_explanation,
            explanation_style=self.brain_config.get("explanation_style"),
            task_context=dict(context.static_task_context),
            rule_context=list(context.individual_cognitive_state.get("knowledge_summary", [])[:8]),
            derivation_context=[str(e) for e in self.derivation_events[-5:]],
            artifact_context=list(context.team_state.get("externalized_artifacts", []))[:4],
            bootstrap_summary=bootstrap_summary,
            control_mode=str(control_snapshot.get("mode") or "BOOTSTRAP"),
            previous_control_mode=control_snapshot.get("previous_mode"),
            mode_dwell_steps=int(control_snapshot.get("mode_dwell_steps", 0) or 0),
            last_transition_reason=str(control_snapshot.get("last_transition_reason") or "none"),
            control_state_snapshot=compact_control_snapshot,
            recent_action_outcomes=[dict(o) for o in list(context.individual_cognitive_state.get("recent_action_outcomes", []) or [])[-6:]],
        )
        # The canonical, controller-neutral view (whitelisted legitimate state only): identical in shape for every controller.
        from modules.controller_context import assert_canonical_context_clean, build_canonical_context

        request.task_context["canonical_context"] = assert_canonical_context_clean(
            build_canonical_context(context, agent_id=self.agent_id, role=self.role, controller_type=self.controller_type_id())
        )
        return request

    def _is_productive_action(self, action_type):
        return action_type in {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE.value,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT.value,
            ExecutableActionType.REQUEST_ASSISTANCE.value,
            ExecutableActionType.COMMUNICATE.value,
            ExecutableActionType.EXTERNALIZE_PLAN.value,
            ExecutableActionType.EXTERNALIZE_KNOWLEDGE.value,
            ExecutableActionType.TRANSPORT_RESOURCES.value,
            ExecutableActionType.START_CONSTRUCTION.value,
            ExecutableActionType.CONTINUE_CONSTRUCTION.value,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION.value,
            ExecutableActionType.VALIDATE_CONSTRUCTION.value,
        }

    def _pilot_adapter_for_runtime(self, sim_state, runtime=None):
        """Return this agent's PilotAdapter (from its brain runtime).

        The simulation-wide ``sim_state.pilot_adapter`` is used only when the
        runtime carries no adapter (legacy/test shims).
        """
        if runtime is None and hasattr(sim_state, "get_agent_brain_runtime"):
            runtime = sim_state.get_agent_brain_runtime(self)
        adapter = runtime.get("adapter") if isinstance(runtime, dict) else None
        if adapter is None:
            adapter = getattr(sim_state, "pilot_adapter", None)
        return adapter

    def _ground_validate_and_decide(self, response, context, request_packet, sim_state, runtime):
        """Canonical Pilot-response contract: ground, validate, repair, convert to BrainDecision.

        Shared by the asynchronous planner path and the synchronous Procedural Baseline path so
        every Pilot response goes through the same validation before translation/ActionGate.
        """
        response = self._validate_and_ground_response_plan(response, context, request_packet)
        plan_obj = getattr(response, "plan", None)
        grounding_status = getattr(plan_obj, "_method_status", None) if plan_obj else None
        grounding_notes = list(getattr(plan_obj, "_method_notes", [])) if plan_obj else []
        legal_action_ids = [a["action_type"] for a in context.action_affordances]
        errors = validate_agent_brain_response(response, legal_action_ids)
        schema_validation_errors = list(errors)
        repaired = False
        if errors:
            repaired = True
            fallback_decision = None
            adapter = self._pilot_adapter_for_runtime(sim_state, runtime)
            if adapter is not None and hasattr(adapter, "choose_fallback_action"):
                fallback_decision = adapter.choose_fallback_action(agent=self, context_packet=request_packet, reason="response_plan_invalid", sim_state=sim_state)
            if fallback_decision is None:
                fallback_decision = BrainDecision(selected_action=ExecutableActionType.WAIT, reason_summary="Fallback due to decision validation failure.", confidence=1.0)
            fallback_step_dict = {"step_index": 0, "action_type": fallback_decision.selected_action.value, "target_id": fallback_decision.target_id, "target_zone": fallback_decision.target_zone, "expected_purpose": fallback_decision.reason_summary, "action_args": decision_action_args(fallback_decision)}
            response = AgentBrainResponse.from_dict(
                {
                    "response_id": f"fallback-{request_packet.request_id}",
                    "agent_id": self.agent_id,
                    "plan": {
                        "plan_id": f"fallback-plan-{request_packet.request_id}",
                        "plan_horizon": 1,
                        "ordered_goals": [{"goal_id": "safety", "description": "maintain legal progress", "priority": 1.0, "status": "active"}],
                        "ordered_actions": [fallback_step_dict],
                        "next_action": fallback_step_dict,
                        "confidence": 1.0,
                    },
                    "explanation": None,
                }
            )

        decision = response.plan.next_action.to_brain_decision(
            confidence=max(0.0, min(1.0, float(response.plan.confidence))),
            plan_method_id=response.plan.plan_method_id,
            next_steps=[step.expected_purpose for step in response.plan.ordered_actions[:3] if step.expected_purpose],
        )
        if decision.selected_action in {ExecutableActionType.INSPECT_INFORMATION_SOURCE, ExecutableActionType.CONSULT_TEAM_ARTIFACT, ExecutableActionType.REQUEST_ASSISTANCE} and not decision.target_id:
            match = next((a for a in context.action_affordances if a.get("action_type") == decision.selected_action.value), None)
            if match:
                decision.target_id = match.get("target_id")
                decision.target_zone = match.get("target_zone")

        if decision.selected_action == ExecutableActionType.TRANSPORT_RESOURCES and not any(str(a).startswith("duration_s=") for a in (decision.assumptions or [])):
            # Bind the decision to the duration of the affordance it was offered under.
            offered = [a for a in context.action_affordances if a.get("action_type") == decision.selected_action.value]
            bound = next((a for a in offered if decision.target_id and a.get("target_id") == decision.target_id), offered[0] if offered else {})
            decision.assumptions = list(decision.assumptions or []) + [f"duration_s={bound.get('duration_s', 30)}"]
        return {
            "response": response,
            "decision": decision,
            "schema_validation_errors": schema_validation_errors,
            "repaired": repaired,
            "grounding_status": grounding_status,
            "grounding_notes": grounding_notes,
            "legal_action_ids": legal_action_ids,
        }

    def _baseline_pilot_observation(self, context):
        """Observation fields the Procedural Baseline Pilot consumed from BrainContextPacket.

        Carried in AgentBrainRequest.task_context so the baseline is driven by the canonical
        request. This is baseline-reference-pilot parity only; scoping what other pilots see
        is a separate concern.
        """
        cognitive = context.individual_cognitive_state
        team_state = context.team_state
        return {
            "role": self.role,
            "control_state": dict(cognitive.get("control_state") or {}),
            "build_readiness": dict(cognitive.get("build_readiness", {})),
            "built_state": list(context.world_snapshot.get("built_state", [])),
            "capacity_unlock": context.world_snapshot.get("capacity_unlock"),
            "site_capacity": list(context.world_snapshot.get("site_capacity_summary", []) or []),
            "brick_source_available": context.world_snapshot.get("brick_source_available"),
            "epistemic_sufficiency": dict(cognitive.get("epistemic_sufficiency", {})),
            "team_shared_knowledge": dict(team_state.get("team_shared_knowledge", {})),
            "externalized_artifacts": list(team_state.get("externalized_artifacts", [])),
            "teammate_help_signals": dict(team_state.get("teammate_help_signals", {})),
            "tom_summary_size": len(team_state.get("tom_summary", {}) or {}),
            "loop_counters": dict(cognitive.get("loop_counters", {})),
            "progress_state": dict(cognitive.get("progress_state", {})),
            "seconds_since_dik_change": cognitive.get("seconds_since_dik_change"),
            "mismatch_signals": list(context.history_bands.get("semantic_plan_evolution", {}).get("unresolved_contradictions", [])),
            "inspect_state": dict(cognitive.get("inspect_state", {})),
            "mechanism_profile": dict(cognitive.get("mechanism_profile", cognitive.get("traits", {})) or {}),
            # Keeps the baseline policy's random stream identical to the legacy decide() path.
            "policy_seed_key": "ctx" if self.run_seed is None else f"ctx:{self.run_seed}:{self.agent_id}",
        }

    def controller_type_id(self):
        """Which controller drives this agent: its explicit ControllerSpec type, else the procedural baseline or the legacy backend it resolves to."""
        spec = getattr(self, "controller_spec", None)
        if spec is not None:
            return spec.controller_type
        backend = str((getattr(self, "brain_config", {}) or {}).get("backend", "rule_brain"))
        from modules.brain_provider import resolve_pilot_id

        return "procedural_baseline" if resolve_pilot_id(backend) == "procedural_baseline" else f"legacy_backend:{backend}"

    def _build_sync_pilot_request(self, sim_state, context, trigger_reason):
        """Canonical AgentBrainRequest for a synchronous (non-LLM) Pilot decision."""
        request = self._build_brain_request(
            sim_state, context, False, trigger_reason,
            request_id=f"{self.agent_id}-sync-{self.sim_step_count}-{uuid.uuid5(uuid.NAMESPACE_OID, f'{self.agent_id}:{self.sim_step_count}:{trigger_reason}').hex[:6]}",
        )
        observation = self._baseline_pilot_observation(context)
        request.task_context.update(observation)
        control_state = observation["control_state"]
        policy_snapshot = dict(control_state.get("last_policy_snapshot", {}) or {})
        request.control_mode = str(control_state.get("mode") or "BOOTSTRAP")
        request.previous_control_mode = control_state.get("previous_mode")
        request.mode_dwell_steps = int(control_state.get("mode_dwell_steps", 0) or 0)
        request.last_transition_reason = str(control_state.get("last_transition_reason") or "none")
        request.control_state_snapshot = {
            "mode": request.control_mode,
            "previous_mode": request.previous_control_mode,
            "mode_dwell_steps": request.mode_dwell_steps,
            "last_transition_reason": request.last_transition_reason,
            "recovery_active": bool(control_state.get("recovery_active")),
            "top_features": dict(policy_snapshot.get("top_features", {}) or control_state.get("last_transition_features", {}) or {}),
            "policy_snapshot": policy_snapshot,
            "method_state": dict(control_state.get("method_state", {}) or {}),
            "inspect_state": dict(observation["inspect_state"]),
        }
        return request

    def _emit_support_reasoning_events(self, sim_state, context, decision):
        """Observability only: which support deficits this agent can recognise, and Pilot actions that address one."""
        try:
            subgoals = list(((context.individual_cognitive_state or {}).get("support_reasoning") or {}).get("subgoals") or [])
        except AttributeError:
            return
        signature = tuple(sorted((s["subgoal_id"], bool(s["means_known"])) for s in subgoals))
        if signature != getattr(self, "_support_subgoal_signature", ()):
            self._support_subgoal_signature = signature
            if subgoals:
                self._emit_event(
                    sim_state,
                    "support_deficit_recognized",
                    {
                        "agent": self.name,
                        "subgoals": [
                            {"subgoal_id": s["subgoal_id"], "support": s["support"], "consumer_type": s["consumer_type"], "means_known": bool(s["means_known"]), "requirement_basis": list(s["requirement_basis"]), "means_basis": list(s["means_basis"])}
                            for s in subgoals
                        ],
                    },
                )
        args = decision_action_args(decision)
        for aff in list(getattr(context, "action_affordances", []) or []):
            if (
                aff.get("serves_task_methods")
                and aff.get("action_type") == decision.selected_action.value
                and str(aff.get("target_id") or "") == str(decision.target_id or "")
                and dict(aff.get("action_args") or {}) == dict(args or {})
            ):
                self._emit_event(
                    sim_state,
                    "task_method_action_selected",
                    {"agent": self.name, "action": decision.selected_action.value, "action_args": dict(args or {}), "method_ids": [m["method_id"] for m in aff["serves_task_methods"]], "goal_ids": [m.get("goal_id") for m in aff["serves_task_methods"]]},
                )
            if (
                aff.get("addresses_support_subgoals")
                and aff.get("action_type") == decision.selected_action.value
                and str(aff.get("target_id") or "") == str(decision.target_id or "")
                and dict(aff.get("action_args") or {}) == dict(args or {})
            ):
                self._emit_event(
                    sim_state,
                    "support_subgoal_action_selected",
                    {"agent": self.name, "action": decision.selected_action.value, "target_id": decision.target_id, "action_args": dict(args or {}), "subgoal_ids": list(aff["addresses_support_subgoals"])},
                )
                break

    def _select_decision_through_pilot_adapter(self, sim_state, context, trigger_reason, runtime=None, *, allow_defer=False):
        """Synchronous Pilot selection through this agent's PilotAdapter.

        Used for the Procedural Baseline (synchronous, no async planner machinery). The request
        and response go through the same grounding/validation as every other Pilot, and the
        Pilot's returned controller state is persisted into the context control state.
        """
        if runtime is None:
            runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"provider": sim_state.brain_provider}
        adapter = self._pilot_adapter_for_runtime(sim_state, runtime)
        if adapter is None:
            from modules.procedural_baseline_pilot import ProceduralBaselinePilotAdapter

            adapter = ProceduralBaselinePilotAdapter(provider=runtime.get("provider"))
        canonical_only = bool(getattr(adapter, "consumes_canonical_context_only", False))
        if canonical_only:
            # A generative Pilot gets the canonical context only: none of the baseline-parity observation fields are attached.
            request = self._build_brain_request(
                sim_state, context, False, trigger_reason,
                request_id=f"{self.agent_id}-sync-{self.sim_step_count}-{uuid.uuid5(uuid.NAMESPACE_OID, f'{self.agent_id}:{self.sim_step_count}:{trigger_reason}').hex[:6]}",
            )
            self._last_controller_request_id = request.request_id
            if allow_defer and getattr(sim_state, "async_inference", False):
                self._submit_inference_job(sim_state, adapter, request, context, runtime, trigger_reason)
                return None  # the decision is taken when the worker's result is consumed (see _run_llm_pilot_controller)
            try:
                response = adapter.choose_action(request)
            finally:
                self._record_controller_decision_trace(sim_state, adapter, request)
        else:
            request = self._build_sync_pilot_request(sim_state, context, trigger_reason)
            response = adapter.choose_action(request)
        return self._finalize_pilot_selection(sim_state, context, runtime, adapter, request, response)

    def _record_controller_decision_trace(self, sim_state, adapter, request):
        trace = getattr(adapter, "last_trace", None)
        if trace is not None and trace.get("request_id") == request.request_id and not trace.get("_recorded"):
            trace["_recorded"] = True
            sim_state.record_controller_trace({k: v for k, v in trace.items() if k != "_recorded"} | {"controller_type": self.controller_type_id()})
            self._emit_event(sim_state, "controller_decision", {
                "controller_type": self.controller_type_id(), "model": trace.get("model"), "request_id": trace.get("request_id"), "prompt_hash": trace.get("prompt_hash"),
                "validation_outcome": trace.get("validation_outcome"), "retry_count": trace.get("retry_count"), "parsed_affordance_id": trace.get("parsed_affordance_id"),
                "parsed_action": trace.get("parsed_action"), "wall_clock_inference_s": round(float(trace.get("wall_clock_inference_s") or 0.0), 3),
                "queue_wait_s": trace.get("queue_wait_s"), "queue_depth_at_enqueue": trace.get("queue_depth_at_enqueue"),
                "resource_wait_s": trace.get("resource_wait_s"), "resource_timeout_retries": trace.get("resource_timeout_retries"), "failure_class": trace.get("failure_class"),
                "estimated_prompt_tokens": (trace.get("budget") or {}).get("estimated_prompt_tokens"), "omitted_item_counts": (trace.get("budget") or {}).get("omitted_item_counts"),
                "tier1_over_budget": (trace.get("budget") or {}).get("tier1_over_budget"),
                "token_metadata": ((trace.get("attempts") or [{}])[-1] or {}).get("token_metadata")})

    def _submit_inference_job(self, sim_state, adapter, request, context, runtime, trigger_reason):
        """Hand the model call to a worker thread. The worker touches ONLY the adapter and a private copy of the request; it never reads or writes
        simulator state, and the simulation does not advance while any job is pending (SimulationState.update barrier), so nothing is shared."""
        import copy
        import time as _time

        request.task_context = copy.deepcopy(request.task_context)
        adapter.runtime_status = "queued"  # becomes "thinking" only when the governor actually starts this call

        def work():
            adapter.runtime_status = "thinking"
            try:
                reply = adapter.choose_action(request)
            except BaseException:
                adapter.runtime_status = "error"
                raise
            adapter.runtime_status = "ready"
            return reply

        self._llm_job = {"future": sim_state.inference_governor().submit(work, label=self.role), "adapter": adapter, "request": request, "context": context, "runtime": runtime,
                         "trigger_reason": trigger_reason, "submitted_wall": _time.perf_counter(), "submitted_sim_time": float(sim_state.time)}

    def _complete_inference_job(self, sim_state):
        """Main-thread consumption of a finished job: same trace recording, grounding, gate and translation as the synchronous path."""
        job, self._llm_job = self._llm_job, None
        adapter, request = job["adapter"], job["request"]
        gov = job["future"]
        trace = getattr(adapter, "last_trace", None)
        if trace is not None and trace.get("request_id") == request.request_id:
            # Wall-clock governor timing, kept apart from simulated time and from the model's own latency.
            trace["queue_wait_s"] = round(float(gov.queue_wait_s or 0.0), 3)
            trace["governor_inference_s"] = round(float(gov.inference_s or 0.0), 3)
            trace["queue_depth_at_enqueue"] = gov.queue_depth_at_enqueue
        try:
            response = job["future"].result()
        finally:
            self._record_controller_decision_trace(sim_state, adapter, request)
        return self._finalize_pilot_selection(sim_state, job["context"], job["runtime"], adapter, request, response)

    def _finalize_pilot_selection(self, sim_state, context, runtime, adapter, request, response):
        grounded = self._ground_validate_and_decide(response, context, request, sim_state, runtime)
        response = grounded["response"]
        decision = grounded["decision"]
        legacy_errors = validate_brain_decision(decision, [ExecutableActionType(a) for a in grounded["legal_action_ids"]])
        if legacy_errors:
            self._emit_event(sim_state, "pilot_decision_rejected_schema_invalid", {"pilot_id": getattr(adapter, "pilot_id", None), "errors": list(legacy_errors)[:3], "selected_action": decision.selected_action.value})
            decision = BrainDecision(selected_action=ExecutableActionType.WAIT, reason_summary="Fallback due to decision validation failure.", confidence=1.0)
        if response.controller_state:
            context.individual_cognitive_state["control_state"] = dict(response.controller_state)
        self._pilot_decision_anchor = decision  # a fresh Pilot decision (e.g. a re-query) is Pilot-authored
        self._last_pilot_affordances = list(context.action_affordances or [])  # the agent's own legal view, reused for plan grounding (no extra build)
        self._note_plan_assignment_selection(sim_state, decision, context)
        self._track_pilot_selection(sim_state, decision)
        self._emit_support_reasoning_events(sim_state, context, decision)
        self._emit_event(
            sim_state,
            "pilot_selection_via_adapter",
            {
                "pilot_id": getattr(adapter, "pilot_id", None),
                "controller_type": self.controller_type_id(),
                "controller_agent_id": self.agent_id,
                "request_id": request.request_id,
                "response_id": response.response_id,
                "affordance_signature": getattr(self, "last_affordance_signature", None),
                "selected_action": decision.selected_action.value,
                "target_id": decision.target_id,
                "action_args": decision_action_args(decision),
                "schema_errors": list(grounded["schema_validation_errors"])[:3],
                "repaired": bool(grounded["repaired"]),
                "grounding_status": grounded["grounding_status"],
            },
        )
        return decision

    def _execute_planner_request_sync(self, sim_state, trigger_reason, request_packet, request_explanation, request_started_at, request_sim_time, request_wallclock_time, trace_id, blocking_sim_barrier=False):
        context = sim_state.brain_context_builder.build(sim_state, self)
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"provider": sim_state.brain_provider, "config": sim_state.brain_backend_config, "configured_backend": getattr(sim_state, "configured_brain_backend", sim_state.brain_backend_config.backend), "effective_backend": getattr(sim_state, "effective_brain_backend", sim_state.brain_backend_config.backend)}
        provider = runtime["provider"]
        provider_cfg = runtime["config"]
        provider_name = provider.__class__.__name__
        configured_backend = runtime.get("configured_backend", getattr(sim_state, "configured_brain_backend", sim_state.brain_backend_config.backend))
        effective_backend = runtime.get("effective_backend", configured_backend)

        response = None
        provider_trace = None
        schema_validation_errors = []
        legacy_validation_errors = []
        validation_repaired = False
        grounding_status = None
        grounding_notes = []
        runtime_disposition = None
        adapter = self._pilot_adapter_for_runtime(sim_state, runtime)
        provider_decide = getattr(provider, "decide", None)
        if adapter is not None and hasattr(adapter, "choose_action"):
            response = adapter.choose_action(request_packet)
        elif callable(provider_decide) and provider.__class__.__name__ == "RuleBrain":
            legacy_decision = provider_decide(context)
            response = AgentBrainResponse.from_dict(
                {
                    "response_id": f"legacy-{request_packet.request_id}",
                    "agent_id": self.agent_id,
                    "plan": {
                        "plan_id": f"legacy-plan-{request_packet.request_id}",
                        "plan_horizon": 1,
                        "ordered_goals": ([{"goal_id": legacy_decision.goal_update, "description": legacy_decision.goal_update, "priority": 0.8, "status": "active"}] if legacy_decision.goal_update else []),
                        "ordered_actions": [{"step_index": 0, "action_type": legacy_decision.selected_action.value, "target_id": legacy_decision.target_id, "target_zone": legacy_decision.target_zone, "expected_purpose": legacy_decision.reason_summary, "action_args": decision_action_args(legacy_decision)}],
                        "next_action": {"step_index": 0, "action_type": legacy_decision.selected_action.value, "target_id": legacy_decision.target_id, "target_zone": legacy_decision.target_zone, "expected_purpose": legacy_decision.reason_summary},
                        "plan_method_id": legacy_decision.plan_method_id,
                        "confidence": legacy_decision.confidence,
                    },
                    "explanation": legacy_decision.reason_summary if request_explanation else None,
                }
            )
        elif hasattr(provider, "generate_plan"):
            # Compatibility fallback for tests or legacy runtime shims that have
            # not installed sim_state.pilot_adapter. Normal runtime action
            # selection goes through pilot_adapter.choose_action(request_packet).
            response = provider.generate_plan(request_packet)
        if response is None:
            legacy_decision = provider.decide(context)
            response = AgentBrainResponse.from_dict(
                {
                    "response_id": f"legacy-{request_packet.request_id}",
                    "agent_id": self.agent_id,
                    "plan": {
                        "plan_id": f"legacy-plan-{request_packet.request_id}",
                        "plan_horizon": 1,
                        "ordered_goals": [],
                        "ordered_actions": [{"step_index": 0, "action_type": legacy_decision.selected_action.value, "target_id": legacy_decision.target_id, "target_zone": legacy_decision.target_zone, "expected_purpose": legacy_decision.reason_summary, "action_args": decision_action_args(legacy_decision)}],
                        "next_action": {"step_index": 0, "action_type": legacy_decision.selected_action.value, "target_id": legacy_decision.target_id, "target_zone": legacy_decision.target_zone, "expected_purpose": legacy_decision.reason_summary},
                        "plan_method_id": legacy_decision.plan_method_id,
                        "confidence": legacy_decision.confidence,
                    },
                }
            )

        updated_control_state = context.individual_cognitive_state.get("control_state", {})
        if isinstance(updated_control_state, dict) and updated_control_state:
            self.control_state.update(updated_control_state)
            self._sync_method_state_from_control()

        provider_for_trace = getattr(adapter, "provider", provider) if adapter is not None else provider
        provider_trace = getattr(adapter, "last_trace", None) if adapter is not None else None
        if not isinstance(provider_trace, dict):
            provider_trace = getattr(provider_for_trace, "last_trace", None)
        if isinstance(provider_trace, dict):
            runtime_disposition = provider_trace.get("runtime_disposition")
        grounded = self._ground_validate_and_decide(response, context, request_packet, sim_state, runtime)
        response = grounded["response"]
        decision = grounded["decision"]
        grounding_status = grounded["grounding_status"]
        grounding_notes = grounded["grounding_notes"]
        legal_action_ids = grounded["legal_action_ids"]
        schema_validation_errors = grounded["schema_validation_errors"]
        errors = list(schema_validation_errors)
        repaired = grounded["repaired"]
        validation_repaired = repaired
        decision = self._apply_trait_bias_to_decision(decision, context, sim_state, trigger_reason)
        legacy_errors = validate_brain_decision(decision, [ExecutableActionType(a) for a in legal_action_ids])
        legacy_validation_errors = list(legacy_errors)
        status = "repaired" if repaired else "accepted"
        if repaired and runtime_disposition in {None, "accepted_as_is", "accepted_after_unwrap"}:
            runtime_disposition = "accepted_after_repair"
        if legacy_errors:
            status = "rejected"
            runtime_disposition = "rejected_schema_invalid"
            decision = BrainDecision(selected_action=ExecutableActionType.WAIT, reason_summary="Fallback due to decision validation failure.", confidence=1.0)

        latency_s = max(0.0, time.perf_counter() - float(request_wallclock_time))
        provider_outcome = getattr(adapter, "last_outcome", None) if adapter is not None else None
        if not isinstance(provider_outcome, dict):
            provider_outcome = getattr(provider_for_trace, "last_outcome", {})
        if not isinstance(provider_outcome, dict):
            provider_outcome = {}
        provider_trace = provider_trace if isinstance(provider_trace, dict) else {}
        llm_response_received = bool(provider_trace.get("llm_response_received", False))
        llm_response_parsed = bool(provider_trace.get("llm_response_parsed", False))
        llm_response_validated = bool(provider_trace.get("llm_response_validated", False))
        timeout_occurred = bool(provider_trace.get("timeout_occurred", False))
        fallback_used = bool(provider_trace.get("fallback_used", False) or provider_outcome.get("fallback"))
        result_source = provider_trace.get("result_source") or provider_outcome.get("result_source") or configured_backend
        disposition = runtime_disposition or provider_trace.get("runtime_disposition")
        if timeout_occurred and not disposition:
            disposition = "timed_out"
        if fallback_used and not disposition:
            disposition = "fallback_generated"
        if grounding_status in {"rejected_unknown_method"}:
            disposition = "rejected_grounding_failure"
        trace_outcome_category = provider_trace.get("trace_outcome_category") or provider_outcome.get("outcome_category")
        if not trace_outcome_category:
            if timeout_occurred:
                trace_outcome_category = "llm_timeout_with_fallback"
            elif fallback_used and llm_response_received and not llm_response_validated:
                trace_outcome_category = "llm_invalid_with_fallback"
            elif fallback_used and not llm_response_received:
                trace_outcome_category = "llm_error_with_fallback"
            else:
                trace_outcome_category = "llm_success"
        return {
            "request_id": request_packet.request_id,
            "trace_id": trace_id,
            "decision": decision,
            "status": status,
            "response": response,
            "errors": list(errors) + list(legacy_errors),
            "provider_name": provider_name,
            "configured_backend": configured_backend,
            "effective_backend": effective_backend,
            "request_explanation": request_explanation,
            "trigger_reason": trigger_reason,
            "request_started_at": request_started_at,
            "request_sim_time": request_sim_time,
            "request_wallclock_time": request_wallclock_time,
            "latency_s": latency_s,
            "failed": False,
            "timed_out": False,
            "llm_response_received": llm_response_received,
            "llm_response_parsed": llm_response_parsed,
            "llm_response_validated": llm_response_validated,
            "timeout_occurred": timeout_occurred,
            "fallback_used": fallback_used,
            "result_source": result_source,
            "fallback_source": provider_trace.get("fallback_source"),
            "trace_outcome_category": trace_outcome_category,
            "runtime_disposition": disposition,
            "blocking_sim_barrier": bool(blocking_sim_barrier),
            "trace": {
                "trace_id": trace_id,
                "schema_validation_succeeded": not bool(schema_validation_errors),
                "schema_validation_errors": list(schema_validation_errors),
                "legacy_decision_validation_errors": list(legacy_validation_errors),
                "validation_repaired": bool(validation_repaired),
                "grounding_status": grounding_status,
                "grounding_notes": list(grounding_notes),
                "runtime_disposition": disposition,
                "provider_trace": provider_trace or None,
                "normalized_agent_brain_response": {
                    "response_id": response.response_id,
                    "agent_id": response.agent_id,
                    "plan": {
                        "plan_id": response.plan.plan_id,
                        "plan_horizon": response.plan.plan_horizon,
                        "ordered_goals": [g.__dict__ for g in response.plan.ordered_goals],
                        "ordered_actions": [a.__dict__ for a in response.plan.ordered_actions],
                        "next_action": response.plan.next_action.__dict__,
                        "confidence": response.plan.confidence,
                        "plan_method_id": response.plan.plan_method_id,
                        "notes": list(response.plan.notes),
                    },
                    "confidence": response.confidence,
                    "explanation": response.explanation,
                },
            },
        }

    def _submit_planner_request_async(self, sim_state, trigger_reason):
        context = sim_state.brain_context_builder.build(sim_state, self)
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"provider": sim_state.brain_provider, "config": sim_state.brain_backend_config, "configured_backend": getattr(sim_state, "configured_brain_backend", sim_state.brain_backend_config.backend), "effective_backend": getattr(sim_state, "effective_brain_backend", sim_state.brain_backend_config.backend)}
        provider_cfg = runtime["config"]
        configured_backend = runtime.get("configured_backend", getattr(sim_state, "configured_brain_backend", sim_state.brain_backend_config.backend))
        effective_backend = runtime.get("effective_backend", configured_backend)
        blocking_sim_barrier = self.planner_request_blocks_sim_time(sim_state=sim_state, runtime=runtime)
        request_explanation = self._should_request_explanation()
        request_packet = self._build_brain_request(sim_state, context, request_explanation, trigger_reason)
        trace_id = self._make_planner_trace_id(request_packet.request_id)
        self._planner_request_seq += 1
        request_started_at = self.sim_step_count
        request_sim_time = float(sim_state.time)
        request_wallclock_time = time.perf_counter()
        self.planner_state["status"] = "in_flight"
        self.planner_state["request_id"] = request_packet.request_id
        self.planner_state["trace_id"] = trace_id
        self.planner_state["request_tick"] = self.sim_step_count
        self.planner_state["requested_at"] = request_sim_time
        self.planner_state["requested_wallclock_at"] = request_wallclock_time
        self.planner_state["error"] = None
        self.planner_state["trigger_reason"] = trigger_reason
        self.planner_state["request_payload"] = request_packet.to_dict()
        self.planner_state["configured_backend"] = configured_backend
        self.planner_state["effective_backend"] = effective_backend
        self.planner_state["model"] = provider_cfg.local_model
        self.planner_state["blocking_sim_barrier"] = bool(blocking_sim_barrier)
        self.planner_state["barrier_reason"] = "planner_request_in_flight" if blocking_sim_barrier else None
        self.planner_state["last_result"] = None
        self.planner_state["total_started"] += 1
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_request_submitted"):
            sim_state.logger.record_brain_request_submitted(
                {
                    "request_id": request_packet.request_id,
                    "trace_id": trace_id,
                    "request_kind": "planner",
                    "agent_id": self.agent_id,
                    "display_name": self.display_name,
                    "tick": self.sim_step_count,
                    "sim_time": float(sim_state.time),
                    "configured_backend": configured_backend,
                    "effective_backend": effective_backend,
                    "model": provider_cfg.local_model,
                    "trigger_reason": trigger_reason,
                    "request_payload": request_packet.to_dict(),
                    "status": "in_flight",
                    "blocking_sim_barrier": bool(blocking_sim_barrier),
                }
            )
        self._emit_event(sim_state, "planner_request_started_async", {"request_id": request_packet.request_id, "trace_id": trace_id, "trigger_reason": trigger_reason, "backend": configured_backend, "effective_backend": effective_backend, "timeout": self.planner_cadence.planner_timeout_seconds, "model": provider_cfg.local_model, "queue_depth": 1, "high_latency_local_llm_mode": bool(self.planner_cadence.high_latency_local_llm_mode), "blocking_sim_barrier": bool(blocking_sim_barrier)})
        self._emit_event(sim_state, "planner_request_queue_depth", {"request_id": request_packet.request_id, "trace_id": trace_id, "queue_depth": 1, "backend": configured_backend})

        with self._planner_future_lock:
            self._planner_future = sim_state.planner_executor.submit(
                self._execute_planner_request_sync,
                sim_state,
                trigger_reason,
                request_packet,
                request_explanation,
                request_started_at,
                request_sim_time,
                request_wallclock_time,
                trace_id,
                bool(blocking_sim_barrier),
            )

    def _build_dik_integration_request(self, sim_state, trigger_reason):
        candidate_information_ids = []
        candidate_knowledge_ids = []
        candidate_rule_ids = []
        candidate_information_grounding = {}
        candidate_knowledge_grounding = {}
        candidate_rule_grounding = {}
        if self.task_model is not None:
            derivations_by_output = {}
            for derivation in getattr(self.task_model, "derivations", {}).values():
                if not getattr(derivation, "enabled", True):
                    continue
                derivations_by_output.setdefault(str(derivation.output_element_id), []).append(
                    {
                        "derivation_id": str(derivation.derivation_id),
                        "required_inputs": [str(x) for x in derivation.required_inputs],
                        "optional_inputs": [str(x) for x in derivation.optional_inputs],
                        "min_required_count": int(derivation.min_required_count or 0),
                        "derivation_kind": str(derivation.derivation_kind),
                    }
                )
            for element_id, element in getattr(self.task_model, "dik_elements", {}).items():
                if not getattr(element, "enabled", True):
                    continue
                if element.element_type == "information":
                    candidate_information_ids.append(element_id)
                    candidate_information_grounding[element_id] = list(derivations_by_output.get(element_id, []))
                elif element.element_type == "knowledge":
                    candidate_knowledge_ids.append(element_id)
                    candidate_knowledge_grounding[element_id] = list(derivations_by_output.get(element_id, []))
            for rid, rule in getattr(self.task_model, "rules", {}).items():
                if not getattr(rule, "enabled", True):
                    continue
                candidate_rule_ids.append(rid)
                required_info = [str(x) for x in getattr(rule, "required_information", [])]
                required_knowledge = [str(x) for x in getattr(rule, "required_knowledge", [])]
                candidate_rule_grounding[rid] = {
                    "required_information_ids": required_info,
                    "required_knowledge_ids": required_knowledge,
                    "required_evidence_ids": sorted(set(required_info) | set(required_knowledge)),
                }
        return AgentDIKIntegrationRequest(
            request_id=f"dik-{self.agent_id}-{uuid.uuid4().hex[:8]}",
            tick=self.sim_step_count,
            sim_time=float(sim_state.time),
            agent_id=self.agent_id,
            display_name=self.display_name,
            phase=(sim_state.environment.get_current_phase() or {}).get("name", "default"),
            trigger_reason=str(trigger_reason or "epistemic_change"),
            held_data_ids=[getattr(item, "id", str(item)) for item in list(self.mental_model["data"])],
            held_information_ids=[getattr(item, "id", str(item)) for item in list(self.mental_model["information"])],
            held_knowledge_ids=[str(rule) for rule in list(self.mental_model["knowledge"].rules)],
            recent_new_item_ids=[str(x) for x in self.derivation_events[-10:]],
            recent_communication_ids=[str(x.get("id") or x.get("content") or x) for x in self.communication_log[-8:]],
            recent_artifact_ids=[str(k) for k in list(getattr(sim_state.team_knowledge_manager, "artifacts", {}).keys())[-8:]],
            unresolved_gaps=[str(x) for x in list(self.known_gaps)[:8]],
            contradiction_signals=[e for e in self.activity_log[-10:] if "contradiction" in str(e).lower() or "mismatch" in str(e).lower()],
            candidate_information_ids=candidate_information_ids,
            candidate_knowledge_ids=candidate_knowledge_ids,
            candidate_rule_ids=candidate_rule_ids,
            candidate_information_grounding=candidate_information_grounding,
            candidate_knowledge_grounding=candidate_knowledge_grounding,
            candidate_rule_grounding=candidate_rule_grounding,
            max_candidates_per_type=8,
        )

    def _execute_dik_integration_request_sync(self, sim_state, trigger_reason, request_packet, trace_id):
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"provider": sim_state.brain_provider}
        provider = runtime["provider"]
        response = provider.generate_dik_integration(request_packet)
        return {
            "request_id": request_packet.request_id,
            "trace_id": trace_id,
            "trigger_reason": trigger_reason,
            "response": response,
        }

    def _accept_dik_integration_candidates(self, sim_state, request_packet, response):
        held_ids = {getattr(item, "id", str(item)) for item in self.mental_model["data"]}
        held_ids |= {getattr(item, "id", str(item)) for item in self.mental_model["information"]}
        held_ids |= {str(rule) for rule in self.mental_model["knowledge"].rules}
        valid_information = set(request_packet.candidate_information_ids)
        valid_knowledge = set(request_packet.candidate_knowledge_ids)
        valid_rules = set(request_packet.candidate_rule_ids)
        accepted = {"information": [], "knowledge": [], "rules": []}
        rejected = {"information": [], "knowledge": [], "rules": []}

        def _process(bucket_name, candidates, valid_ids):
            for item in candidates:
                rec = {
                    "candidate_id": item.candidate_id,
                    "evidence_ids": list(item.evidence_ids),
                    "justification": item.justification,
                    "confidence": float(item.confidence),
                }
                id_ok = item.candidate_id in valid_ids
                evidence_ok = all(eid in held_ids for eid in item.evidence_ids)
                if id_ok and evidence_ok:
                    accepted[bucket_name].append(rec)
                else:
                    rec["rejection_reasons"] = [reason for reason, flag in [("unknown_candidate_id", id_ok), ("evidence_not_currently_held", evidence_ok)] if not flag]
                    rejected[bucket_name].append(rec)

        _process("information", response.candidate_information_updates, valid_information)
        _process("knowledge", response.candidate_knowledge_updates, valid_knowledge)
        _process("rules", response.candidate_rule_supports, valid_rules)
        return accepted, rejected

    def _project_accepted_dik_updates(self, sim_state, accepted_updates):
        projected = {"information": [], "knowledge": [], "rules": []}
        if not accepted_updates:
            return projected
        held_data_ids, held_info_ids, held_knowledge_ids = self._held_dik_ids()
        held_ids = set(held_data_ids) | set(held_info_ids) | set(held_knowledge_ids)
        held_ids |= {normalize_rule_token(r) for r in list(self.mental_model["knowledge"].rules)}

        def _evidence_currently_held(rec):
            evidence_ids = [str(e) for e in rec.get("evidence_ids", []) if str(e).strip()]
            return all(e in held_ids for e in evidence_ids)

        for rec in list(accepted_updates.get("information", [])):
            candidate_id = str(rec.get("candidate_id", "")).strip()
            elements = getattr(self.task_model, "dik_elements", {}) if self.task_model is not None else {}
            element = elements.get(candidate_id) if isinstance(elements, dict) else None
            if not candidate_id or element is None or element.element_type != "information":
                self._emit_event(sim_state, "dik_projection_rejected", {"bucket": "information", "candidate_id": candidate_id, "reason": "noncanonical_or_wrong_type"})
                continue
            if candidate_id in held_info_ids:
                self._emit_event(sim_state, "dik_projection_rejected", {"bucket": "information", "candidate_id": candidate_id, "reason": "already_held"})
                continue
            if not _evidence_currently_held(rec):
                self._emit_event(sim_state, "dik_projection_rejected", {"bucket": "information", "candidate_id": candidate_id, "reason": "evidence_not_currently_held"})
                continue
            info_obj = Information(
                str(getattr(element, "element_id", candidate_id)),
                str(getattr(element, "description", candidate_id)),
                source="deterministic_dik_integration",
                tags=[str(getattr(element, "role_scope", "all")), str(getattr(element, "phase_scope", "all")), "accepted_dik_projection"],
            )
            self.mental_model["information"].add(info_obj)
            held_info_ids.add(candidate_id)
            if self.dik_belief_variants:
                self._inherit_wrong_inputs(candidate_id, rec.get("evidence_ids", []), sim_state, via="accepted_projection")
            projected["information"].append({"candidate_id": candidate_id, "evidence_ids": list(rec.get("evidence_ids", [])), "provenance": "accepted_dik_projection"})

        for bucket_name in ("knowledge", "rules"):
            for rec in list(accepted_updates.get(bucket_name, [])):
                candidate_id = str(rec.get("candidate_id", "")).strip()
                normalized = normalize_rule_token(candidate_id)
                if bucket_name == "knowledge":
                    element = self.task_model.dik_elements.get(candidate_id) if self.task_model is not None else None
                    canonical = bool(element is not None and element.element_type == "knowledge")
                else:
                    rules = getattr(self.task_model, "rules", {}) if self.task_model is not None else {}
                    canonical = bool(candidate_id in rules)
                if not canonical:
                    self._emit_event(sim_state, "dik_projection_rejected", {"bucket": bucket_name, "candidate_id": candidate_id, "reason": "noncanonical_or_wrong_type"})
                    continue
                if candidate_id in held_knowledge_ids or normalized in self.mental_model["knowledge"].rules:
                    self._emit_event(sim_state, "dik_projection_rejected", {"bucket": bucket_name, "candidate_id": candidate_id, "reason": "already_held"})
                    continue
                if not _evidence_currently_held(rec):
                    self._emit_event(sim_state, "dik_projection_rejected", {"bucket": bucket_name, "candidate_id": candidate_id, "reason": "evidence_not_currently_held"})
                    continue
                evidence_ids = [str(e) for e in rec.get("evidence_ids", []) if str(e).strip()]
                self.mental_model["knowledge"].add_rule(candidate_id, evidence_ids, inferred_by_agents=[self.name])
                held_knowledge_ids.add(candidate_id)
                if self.dik_belief_variants:
                    self._inherit_wrong_inputs(candidate_id, evidence_ids, sim_state, via="accepted_projection")
                held_ids.add(candidate_id)
                held_ids.add(normalized)
                projected[bucket_name].append({"candidate_id": candidate_id, "evidence_ids": evidence_ids, "provenance": "accepted_dik_projection"})

        if any(projected.values()):
            self.last_dik_change_time = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        return projected

    def _submit_dik_integration_request_async(self, sim_state, trigger_reason):
        request_packet = self._build_dik_integration_request(sim_state, trigger_reason)
        trace_id = self._make_planner_trace_id(request_packet.request_id)
        self.dik_integration_state["status"] = "in_flight"
        self.dik_integration_state["request_id"] = request_packet.request_id
        self.dik_integration_state["trigger_reason"] = trigger_reason
        self.dik_integration_state["request_payload"] = request_packet.to_dict()
        self.dik_integration_state["total_started"] = int(self.dik_integration_state.get("total_started", 0)) + 1
        self._emit_event(
            sim_state,
            "dik_integration_request_submitted",
            {
                "request_id": request_packet.request_id,
                "trigger_reason": trigger_reason,
                "candidate_information_count": len(request_packet.candidate_information_ids),
                "candidate_knowledge_count": len(request_packet.candidate_knowledge_ids),
                "candidate_rule_count": len(request_packet.candidate_rule_ids),
            },
        )
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_request_submitted"):
            sim_state.logger.record_brain_request_submitted(
                {
                    "request_id": request_packet.request_id,
                    "trace_id": trace_id,
                    "request_kind": "dik_integration",
                    "agent_id": self.agent_id,
                    "display_name": self.display_name,
                    "tick": self.sim_step_count,
                    "sim_time": float(sim_state.time),
                    "trigger_reason": trigger_reason,
                    "request_payload": request_packet.to_dict(),
                    "status": "in_flight",
                }
            )
        with self._dik_future_lock:
            self._dik_future = sim_state.planner_executor.submit(
                self._execute_dik_integration_request_sync,
                sim_state,
                trigger_reason,
                request_packet,
                trace_id,
            )

    def _poll_dik_integration_request(self, sim_state):
        with self._dik_future_lock:
            future = self._dik_future
        if future is None or not future.done():
            return
        with self._dik_future_lock:
            self._dik_future = None
        result = future.result()
        response = result.get("response")
        request_payload = self.dik_integration_state.get("request_payload") or {}
        request_packet = AgentDIKIntegrationRequest.from_dict(request_payload)
        accepted, rejected = self._accept_dik_integration_candidates(sim_state, request_packet, response)
        projected = self._project_accepted_dik_updates(sim_state, accepted)
        self.dik_integration_state["status"] = "completed"
        self.dik_integration_state["last_completed_step"] = self.sim_step_count
        self.dik_integration_state["total_completed"] = int(self.dik_integration_state.get("total_completed", 0)) + 1
        self.dik_integration_state["total_rejected"] = int(self.dik_integration_state.get("total_rejected", 0)) + sum(len(v) for v in rejected.values())
        self.dik_integration_state["recent_candidates"] = {
            "information": [{"candidate_id": c.candidate_id, "evidence_ids": list(c.evidence_ids), "confidence": float(c.confidence)} for c in response.candidate_information_updates],
            "knowledge": [{"candidate_id": c.candidate_id, "evidence_ids": list(c.evidence_ids), "confidence": float(c.confidence)} for c in response.candidate_knowledge_updates],
            "rules": [{"candidate_id": c.candidate_id, "evidence_ids": list(c.evidence_ids), "confidence": float(c.confidence)} for c in response.candidate_rule_supports],
        }
        self.dik_integration_state["accepted_updates"] = accepted
        self.dik_integration_state["last_sent_held_count"] = len(request_packet.held_data_ids) + len(request_packet.held_information_ids) + len(request_packet.held_knowledge_ids)
        self.dik_integration_state["last_sent_comm_count"] = len(request_packet.recent_communication_ids)
        self.dik_integration_state["last_sent_artifact_count"] = len(request_packet.recent_artifact_ids)
        self.dik_integration_state["last_result"] = {
            "summary": response.summary,
            "confidence": response.confidence,
            "unresolved_gaps": list(response.unresolved_gaps),
            "contradictions": list(response.contradictions),
            "accepted": accepted,
            "rejected": rejected,
            "projected": projected,
        }
        self._emit_event(sim_state, "dik_integration_candidates_proposed", {"request_id": result.get("request_id"), "counts": {k: len(v) for k, v in self.dik_integration_state["recent_candidates"].items()}})
        self._emit_event(sim_state, "dik_integration_candidates_accepted", {"request_id": result.get("request_id"), "counts": {k: len(v) for k, v in accepted.items()}})
        self._emit_event(sim_state, "dik_integration_candidates_rejected", {"request_id": result.get("request_id"), "counts": {k: len(v) for k, v in rejected.items()}, "rejections": rejected})
        self._emit_event(sim_state, "dik_integration_candidates_projected", {"request_id": result.get("request_id"), "counts": {k: len(v) for k, v in projected.items()}, "projected": projected})
        self._emit_event(
            sim_state,
            "dik_integration_completed",
            {
                "request_id": result.get("request_id"),
                "trace_id": result.get("trace_id"),
                "trigger_reason": result.get("trigger_reason"),
                "candidate_updates_returned": sum(len(v) for v in self.dik_integration_state["recent_candidates"].values()),
                "candidate_updates_accepted": sum(len(v) for v in accepted.values()),
                "candidate_updates_rejected": sum(len(v) for v in rejected.values()),
            },
        )
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_response_phase"):
            sim_state.logger.record_brain_response_phase(
                result.get("request_id"),
                {
                    "trace_id": result.get("trace_id"),
                    "sim_time": float(sim_state.time),
                    "tick": self.sim_step_count,
                    "status": "response_received",
                    "normalized_payload_exists": True,
                    "normalized_payload": self.dik_integration_state.get("last_result"),
                },
            )
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_interpretation_phase"):
                sim_state.logger.record_brain_interpretation_phase(
                result.get("request_id"),
                {
                    "trace_id": result.get("trace_id"),
                    "sim_time": float(sim_state.time),
                    "tick": self.sim_step_count,
                    "status": "candidate_updates_processed",
                    "runtime_disposition": "candidate_updates_processed",
                    "candidate_updates_returned": sum(len(v) for v in self.dik_integration_state["recent_candidates"].values()),
                    "candidate_updates_accepted": sum(len(v) for v in accepted.values()),
                    "candidate_updates_rejected": sum(len(v) for v in rejected.values()),
                    "candidate_updates_projected": sum(len(v) for v in projected.values()),
                    "request_status": "completed",
                },
            )

    def _planner_cooldown_remaining(self, sim_state):
        return max(0.0, float(self.planner_state.get("cooldown_until", 0.0)) - float(sim_state.time))


    def _register_planner_failure(self, sim_state, request_id, reason, timed_out=False):
        self.planner_state["status"] = "timed_out" if timed_out else "failed"
        self.planner_state["blocking_sim_barrier"] = False
        self.planner_state["barrier_reason"] = None
        if timed_out:
            self.planner_state["total_timed_out"] += 1
            self.planner_state["llm_timeout_count"] += 1
            self._timed_out_request_ids.add(str(request_id))
        else:
            self.planner_state["total_failed"] += 1
            self.planner_state["llm_invalid_count"] += 1
        self.planner_state["error"] = str(reason)
        self.planner_state["consecutive_failures"] += 1
        self.planner_state["fallback_generated_count"] += 1
        if timed_out:
            self._emit_event(sim_state, "llm_timeout", {"request_id": request_id, "trace_id": self.planner_state.get("trace_id")})
        else:
            self._emit_event(sim_state, "llm_response_invalid", {"request_id": request_id, "trace_id": self.planner_state.get("trace_id")})
        self._emit_event(sim_state, "fallback_result_generated", {"request_id": request_id, "trace_id": self.planner_state.get("trace_id"), "fallback_source": "fallback_safe_policy", "result_source": "fallback_safe_policy"})
        threshold = self.planner_cadence.degraded_consecutive_failures_threshold
        if self.planner_state["consecutive_failures"] >= threshold:
            if not self.planner_state["degraded_mode"]:
                self.planner_state["degraded_mode"] = True
                self.planner_state["degraded_mode_episodes"] += 1
                runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"config": sim_state.brain_backend_config, "configured_backend": sim_state.configured_brain_backend}
                self._emit_event(sim_state, "backend_degraded_mode_started", {"request_id": request_id, "consecutive_failures": self.planner_state["consecutive_failures"], "threshold": threshold, "backend": runtime.get("configured_backend", sim_state.configured_brain_backend), "model": runtime["config"].local_model})
            cooldown = self.planner_cadence.degraded_cooldown_seconds
            self.planner_state["cooldown_until"] = max(float(self.planner_state.get("cooldown_until", 0.0)), float(sim_state.time) + float(cooldown))

        self._append_planner_trace(
            sim_state,
            {
                "trace_id": self.planner_state.get("trace_id"),
                "request_id": request_id,
                "agent_id": self.agent_id,
                "display_name": self.display_name,
                "tick": self.sim_step_count,
                "sim_time": float(sim_state.time),
                "trigger_reason": self.planner_state.get("trigger_reason"),
                "configured_backend": self.planner_state.get("configured_backend"),
                "effective_backend": self.planner_state.get("effective_backend"),
                "model": self.planner_state.get("model"),
                "timeout_s": float(self.planner_cadence.planner_timeout_seconds),
                "agent_brain_request_payload": self.planner_state.get("request_payload"),
                "planner_result": "timed_out" if timed_out else "failed",
                "fallback": True,
                "fallback_used": True,
                "result_source": "fallback_safe_policy",
                "fallback_source": "fallback_safe_policy",
                "fallback_reason": str(reason),
                "timeout_occurred": bool(timed_out),
                "trace_outcome_category": "llm_timeout_with_fallback" if timed_out else "llm_error_with_fallback",
                "runtime_disposition": "timed_out" if timed_out else "fallback_generated",
                "exception": {"type": "TimeoutError" if timed_out else "PlannerExecutionError", "message": str(reason)},
                "schema_validation_succeeded": False,
                "llm_response_received": False,
                "llm_response_parsed": False,
                "llm_response_validated": False,
                "plan_grounding_succeeded": False,
                "plan_disposition": "failed_before_response",
            },
        )
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_response_phase"):
            sim_state.logger.record_brain_response_phase(
                request_id,
                {
                    "trace_id": self.planner_state.get("trace_id"),
                    "sim_time": float(sim_state.time),
                    "tick": self.sim_step_count,
                    "status": "no_response_timeout" if timed_out else "transport_error",
                    "http_response_received": False,
                    "json_parsed": False,
                    "normalized_payload_exists": False,
                    "repair_retry_attempted": False,
                    "raw_response_available": False,
                    "parsed_payload_available": False,
                    "error": str(reason),
                },
            )
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_interpretation_phase"):
            sim_state.logger.record_brain_interpretation_phase(
                request_id,
                {
                    "trace_id": self.planner_state.get("trace_id"),
                    "sim_time": float(sim_state.time),
                    "tick": self.sim_step_count,
                    "status": "timed_out" if timed_out else "transport_error",
                    "runtime_disposition": "timed_out" if timed_out else "fallback_generated",
                    "planner_result": "timed_out" if timed_out else "failed",
                    "usable_plan": False,
                    "failure_mode": "timeout" if timed_out else "transport_error",
                    "request_status": "timed_out" if timed_out else "failed",
                },
            )

    def _check_inflight_timeout(self, sim_state):
        if self.planner_state.get("status") != "in_flight":
            return
        requested_at = self.planner_state.get("requested_wallclock_at")
        if requested_at is None:
            return
        timeout_s = float(self.planner_cadence.planner_timeout_seconds)
        if self.planner_cadence.unrestricted_local_qwen_mode:
            timeout_s = max(timeout_s, float(self.planner_cadence.planner_timeout_seconds))
        elapsed = max(0.0, time.perf_counter() - float(requested_at))
        if elapsed < timeout_s:
            return
        request_id = self.planner_state.get("request_id")
        self._register_planner_failure(sim_state, request_id, reason="timed out", timed_out=True)
        self._emit_event(sim_state, "planner_request_completed_async", {"request_id": request_id, "trace_id": self.planner_state.get("trace_id"), "result": "timed_out", "latency": elapsed, "timeout": timeout_s, "consecutive_failures": self.planner_state["consecutive_failures"], "cooldown_remaining": self._planner_cooldown_remaining(sim_state)})
    def _poll_planner_request(self, sim_state, environment):
        with self._planner_future_lock:
            fut = self._planner_future
        if fut is None or not fut.done():
            return False
        with self._planner_future_lock:
            self._planner_future = None

        request_id = self.planner_state.get("request_id")
        try:
            result = fut.result()
        except Exception as exc:
            self._register_planner_failure(sim_state, request_id, reason=str(exc), timed_out=False)
            self._emit_event(sim_state, "planner_request_completed_async", {"request_id": request_id, "trace_id": self.planner_state.get("trace_id"), "result": "failed", "error": str(exc), "consecutive_failures": self.planner_state["consecutive_failures"], "cooldown_remaining": self._planner_cooldown_remaining(sim_state)})
            return False
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_response_phase"):
            provider_trace = (result.get("trace", {}) or {}).get("provider_trace") or {}
            attempts = provider_trace.get("attempts") or []
            last_attempt = attempts[-1] if attempts else {}
            sim_state.logger.record_brain_response_phase(
                result.get("request_id"),
                {
                    "trace_id": result.get("trace_id"),
                    "sim_time": float(sim_state.time),
                    "tick": self.sim_step_count,
                    "status": (
                        "no_response_timeout"
                        if result.get("timeout_occurred")
                        else ("response_received" if result.get("llm_response_received") else ("transport_error" if result.get("fallback_used") else "pending"))
                    ),
                    "http_response_received": bool(result.get("llm_response_received")),
                    "json_parsed": bool(result.get("llm_response_parsed")),
                    "normalized_payload_exists": bool(last_attempt.get("normalized_response_payload") or (result.get("trace", {}) or {}).get("normalized_agent_brain_response")),
                    "repair_retry_attempted": bool(provider_trace.get("repair_retry_attempted")),
                    "raw_response_available": bool(last_attempt.get("raw_http_response_text")),
                    "parsed_payload_available": bool(last_attempt.get("extracted_response_payload")),
                    "raw_response": last_attempt.get("raw_http_response_text"),
                    "parsed_payload": last_attempt.get("extracted_response_payload"),
                    "normalized_payload": last_attempt.get("normalized_response_payload") or (result.get("trace", {}) or {}).get("normalized_agent_brain_response"),
                    "provider_trace": provider_trace or None,
                },
            )

        if result.get("request_id") != request_id:
            self.planner_state["total_stale_discarded"] += 1
            self._emit_event(sim_state, "planner_request_result_arrived_stale", {"request_id": result.get("request_id"), "expected_request_id": request_id, "trace_id": result.get("trace_id")})
            self._append_planner_trace(sim_state, {"trace_id": result.get("trace_id"), "request_id": result.get("request_id"), "agent_id": self.agent_id, "sim_time": float(sim_state.time), "planner_result": "stale_discarded", "plan_disposition": "discarded_stale_request_id_mismatch", "runtime_disposition": "stale_discarded_request_id_mismatch", "fallback": True, "fallback_used": True, "fallback_source": "stale_response_guard", "result_source": "fallback_safe_policy", "fallback_reason": "request_id_mismatch", "trace_outcome_category": "stale_response_discarded", "late_result_arrived": bool(result.get("request_id") in self._timed_out_request_ids), "late_result_accepted": False, "stale_discard_reason": "request_id_mismatch"})
            if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_interpretation_phase"):
                sim_state.logger.record_brain_interpretation_phase(result.get("request_id"), {"trace_id": result.get("trace_id"), "sim_time": float(sim_state.time), "tick": self.sim_step_count, "status": "stale_discarded", "runtime_disposition": "stale_discarded_request_id_mismatch", "planner_result": "stale_discarded", "usable_plan": False, "failure_mode": "request_id_mismatch", "request_status": "discarded"})
            return False
        late_result_accepted = False
        late_result_elapsed_s = None
        if result.get("request_id") in self._timed_out_request_ids:
            request_wallclock_started = self.planner_state.get("requested_wallclock_at")
            elapsed_since_request_s = None
            if request_wallclock_started is not None:
                elapsed_since_request_s = max(0.0, time.perf_counter() - float(request_wallclock_started))
                late_result_elapsed_s = elapsed_since_request_s
            stale_grace_s = float(self.planner_cadence.high_latency_stale_result_grace_s)
            if (
                self.planner_cadence.high_latency_local_llm_mode
                and elapsed_since_request_s is not None
                and elapsed_since_request_s <= float(self.planner_cadence.planner_timeout_seconds) + stale_grace_s
            ):
                self._timed_out_request_ids.discard(result.get("request_id"))
                late_result_accepted = True
                self._emit_event(sim_state, "planner_request_result_arrived_after_timeout_accepted", {"request_id": result.get("request_id"), "trace_id": result.get("trace_id"), "elapsed_since_request_s": elapsed_since_request_s, "timeout_s": float(self.planner_cadence.planner_timeout_seconds), "stale_grace_s": stale_grace_s})
            else:
                self._timed_out_request_ids.discard(result.get("request_id"))
                self.planner_state["total_stale_discarded"] += 1
                self._emit_event(sim_state, "planner_request_result_arrived_stale", {"request_id": result.get("request_id"), "reason": "arrived_after_timeout", "trace_id": result.get("trace_id")})
                self._append_planner_trace(sim_state, {"trace_id": result.get("trace_id"), "request_id": result.get("request_id"), "agent_id": self.agent_id, "sim_time": float(sim_state.time), "planner_result": "stale_discarded", "plan_disposition": "discarded_arrived_after_timeout", "runtime_disposition": "stale_discarded_arrived_after_timeout", "fallback": True, "fallback_used": True, "fallback_source": "stale_response_guard", "result_source": "fallback_safe_policy", "fallback_reason": "arrived_after_timeout", "trace_outcome_category": "stale_response_discarded", "trace": result.get("trace"), "late_result_arrived": True, "late_result_accepted": False, "late_result_elapsed_s": late_result_elapsed_s, "stale_discard_reason": "arrived_after_timeout"})
                if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_interpretation_phase"):
                    sim_state.logger.record_brain_interpretation_phase(result.get("request_id"), {"trace_id": result.get("trace_id"), "sim_time": float(sim_state.time), "tick": self.sim_step_count, "status": "stale_discarded", "runtime_disposition": "stale_discarded_arrived_after_timeout", "planner_result": "stale_discarded", "usable_plan": False, "failure_mode": "arrived_after_timeout", "late_result_arrived": True, "late_result_accepted": False, "request_status": "discarded"})
                return False

        self.planner_call_count += 1
        self.planner_state["consecutive_inflight_skips"] = 0
        self.last_planner_step = self.sim_step_count
        self.last_planner_time = sim_state.time
        self.planner_state["completed_at"] = sim_state.time
        self.planner_state["last_latency_s"] = result.get("latency_s")
        self.planner_state["last_result"] = result
        self.planner_state["last_result_request_id"] = request_id
        self.planner_state["total_completed"] += 1
        self.planner_state["blocking_sim_barrier"] = False
        self.planner_state["barrier_reason"] = None

        decision = result["decision"]
        status = result["status"]
        response = result["response"]
        trigger_reason = result["trigger_reason"]

        if result.get("llm_response_received"):
            self._emit_event(sim_state, "brain_provider_response_received", {"configured_backend": result["configured_backend"], "effective_backend": result["effective_backend"], "provider_class": result["provider_name"], "has_plan": bool(getattr(response, "plan", None)), "has_explanation": bool(getattr(response, "explanation", None)), "request_id": request_id, "trace_id": result.get("trace_id"), "result_source": result.get("result_source")})
            self._emit_event(sim_state, "llm_response_received", {"request_id": request_id, "trace_id": result.get("trace_id"), "result_source": result.get("result_source")})
        if result.get("llm_response_validated"):
            self._emit_event(sim_state, "llm_response_valid", {"request_id": request_id, "trace_id": result.get("trace_id"), "result_source": result.get("result_source")})
        if result.get("timeout_occurred"):
            self._emit_event(sim_state, "llm_timeout", {"request_id": request_id, "trace_id": result.get("trace_id")})
        if (not result.get("timeout_occurred")) and result.get("fallback_used") and not result.get("llm_response_validated"):
            self._emit_event(sim_state, "llm_transport_error", {"request_id": request_id, "trace_id": result.get("trace_id")})
        if result.get("llm_response_received") and not result.get("llm_response_validated"):
            self._emit_event(sim_state, "llm_response_invalid", {"request_id": request_id, "trace_id": result.get("trace_id")})
        if result.get("fallback_used"):
            self._emit_event(sim_state, "fallback_result_generated", {"request_id": request_id, "trace_id": result.get("trace_id"), "fallback_source": result.get("fallback_source"), "result_source": result.get("result_source")})
            self.fallback_bootstrap["runtime_fallback_triggers"] = int(self.fallback_bootstrap.get("runtime_fallback_triggers", 0)) + 1
            early_window_steps = max(4, int(self.planner_cadence.planner_interval_steps) * 12)
            if (
                self.sim_step_count <= early_window_steps
                and self.fallback_bootstrap["runtime_fallback_triggers"] >= 2
                and not self._fallback_bootstrap_complete(sim_state=sim_state)
            ):
                self._maybe_hard_demote_backend(sim_state, reason="runtime_fallback_repeated", activate_bootstrap=False)
                self.activate_fallback_bootstrap(sim_state=sim_state, reason="runtime_fallback_repeated")

        self._emit_event(sim_state, "planner_invocation_completed", {"trigger_reason": trigger_reason, "decision_status": status, "selected_action": decision.selected_action.value, "request_explanation": result["request_explanation"], "request_id": request_id, "trace_id": result.get("trace_id"), "result_source": result.get("result_source"), "fallback_used": bool(result.get("fallback_used"))})

        if result["errors"]:
            sim_state.logger.log_event(sim_state.time, "planner_next_action_rejected", {"agent": self.name, "errors": list(result["errors"]), "fallback_action": "wait"})
            self._emit_event(sim_state, "brain_provider_response_invalid", {"errors": list(result["errors"]), "schema_parsing_succeeded": False, "request_id": request_id, "trace_id": result.get("trace_id")})

        result_request_tick = result.get("request_started_at")
        request_tick = self.planner_state.get("request_tick")
        if result_request_tick is None:
            result_request_tick = request_tick
        if (
            request_tick is not None
            and result_request_tick is not None
            and request_tick == result_request_tick
            and self.current_plan is not None
            and trigger_reason not in {"no_active_plan", "plan_invalidated", "plan_completed"}
            and getattr(self.current_plan, "source", None) == "planner"
            and (not self.planner_cadence.high_latency_local_llm_mode)
            and (not bool(result.get("blocking_sim_barrier")))
        ):
            self.planner_state["total_stale_discarded"] += 1
            self.planner_state["status"] = "completed"
            self._emit_event(sim_state, "planner_response_discarded_due_to_state_change", {"request_id": request_id, "trace_id": result.get("trace_id"), "request_tick": self.planner_state["request_tick"], "current_tick": self.sim_step_count, "current_plan_id": getattr(self.current_plan, "plan_id", None)})
            if result.get("fallback_used"):
                self._emit_event(sim_state, "fallback_result_rejected", {"request_id": request_id, "trace_id": result.get("trace_id"), "reason": "state_changed_before_adoption"})
            self._append_planner_trace(sim_state, {"trace_id": result.get("trace_id"), "request_id": request_id, "agent_id": self.agent_id, "sim_time": float(sim_state.time), "planner_result": status, "plan_disposition": "discarded_due_to_state_change", "runtime_disposition": "stale_discarded_state_changed", "fallback": bool(result.get("fallback_used")), "fallback_used": bool(result.get("fallback_used")), "fallback_source": result.get("fallback_source"), "result_source": result.get("result_source"), "fallback_reason": "state_changed_before_adoption", "trace_outcome_category": "stale_response_discarded", "trace": result.get("trace"), "late_result_arrived": late_result_accepted, "late_result_accepted": False, "late_result_elapsed_s": late_result_elapsed_s, "stale_discard_reason": "state_changed_before_adoption"})
            if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_interpretation_phase"):
                sim_state.logger.record_brain_interpretation_phase(request_id, {"trace_id": result.get("trace_id"), "sim_time": float(sim_state.time), "tick": self.sim_step_count, "status": "stale_discarded", "runtime_disposition": "stale_discarded_state_changed", "planner_result": status, "usable_plan": False, "failure_mode": "state_changed_before_adoption", "late_result_arrived": late_result_accepted, "late_result_accepted": False, "request_status": "discarded"})
            return False

        decision = self._apply_policy_pivots(decision, environment, sim_state=sim_state, pivot_origin="planner_response")
        self._adopt_new_plan(decision, trigger_reason, sim_state, response=response, trace_id=result.get("trace_id"), result_source=result.get("result_source"), fallback_used=bool(result.get("fallback_used")) )
        self._refresh_goal_plan_state(decision, sim_state, trigger_reason, response=response)
        self.current_action = self._translate_brain_decision_to_legacy_action(decision, environment, sim_state=sim_state)
        self.planner_state["status"] = "completed"
        self.planner_state["consecutive_failure_sum"] += self.planner_state["consecutive_failures"]
        self.planner_state["consecutive_failure_samples"] += 1
        self.planner_state["consecutive_failures"] = 0
        if self.planner_state["degraded_mode"]:
            self.planner_state["degraded_mode"] = False
            self._emit_event(sim_state, "backend_degraded_mode_ended", {"agent_id": self.agent_id, "request_id": request_id})
        if result.get("fallback_used"):
            self.planner_state["requests_completed_with_fallback"] += 1
            self.planner_state["fallback_adopted_count"] += 1
            self._emit_event(sim_state, "planner_request_completed_with_fallback", {"request_id": request_id, "trace_id": result.get("trace_id"), "result_source": result.get("result_source"), "fallback_source": result.get("fallback_source")})
            self._emit_event(sim_state, "fallback_result_adopted", {"request_id": request_id, "trace_id": result.get("trace_id"), "fallback_source": result.get("fallback_source")})
        else:
            self.planner_state["requests_completed_with_llm"] += 1
            self._emit_event(sim_state, "planner_request_completed_with_llm", {"request_id": request_id, "trace_id": result.get("trace_id"), "result_source": result.get("result_source")})

        if result.get("llm_response_validated"):
            self.planner_state["llm_success_count"] += 1
            self.fallback_bootstrap["runtime_fallback_triggers"] = 0
        if result.get("timeout_occurred"):
            self.planner_state["llm_timeout_count"] += 1
        if result.get("llm_response_received") and not result.get("llm_response_validated"):
            self.planner_state["llm_invalid_count"] += 1
        if result.get("fallback_used") and (not result.get("timeout_occurred")) and (not result.get("llm_response_received") or not result.get("llm_response_validated")):
            if not result.get("llm_response_received"):
                self.planner_state["llm_transport_error_count"] += 1

        self._emit_event(sim_state, "planner_request_completed_async", {"request_id": request_id, "trace_id": result.get("trace_id"), "result": status, "latency": result.get("latency_s"), "consecutive_failures": self.planner_state["consecutive_failures"], "result_source": result.get("result_source"), "fallback_used": bool(result.get("fallback_used"))})
        translated_actions = list(self.current_action or [])
        if result.get("fallback_used"):
            selected_action = decision.selected_action.value
            if self._is_productive_action(selected_action):
                self.planner_state["productive_fallback_action_count"] += 1
            elif selected_action in {ExecutableActionType.OBSERVE_ENVIRONMENT.value, ExecutableActionType.WAIT.value}:
                self.planner_state["idle_fallback_action_count"] += 1

        self._append_planner_trace(sim_state, {
            "trace_id": result.get("trace_id"),
            "request_id": request_id,
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "tick": self.sim_step_count,
            "sim_time": float(sim_state.time),
            "trigger_reason": trigger_reason,
            "configured_backend": result.get("configured_backend"),
            "effective_backend": result.get("effective_backend"),
            "provider_class": result.get("provider_name"),
            "model": self.planner_state.get("model"),
            "timeout_s": float(self.planner_cadence.planner_timeout_seconds),
            "latency_s": result.get("latency_s"),
            "fallback": bool(result.get("fallback_used")),
            "fallback_used": bool(result.get("fallback_used")),
            "fallback_source": result.get("fallback_source"),
            "result_source": result.get("result_source"),
            "fallback_reason": (result.get("trace", {}).get("provider_trace") or {}).get("fallback_reason") or ("validation_repaired" if status == "repaired" else None),
            "llm_response_received": bool(result.get("llm_response_received")),
            "llm_response_parsed": bool(result.get("llm_response_parsed")),
            "llm_response_validated": bool(result.get("llm_response_validated")),
            "timeout_occurred": bool(result.get("timeout_occurred")),
            "trace_outcome_category": result.get("trace_outcome_category") or ("llm_success" if not result.get("fallback_used") else "llm_error_with_fallback"),
            "runtime_disposition": result.get("runtime_disposition") or ("fallback_adopted" if result.get("fallback_used") else "accepted_as_is"),
            "late_result_arrived": late_result_accepted,
            "late_result_accepted": late_result_accepted,
            "late_result_elapsed_s": late_result_elapsed_s,
            "stale_discard_reason": None,
            "agent_brain_request_payload": self.planner_state.get("request_payload"),
            "planner_result": status,
            "schema_validation_succeeded": not bool(result.get("trace", {}).get("schema_validation_errors")),
            "schema_validation_errors": result.get("trace", {}).get("schema_validation_errors"),
            "plan_grounding_succeeded": result.get("trace", {}).get("grounding_status") not in {"rejected_unknown_method", None},
            "plan_grounding_status": result.get("trace", {}).get("grounding_status"),
            "plan_grounding_notes": result.get("trace", {}).get("grounding_notes"),
            "plan_disposition": "adopted",
            "normalized_agent_brain_response": result.get("trace", {}).get("normalized_agent_brain_response"),
            "provider_trace": result.get("trace", {}).get("provider_trace"),
            "provider_attempts": (result.get("trace", {}).get("provider_trace") or {}).get("attempts") if isinstance(result.get("trace", {}).get("provider_trace"), dict) else None,
            "provider_request_payload": (result.get("trace", {}).get("provider_trace") or {}).get("provider_request_payload") if isinstance(result.get("trace", {}).get("provider_trace"), dict) else None,
            "raw_http_response_text": (((result.get("trace", {}).get("provider_trace") or {}).get("attempts") or [{}])[-1].get("raw_http_response_text") if isinstance(result.get("trace", {}).get("provider_trace"), dict) else None),
            "parsed_response_json": (((result.get("trace", {}).get("provider_trace") or {}).get("attempts") or [{}])[-1].get("parsed_response_json") if isinstance(result.get("trace", {}).get("provider_trace"), dict) else None),
            "extracted_response_payload": (((result.get("trace", {}).get("provider_trace") or {}).get("attempts") or [{}])[-1].get("extracted_response_payload") if isinstance(result.get("trace", {}).get("provider_trace"), dict) else None),
            "next_action_summary": {"action_type": decision.selected_action.value, "target_id": decision.target_id, "target_zone": decision.target_zone, "reason": decision.reason_summary},
            "action_translation_outcome": "succeeded" if translated_actions else "none",
            "translated_actions": translated_actions,
        })
        if hasattr(sim_state, "logger") and hasattr(sim_state.logger, "record_brain_interpretation_phase"):
            sim_state.logger.record_brain_interpretation_phase(
                request_id,
                {
                    "trace_id": result.get("trace_id"),
                    "sim_time": float(sim_state.time),
                    "tick": self.sim_step_count,
                    "status": str(result.get("runtime_disposition") or ("fallback_adopted" if result.get("fallback_used") else "accepted_as_is")),
                    "runtime_disposition": result.get("runtime_disposition") or ("fallback_adopted" if result.get("fallback_used") else "accepted_as_is"),
                    "planner_result": status,
                    "usable_plan": True,
                    "adopted_action": decision.selected_action.value,
                    "fallback_source": result.get("fallback_source"),
                    "fallback_used": bool(result.get("fallback_used")),
                    "schema_validation_errors": (result.get("trace", {}) or {}).get("schema_validation_errors"),
                    "plan_grounding_status": (result.get("trace", {}) or {}).get("grounding_status"),
                    "plan_grounding_notes": (result.get("trace", {}) or {}).get("grounding_notes"),
                    "late_result_arrived": late_result_accepted,
                    "late_result_accepted": late_result_accepted,
                    "request_status": "completed",
                },
            )
        selected_action_value = decision.selected_action.value
        if self.selection_loop_guard.get("last_action") == selected_action_value:
            self.selection_loop_guard["consecutive_count"] = int(self.selection_loop_guard.get("consecutive_count", 0) or 0) + 1
        else:
            self.selection_loop_guard["last_action"] = selected_action_value
            self.selection_loop_guard["consecutive_count"] = 1
        sim_state.logger.log_event(
            sim_state.time,
            "brain_decision_outcome",
            {
                "agent": self.name,
                "trigger_reason": trigger_reason,
                "provider": result["provider_name"],
                "configured_brain_backend": result["configured_backend"],
                "effective_brain_backend": result["effective_backend"],
                "decision_status": status,
                "selected_action": selected_action_value,
                "confidence": decision.confidence,
                "errors": result["errors"],
                "request_explanation": result["request_explanation"],
                "explanation_present": bool(response.explanation),
                "planner_call_count": self.planner_call_count,
                "result_source": result.get("result_source"),
                "fallback_used": bool(result.get("fallback_used")),
                "trace_outcome_category": result.get("trace_outcome_category"),
            },
        )
        return True
    def _apply_trait_bias_to_decision(self, decision, context, sim_state, trigger_reason):
        comm = self._trait_value("communication_propensity")
        align = self._trait_value("goal_alignment")
        help_t = self._trait_value("help_tendency")
        ext_t = self._trait_value("artifact_externalization_tendency")
        consult_t = self._trait_value("artifact_consultation_tendency")

        selected = decision.selected_action
        reason_bits = []
        ext_utility = self._hook_value("action_utility", "externalize_plan", "utility_weight", default=0.5)
        consult_utility = self._hook_value("action_utility", "consult_team_artifact", "utility_weight", default=0.5)
        assist_utility = self._hook_value("action_utility", "request_assistance", "utility_weight", default=0.5)
        validate_utility = self._hook_value("action_utility", "validate_construction", "utility_weight", default=0.5)
        assist_bias = self._hook_value("decision_bias", "assist_stalled_teammate", "priority_weight", default=0.5)
        replanning_utility = self._hook_value("plan_control", "reassess_plan", "utility_weight", default=0.5)
        action_repeat_count = int(getattr(self, "loop_counters", {}).get("action_repeats", 0) or 0)
        repeated_selected_action_count = int(getattr(self, "selection_loop_guard", {}).get("consecutive_count", 0) or 0)
        seconds_since_dik_change = (
            None
            if float(getattr(self, "last_dik_change_time", -1.0) or -1.0) < 0.0
            else max(0.0, float(sim_state.time) - float(getattr(self, "last_dik_change_time", 0.0)))
        )
        assistance_stalled = (
            max(action_repeat_count, repeated_selected_action_count) >= 3
            and (seconds_since_dik_change is None or float(seconds_since_dik_change) > 8.0)
        )
        force_externalize = (
            trigger_reason == "new_dik_acquired"
            and ((comm + ext_t) / 2.0) >= 0.7
            and self._rng.random() < ((comm + ext_t + ext_utility) / 3.0)
        )

        if force_externalize:
            selected = ExecutableActionType.EXTERNALIZE_PLAN
            reason_bits.append("communication_propensity pushed externalization after DIK change")

        if (
            (align >= 0.75 or (consult_t >= 0.7 and align >= 0.4))
            and context.team_state.get("plan_readiness") == "validated_shared_plan"
            and self._rng.random() < ((align + consult_utility) / 2.0)
        ):
            selected = ExecutableActionType.CONSULT_TEAM_ARTIFACT
            reason_bits.append("goal_alignment favored validated team artifact consultation")

        active_team_plan = self._get_active_team_plan(sim_state) if sim_state is not None else {}
        if (
            selected != ExecutableActionType.CONSULT_TEAM_ARTIFACT
            and isinstance(active_team_plan, dict)
            and str(active_team_plan.get("status", "")).lower() == "committed"
            and self._team_plan_requires_uptake(sim_state)
            and (align + consult_t + consult_utility) / 3.0 >= 0.62
            and self._rng.random() < ((align + consult_t + consult_utility) / 3.0)
        ):
            selected = ExecutableActionType.CONSULT_TEAM_ARTIFACT
            reason_bits.append("committed_team_plan_uptake_deference")

        if (
            help_t >= 0.7
            and self._help_context_available(sim_state)
            and not assistance_stalled
            and self._rng.random() < ((help_t + assist_utility + assist_bias) / 3.0)
        ):
            selected = ExecutableActionType.REQUEST_ASSISTANCE
            assist_commit_s = 6.0 + (10.0 * ((help_t + assist_bias) / 2.0))
            self.active_intent["min_commit_until"] = max(
                float(self.active_intent.get("min_commit_until", 0.0) or 0.0),
                float(sim_state.time) + assist_commit_s,
            )
            reason_bits.append("help_tendency redirected toward assistance exchange")

        if (
            selected not in {ExecutableActionType.REQUEST_ASSISTANCE, ExecutableActionType.CONSULT_TEAM_ARTIFACT}
            and trigger_reason in {"contradiction_detected", "path_blocked_or_stalled", "build_readiness_changed"}
            and replanning_utility >= 0.72
            and self._rng.random() < replanning_utility
        ):
            selected = ExecutableActionType.REASSESS_PLAN
            reason_bits.append("replanning_tendency promoted reassess_plan under uncertainty")

        if (
            selected not in {ExecutableActionType.REQUEST_ASSISTANCE, ExecutableActionType.VALIDATE_CONSTRUCTION}
            and trigger_reason in {"construction_stalled", "validation_due", "closure_commitment"}
            and validate_utility >= 0.75
            and self._rng.random() < validate_utility
        ):
            selected = ExecutableActionType.VALIDATE_CONSTRUCTION
            reason_bits.append("validation_thoroughness increased validation preference")

        if selected != decision.selected_action:
            decision.selected_action = selected
            decision.reason_summary = (decision.reason_summary + " | " + "; ".join(reason_bits)).strip(" |")
            sim_state.logger.log_event(
                sim_state.time,
                "trait_influenced_decision",
                {
                    "agent": self.name,
                    "trigger": trigger_reason,
                    "to": selected.value,
                    "rationale": reason_bits,
                    "traits": {
                        "communication_propensity": comm,
                        "goal_alignment": align,
                        "help_tendency": help_t,
                        "artifact_externalization_tendency": ext_t,
                        "artifact_consultation_tendency": consult_t,
                    },
                },
            )
        return decision

    def _next_plan_id(self):
        self.plan_counter += 1
        return f"{self.name}-plan-{self.plan_counter}"

    def _compact_history(self):
        near_window = 8
        near_events = self.activity_log[-near_window:]
        older_events = self.activity_log[:-near_window]
        if older_events:
            snippet = " | ".join(older_events[-3:])
            previous = self.history_compaction["recent_history_summary"]
            merged = " | ".join([part for part in [previous, snippet] if part])
            self.history_compaction["recent_history_summary"] = merged[-400:]
            self.history_compaction["compaction_count"] += 1

        plan_evolution = []
        if self.current_plan is not None:
            plan_evolution.append(
                f"{self.current_plan.plan_id}:{self.current_plan.decision.selected_action.value}:remaining={self.current_plan.remaining_executions}"
            )
            if self.current_plan.invalidation_reason:
                plan_evolution.append(f"invalidated:{self.current_plan.invalidation_reason}")
        self.history_compaction["plan_evolution"] = plan_evolution

    def history_bands(self):
        self._compact_history()
        near_events = self.activity_log[-8:]
        return {
            "current_state_summary": f"goal={self.goal} active_actions={len(self.active_actions)} plan={getattr(self.current_plan, 'plan_id', None)}",
            "near_preceding_events": near_events,
            "recent_history_summary": self.history_compaction["recent_history_summary"],
            "recent_plan_history": list(self.history_compaction["plan_evolution"]),
        }

    def _plan_trigger_reason(self, sim_state, environment):
        now = sim_state.time
        phase_name = (environment.get_current_phase() or {}).get("name")
        phase_profile = sim_state.brain_context_builder._phase_profile(environment)
        phase_stage = phase_profile.get("stage", "execution")
        info_count = len(self.mental_model["information"])
        knowledge_count = len(self.mental_model["knowledge"].rules)
        build_readiness = self._build_readiness_score()
        build_blockers = self._build_readiness_blockers(environment, sim_state=sim_state)
        team_updates = len(sim_state.team_knowledge_manager.recent_updates)
        recent_log = " ".join(self.activity_log[-4:]).lower()

        if self.current_plan is None:
            reason = "no_active_plan"
        elif self.current_plan.remaining_executions <= 0:
            reason = "plan_completed"
        elif self.current_plan.invalidation_reason:
            reason = "plan_invalidated"
        elif (phase_name != self.last_phase_name and self.last_phase_name is not None) or phase_stage != self.last_phase_stage:
            reason = "phase_transition"
        elif info_count > self.last_info_count or knowledge_count > self.last_knowledge_count:
            reason = "new_dik_acquired"
        elif "mismatch with construction" in recent_log:
            reason = "contradiction_detected"
        elif "blocked while moving" in recent_log:
            reason = "path_blocked_or_stalled"
        elif team_updates > self.last_team_update_count:
            reason = "communication_update_received"
        elif build_readiness != self.last_build_readiness or build_blockers != self.last_build_blockers:
            reason = "build_readiness_changed"
        elif self.current_plan and (now - self.current_plan.created_at) >= (self.plan_expiry_s * (1.0 + self._hook_value("plan_control", "continue_current_plan", "persistence_weight", default=0.0))):
            reason = "plan_invalidated"
        elif self.current_plan and (now - self.current_plan.last_reviewed_at) >= self.plan_review_interval_s:
            reason = "periodic_reassessment"
        else:
            reason = None

        self.last_phase_name = phase_name
        self.last_phase_stage = phase_stage
        self.last_info_count = info_count
        self.last_knowledge_count = knowledge_count
        self.last_build_readiness = build_readiness
        self.last_build_blockers = list(build_blockers)
        self.last_team_update_count = team_updates
        return reason

    def _planner_decision_allowed(self, sim_state, trigger_reason):
        cfg = self.planner_cadence
        if not cfg.planner_enabled:
            return False, "planner_disabled"
        if cfg.planner_request_policy == "cadence_with_dik_integration":
            if trigger_reason and trigger_reason in {"no_active_plan", "plan_invalidated"}:
                return True, trigger_reason
            if trigger_reason == "phase_transition":
                return True, trigger_reason
            interval = max(1, int(cfg.split_mode_planning_interval_steps))
            tick = max(0, int(self.sim_step_count))
            if tick == 0 or (tick % interval == 0):
                return True, f"split_mode_cadence:{interval}"
            return False, "split_mode_cadence_not_due"

        if trigger_reason and trigger_reason in {"no_active_plan", "plan_completed", "plan_invalidated"}:
            return True, trigger_reason

        if trigger_reason and cfg.planner_trigger_mask and trigger_reason in cfg.planner_trigger_mask:
            return True, f"trigger:{trigger_reason}"

        cadence_multiplier = cfg.degraded_step_interval_multiplier if self.planner_state.get("degraded_mode") else 1.0
        steps_since = self.sim_step_count - self.last_planner_step if self.last_planner_step >= 0 else self.sim_step_count
        time_since = sim_state.time - self.last_planner_time if self.last_planner_time >= 0 else sim_state.time
        step_due = steps_since >= max(1, int(cfg.planner_interval_steps * cadence_multiplier))
        time_due = time_since >= (cfg.planner_interval_time * cadence_multiplier)
        if step_due or time_due:
            due_bits = []
            if step_due:
                due_bits.append("step_interval")
            if time_due:
                due_bits.append("time_interval")
            return True, "+".join(due_bits)
        return False, "cadence_not_due"

    def _dik_integration_trigger_reason(self, sim_state, trigger_reason):
        if self.planner_cadence.planner_request_policy != "cadence_with_dik_integration":
            return None
        if trigger_reason in {"new_dik_acquired", "communication_update_received", "contradiction_detected"}:
            return trigger_reason
        if trigger_reason == "build_readiness_changed":
            return "readiness_shift_with_epistemic_impact"
        return None

    def _dik_integration_allowed(self, sim_state, trigger_reason):
        if not trigger_reason:
            return False, "not_triggered"
        cooldown = max(1, int(self.planner_cadence.split_mode_dik_integration_cooldown_steps))
        last = int(self.dik_integration_state.get("last_completed_step", -1) or -1)
        if last >= 0 and (self.sim_step_count - last) < cooldown:
            return False, "cooldown_active"
        state = self.dik_integration_state
        held_count = len(self.mental_model["data"]) + len(self.mental_model["information"]) + len(self.mental_model["knowledge"].rules)
        team_comm_count = len(getattr(sim_state.team_knowledge_manager, "recent_updates", []))
        artifact_count = len(getattr(sim_state.team_knowledge_manager, "artifacts", {}))
        delta = max(
            0,
            held_count - int(state.get("last_sent_held_count", 0)),
            team_comm_count - int(state.get("last_sent_comm_count", 0)),
            artifact_count - int(state.get("last_sent_artifact_count", 0)),
        )
        if delta < int(self.planner_cadence.split_mode_dik_batch_threshold):
            return False, "batch_threshold_not_met"
        return True, trigger_reason

    def _refresh_goal_plan_state(self, decision, sim_state, trigger_reason, response=None):
        if response and getattr(response, "plan", None) and response.plan.ordered_goals:
            for idx, g in enumerate(response.plan.ordered_goals[:5]):
                known_task_goal = bool(self.task_model and g.goal_id and g.goal_id in self.task_model.goals)
                canonical_match = None
                if not known_task_goal and self.task_model:
                    for candidate in self.task_model.goals.values():
                        if candidate.enabled and str(candidate.label).strip().lower() == str(g.description or "").strip().lower():
                            canonical_match = candidate
                            break
                if canonical_match:
                    known_task_goal = True
                    goal_id = canonical_match.goal_id
                    source = "task_defined"
                    trust_tier = "canonical"
                else:
                    goal_id = g.goal_id if known_task_goal else None
                    source = "task_defined" if known_task_goal else "planner_proposed"
                    trust_tier = "canonical" if known_task_goal else "low"

                parent = g.parent_goal_id if known_task_goal else None
                goal_level = self.task_model.goals[goal_id].goal_level if (known_task_goal and self.task_model and goal_id in self.task_model.goals) else "support"
                rec = self._upsert_goal_record(
                    label=g.description or g.goal_id,
                    goal_id=goal_id,
                    source=source,
                    status="active" if idx == 0 else (g.status or "queued"),
                    priority=g.priority,
                    parent_goal_key=parent,
                    evidence=[f"planner_trigger={trigger_reason}", f"planner_source={g.source or source}"],
                    goal_level=goal_level,
                    goal_type="canonical" if known_task_goal else "ad_hoc",
                    trust_tier=trust_tier,
                    sim_state=sim_state,
                    reason="planner_goal_refresh",
                )
                if not known_task_goal:
                    self._upsert_goal_record(
                        label=f"adhoc_subgoal:{g.description or g.goal_id}",
                        source="planner_proposed",
                        status="candidate",
                        priority=max(0.3, g.priority * 0.7),
                        parent_goal_key=rec.goal_key,
                        evidence=["wrapped_ad_hoc_goal"],
                        goal_level="support",
                        goal_type="ad_hoc_subgoal",
                        trust_tier="low",
                        sim_state=sim_state,
                        reason="planner_adhoc_goal_wrapped",
                    )
        elif decision.goal_update:
            self._upsert_goal_record(
                label=decision.goal_update,
                source="planner_proposed",
                status="active",
                target=decision.target_id,
                evidence=[f"decision_action={decision.selected_action.value}"],
                goal_level="support",
                goal_type="ad_hoc",
                trust_tier="low",
                sim_state=sim_state,
                reason="planner_decision_goal_update",
            )

        self._update_goal_states_from_runtime(sim_state, sim_state.environment)

        next_steps = decision.next_steps or decision.plan_steps
        if next_steps:
            self.activity_log.append(f"Planner next steps ({trigger_reason}): {' -> '.join(next_steps[:3])}")

        sim_state.logger.log_event(
            sim_state.time,
            "planner_goal_plan_refresh",
            {
                "agent": self.name,
                "trigger_reason": trigger_reason,
                "goal_update": decision.goal_update,
                "plan_method_id": decision.plan_method_id,
                "next_steps": list(next_steps[:5]),
                "active_goal_count": len(self.goal_stack),
            },
        )
    def _adopt_new_plan(self, decision, trigger_reason, sim_state, response=None, trace_id=None, result_source=None, fallback_used=False):
        if self.current_plan is not None and self.current_plan.invalidation_reason is None:
            self.current_plan.invalidation_reason = f"replaced_by_{trigger_reason}"

        plan_obj = getattr(response, "plan", None)
        method_status = getattr(plan_obj, "_method_status", "unspecified") if plan_obj else "unspecified"
        method_notes = list(getattr(plan_obj, "_method_notes", [])) if plan_obj else []
        active_goal_ids = {g.get("goal_id") for g in self.goal_stack if g.get("goal_id")}
        associated_goal_ids = [
            g.goal_id
            for g in getattr(plan_obj, "ordered_goals", [])
            if getattr(g, "goal_id", None) and (not active_goal_ids or g.goal_id in active_goal_ids)
        ] if plan_obj else []

        next_plan_id = getattr(plan_obj, "plan_id", self._next_plan_id())
        if self.loop_counters.get("plan_signature") == next_plan_id:
            self.loop_counters["plan_repeats"] += 1
        else:
            self.loop_counters["plan_signature"] = next_plan_id
            self.loop_counters["plan_repeats"] = 1
        if self.loop_counters["plan_repeats"] >= 3:
            self._emit_event(sim_state, "repeated_plan_loop_detected", {"plan_id": next_plan_id, "repetition_count": self.loop_counters["plan_repeats"], "window_size": 3})

        self.current_plan = PlanRecord(
            plan_id=next_plan_id,
            decision=decision,
            created_at=sim_state.time,
            last_reviewed_at=sim_state.time,
            trigger_reason=trigger_reason,
            remaining_executions=max(12, int(getattr(plan_obj, "plan_horizon", 2)) + 3),
            ordered_goals=[g.__dict__ for g in getattr(plan_obj, "ordered_goals", [])],
            ordered_actions=[a.__dict__ for a in getattr(plan_obj, "ordered_actions", [])],
            explanation=getattr(response, "explanation", None),
            plan_method_id=getattr(plan_obj, "plan_method_id", None),
            plan_method_status=method_status,
            adoption_reason=f"trigger={trigger_reason};status={method_status}",
            validation_notes=method_notes,
            associated_goal_ids=associated_goal_ids,
        )
        self._emit_startup_once(
            sim_state,
            "initial_plan_selected",
            "initial_plan_selected",
            {
                "plan_id": self.current_plan.plan_id,
                "next_action_type": decision.selected_action.value,
                "result_source": result_source,
                "fallback_used": bool(fallback_used),
            },
        )
        self._emit_event(sim_state, "plan_adopted", {"plan_id": self.current_plan.plan_id, "plan_method_id": self.current_plan.plan_method_id, "trust_tier": method_status, "canonical_goal_matches": len([g for g in (self.current_plan.associated_goal_ids or []) if g]), "ad_hoc_goal_count": len([g for g in (self.current_plan.ordered_goals or []) if not g.get("goal_id")]), "next_action_type": decision.selected_action.value, "trace_id": trace_id, "result_source": result_source, "fallback_used": bool(fallback_used)})
        sim_state.logger.log_event(
            sim_state.time,
            "plan_method_grounding_result",
            {
                "agent": self.name,
                "plan_id": self.current_plan.plan_id,
                "plan_method_id": self.current_plan.plan_method_id,
                "plan_method_status": method_status,
                "validation_notes": list(method_notes),
                "adoption_reason": self.current_plan.adoption_reason,
            },
        )

    def _continue_cached_plan(self, sim_state, environment):
        if self.current_plan is None:
            return False
        if self.current_plan.remaining_executions <= 0:
            self.current_plan.invalidation_reason = "plan_completed"
            sim_state.logger.log_event(sim_state.time, "plan_invalidated", {"agent": self.name, "plan_id": self.current_plan.plan_id, "reason": self.current_plan.invalidation_reason, "trace_id": self.planner_state.get("trace_id")})
            return False

        active_goal_ids = {g.get("goal_id") for g in self.goal_stack if g.get("status") in {"active", "queued", "candidate"}}
        plan_goal_ids = set(self.current_plan.associated_goal_ids or [])
        if plan_goal_ids and not (plan_goal_ids & active_goal_ids):
            self.current_plan.invalidation_reason = "plan_goal_mismatch"
            if not self.startup_state.get("first_movement_started"):
                self.planner_state["startup_plan_invalidations"] = int(self.planner_state.get("startup_plan_invalidations", 0)) + 1
                self._emit_event(sim_state, "initial_plan_invalidated", {"plan_id": self.current_plan.plan_id, "reason": self.current_plan.invalidation_reason})
            sim_state.logger.log_event(sim_state.time, "plan_invalidated", {"agent": self.name, "plan_id": self.current_plan.plan_id, "reason": self.current_plan.invalidation_reason, "trace_id": self.planner_state.get("trace_id")})
            return False

        if self.current_plan.decision.selected_action in {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
            ExecutableActionType.REQUEST_ASSISTANCE,
        }:
            context = sim_state.brain_context_builder.build(sim_state, self)
            self.current_plan.decision = self._apply_policy_pivots(
                self.current_plan.decision,
                environment,
                sim_state=sim_state,
                context=context,
                pivot_origin="cached_plan",
            )

        self.current_action = self._translate_brain_decision_to_legacy_action(self.current_plan.decision, environment, sim_state=sim_state)
        self.current_plan.remaining_executions -= 1
        self.current_plan.last_reviewed_at = sim_state.time
        sim_state.logger.log_event(
            sim_state.time,
            "brain_plan_continued",
            {
                "agent": self.name,
                "plan_id": self.current_plan.plan_id,
                "remaining_executions": self.current_plan.remaining_executions,
            },
        )
        action_sig = f"{self.current_plan.plan_id}:{self.current_plan.decision.selected_action.value}:{self.current_plan.decision.target_id}"
        if self.loop_counters.get("action_signature") == action_sig:
            self.loop_counters["action_repeats"] += 1
        else:
            self.loop_counters["action_signature"] = action_sig
            self.loop_counters["action_repeats"] = 1
        if self.loop_counters["action_repeats"] >= 3:
            self._emit_event(sim_state, "repeated_action_loop_detected", {"repetition_count": self.loop_counters["action_repeats"], "window_size": 3, "plan_id": self.current_plan.plan_id, "selected_action": self.current_plan.decision.selected_action.value})
        return True

    # Policy pivots let an agent move from blocked primary goals into repair-oriented
    # subgoals without claiming the blockage is resolved.
    def _apply_policy_pivots(self, decision, environment, sim_state=None, context=None, pivot_origin="runtime"):
        """Run the recovery/regulation pivots, then enforce Pilot authority over project taskwork.

        The pivots may rewrite non-project actions (see the documented scaffold behaviours). They may not turn a decision
        into project-specific taskwork the Pilot did not choose, nor change the project or taskwork family the Pilot did
        choose: such a rewrite is rejected, reported with the proposed alternative as information, and the Pilot's own
        decision stands (and is then judged by the gate).
        """
        self._pilot_decision_anchor = decision
        result = self._apply_policy_pivots_unguarded(decision, environment, sim_state=sim_state, context=context, pivot_origin=pivot_origin)
        result = self._enforce_pilot_project_authority(result, sim_state=sim_state, pivot_origin=pivot_origin)
        return self._enforce_pilot_substantive_authority(result, sim_state=sim_state, pivot_origin=pivot_origin)

    def _enforce_pilot_substantive_authority(self, result, *, sim_state=None, pivot_origin="runtime"):
        """The Pilot's substantive action is never silently replaced by a different action.

        A rewrite of a substantive Pilot action into another action (recovery/forced pivots, post-inspect follow-ups,
        epistemic-refresh guards, redundant-artifact escape hatches, closure/commitment scaffolds, material-satisfaction
        successors) is rejected and reported with the proposed alternative as information; the Pilot's own decision stands and
        the ActionGate then executes or blocks it with a reported reason (an illegal action is blocked, not turned into another
        strategy). A fresh Pilot decision (a re-query) re-anchors, so it is not a rewrite. Same-action retargeting is
        translation, not substitution, and non-substantive Pilot choices (reassess/observe/wait) stay open to regulation.
        """
        anchor = getattr(self, "_pilot_decision_anchor", None)
        if anchor is None or result is anchor or result.selected_action == anchor.selected_action:
            return result
        if anchor.selected_action not in self._SUBSTANTIVE_PILOT_ACTIONS:
            return result
        legal = None
        gate = getattr(sim_state, "action_gate", None)
        if gate is not None:
            try:
                legal = bool(getattr(gate.evaluate(agent=self, decision=anchor, sim_state=sim_state), "legal", False))
            except Exception:
                legal = None
        self._emit_event(
            sim_state,
            "mecha_strategic_substitution_rejected",
            {
                "origin": pivot_origin,
                "pilot_action": anchor.selected_action.value,
                "pilot_target_id": anchor.target_id,
                "pilot_action_legal": legal,
                "proposed_action": result.selected_action.value,
                "proposed_target_id": result.target_id,
                "proposed_reason": str(result.reason_summary or "")[:140],
                "applied": False,
            },
        )
        return anchor

    @staticmethod
    def _same_pilot_choice(a, b):
        return (
            a.selected_action == b.selected_action
            and str(a.target_id or "") == str(b.target_id or "")
            and decision_action_args(a) == decision_action_args(b)
        )

    def _enforce_pilot_project_authority(self, result, *, sim_state=None, pivot_origin="runtime"):
        anchor = getattr(self, "_pilot_decision_anchor", None)
        if anchor is None or result is anchor or result.selected_action not in self._PILOT_STATE_MUTATING_ACTIONS:
            return result
        if self._same_pilot_choice(result, anchor):
            return result
        self._emit_event(
            sim_state,
            "mecha_project_substitution_rejected",
            {
                "origin": pivot_origin,
                "pilot_action": anchor.selected_action.value,
                "pilot_target_id": anchor.target_id,
                "proposed_action": result.selected_action.value,
                "proposed_target_id": result.target_id,
                "applied": False,
            },
        )
        return anchor

    def _apply_policy_pivots_unguarded(self, decision, environment, sim_state=None, context=None, pivot_origin="runtime"):
        context = context or (sim_state.brain_context_builder.build(sim_state, self) if sim_state is not None else None)
        rewritten = decision
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if self._startup_bootstrap_guard(decision=decision, sim_state=sim_state):
            if self._execution_lock_active_for_project():
                self._release_execution_lock(sim_state, reason="startup_bootstrap_guard")
            self._emit_event(
                sim_state,
                "startup_bootstrap_commitment_guard_bypassed",
                {
                    "origin": pivot_origin,
                    "mode": str((self.control_state or {}).get("mode") or "BOOTSTRAP"),
                    "decision_action": decision.selected_action.value,
                    "decision_target_id": decision.target_id,
                },
            )
            return rewritten
        self._maintain_execution_lock(environment, sim_state=sim_state)
        if decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION and sim_state is not None and hasattr(sim_state, "action_gate"):
            # The ActionGate (read-only) is the authority on whether this validation is legal now.
            # Generic recovery/regrounding heuristics must not replace a legal strategic Pilot choice;
            # a not-ready validation still falls through to the existing pivots and gate blocking.
            validation_gate = sim_state.action_gate.evaluate(agent=self, decision=decision, sim_state=sim_state)
            if getattr(validation_gate, "legal", False):
                self._emit_event(
                    sim_state,
                    "policy_pivot_skipped_legal_validation",
                    {"origin": pivot_origin, "project_id": getattr(validation_gate, "project_id", None), "target_id": decision.target_id},
                )
                return decision
        live_commitment, live_source_id, live_reason = self._has_live_epistemic_commitment(
            environment,
            sim_state=sim_state,
            now_ts=now_ts,
        )
        forced_pivot = str(self.progress_tracker.get("forced_pivot") or "")
        if forced_pivot and float(self.progress_tracker.get("forced_pivot_until", 0.0) or 0.0) >= now_ts:
            if decision.selected_action.value != forced_pivot:
                rewritten = BrainDecision(
                    selected_action=ExecutableActionType(forced_pivot),
                    target_id=decision.target_id,
                    target_zone=decision.target_zone,
                    goal_update="maintain_forward_progress",
                    reason_summary=f"Forced recovery pivot: {forced_pivot}",
                    confidence=max(0.7, float(decision.confidence or 0.0)),
                )
                self._emit_event(sim_state, "recovery_pivot_applied", {"origin": pivot_origin, "forced_action": forced_pivot, "from_action": decision.selected_action.value})
        if rewritten.selected_action == ExecutableActionType.CONNECT_STRUCTURES and sim_state is not None and hasattr(sim_state, "action_gate"):
            # Pilot authority: a legal explicit connection is not replaced by the house-centred support scaffold.
            if getattr(sim_state.action_gate.evaluate(agent=self, decision=rewritten, sim_state=sim_state), "legal", False):
                self._emit_event(sim_state, "policy_pivot_skipped_legal_connection", {"origin": pivot_origin, "action_args": decision_action_args(rewritten)})
                return rewritten
        closure_project_id = self._live_project_closure_commitment(environment, sim_state=sim_state)
        if closure_project_id:
            closure_owner_active = self._is_active_closure_owner(closure_project_id, environment)
            closure_locked = now_ts <= float(self.project_closure_state.get("commit_until", 0.0) or 0.0)
            closure_validation_probe = BrainDecision(
                selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                target_id=closure_project_id,
                confidence=max(0.6, float(rewritten.confidence or decision.confidence or 0.0)),
            )
            probe_blockers, _ = self._construction_action_blockers(
                closure_validation_probe,
                {
                    "type": "idle",
                    "decision_action": ExecutableActionType.VALIDATE_CONSTRUCTION.value,
                    "project_id": closure_project_id,
                },
                environment,
                sim_state=sim_state,
            )
            blocker_classification = self._classify_validation_blockers(probe_blockers)
            closure_epistemic_blocked = bool(blocker_classification["epistemic_blockers"])
            closure_guard_actions = {
                ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                ExecutableActionType.CONSULT_TEAM_ARTIFACT,
                ExecutableActionType.EXTERNALIZE_PLAN,
                ExecutableActionType.REQUEST_ASSISTANCE,
                ExecutableActionType.COMMUNICATE,
                ExecutableActionType.REASSESS_PLAN,
                ExecutableActionType.OBSERVE_ENVIRONMENT,
            }
            repair_update = None
            if closure_locked and closure_epistemic_blocked:
                repair_update = self._update_closure_repair_state(
                    closure_project_id,
                    blocker_classification["epistemic_blockers"],
                    environment,
                    sim_state=sim_state,
                    origin=pivot_origin,
                )
            pointer = self._active_closure_source_pointer(project_id=closure_project_id, sim_state=sim_state)
            pointer_target = str(pointer.get("source_id") or "") if pointer else ""
            pointer_untried = bool(pointer_target and int(pointer.get("attempt_count", 0) or 0) <= 0)
            recheck_pending = dict(self.communication_state.get("closure_recheck_pending") or {})
            recheck_active = bool(
                recheck_pending
                and str(recheck_pending.get("project_id") or "") == str(closure_project_id)
                and (not recheck_pending.get("expires_at") or float(recheck_pending.get("expires_at", 0.0) or 0.0) >= now_ts)
            )
            if recheck_pending and not recheck_active:
                self.communication_state["closure_recheck_pending"] = {}
            recheck_source_id = self._normalize_packet_name(recheck_pending.get("source_id")) if recheck_active else ""
            if (
                closure_locked
                and closure_epistemic_blocked
                and recheck_active
                and recheck_source_id
                and rewritten.selected_action != ExecutableActionType.INSPECT_INFORMATION_SOURCE
            ):
                rewritten = BrainDecision(
                    selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    target_id=recheck_source_id,
                    target_zone=decision.target_zone,
                    goal_update="closure_epistemic_repair_recheck",
                    reason_summary=f"Closure recheck commitment active; re-inspect {recheck_source_id}.",
                    confidence=max(0.79, float(rewritten.confidence or decision.confidence or 0.0)),
                )
            if (
                closure_locked
                and closure_epistemic_blocked
                and pointer_target
                and pointer_untried
                and rewritten.selected_action in {
                    ExecutableActionType.REASSESS_PLAN,
                    ExecutableActionType.CONSULT_TEAM_ARTIFACT,
                    ExecutableActionType.EXTERNALIZE_PLAN,
                    ExecutableActionType.COMMUNICATE,
                    ExecutableActionType.REQUEST_ASSISTANCE,
                    ExecutableActionType.OBSERVE_ENVIRONMENT,
                }
            ):
                self._emit_event(
                    sim_state,
                    "pointed_source_inspect_selected",
                    {
                        "project_id": closure_project_id,
                        "source_id": pointer_target,
                        "origin": pivot_origin,
                        "from_action": rewritten.selected_action.value,
                    },
                )
                rewritten = BrainDecision(
                    selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    target_id=pointer_target,
                    target_zone=decision.target_zone,
                    goal_update="closure_epistemic_repair_pointed",
                    reason_summary=f"Closure pointed-source obligation active; inspect {pointer_target} before broader maintenance.",
                    confidence=max(0.82, float(rewritten.confidence or decision.confidence or 0.0)),
                )
            if (
                closure_locked
                and closure_epistemic_blocked
                and pointer_target
                and rewritten.selected_action in {
                    ExecutableActionType.CONSULT_TEAM_ARTIFACT,
                    ExecutableActionType.EXTERNALIZE_PLAN,
                    ExecutableActionType.COMMUNICATE,
                    ExecutableActionType.REQUEST_ASSISTANCE,
                    ExecutableActionType.OBSERVE_ENVIRONMENT,
                }
            ):
                rewritten = BrainDecision(
                    selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    target_id=pointer_target,
                    target_zone=decision.target_zone,
                    goal_update="closure_epistemic_repair",
                    reason_summary=f"Closure repair honoring active source pointer to {pointer_target}.",
                    confidence=max(0.8, float(rewritten.confidence or decision.confidence or 0.0)),
                )
            if (
                closure_locked
                and closure_epistemic_blocked
                and rewritten.selected_action in {
                    ExecutableActionType.CONSULT_TEAM_ARTIFACT,
                    ExecutableActionType.EXTERNALIZE_PLAN,
                    ExecutableActionType.COMMUNICATE,
                    ExecutableActionType.REQUEST_ASSISTANCE,
                }
                and not pointer_untried
                and self._can_attempt_verbal_plan_communication(sim_state)
            ):
                candidate_target = None
                for candidate in self._candidate_information_sources(environment, sim_state=sim_state):
                    source_id = candidate[1] if isinstance(candidate, (tuple, list)) and len(candidate) >= 2 else None
                    if not source_id:
                        continue
                    if self._is_closure_relevant_inspect_target(
                        source_id,
                        closure_project_id,
                        environment,
                        blockers=blocker_classification["epistemic_blockers"],
                        sim_state=sim_state,
                    ):
                        candidate_target = source_id
                        break
                support_exhausted = bool(
                    repair_update
                    and repair_update.get("signature")
                    and self._closure_support_focus_exhausted(str(repair_update.get("signature")))
                )
                if candidate_target and (support_exhausted or (repair_update and not repair_update.get("changed"))):
                    self._emit_event(
                        sim_state,
                        "closure_repair_bridge_to_targeted_inspect",
                        {
                            "origin": pivot_origin,
                            "project_id": closure_project_id,
                            "from_action": rewritten.selected_action.value,
                            "to_action": ExecutableActionType.INSPECT_INFORMATION_SOURCE.value,
                            "target_id": candidate_target,
                            "support_exhausted": support_exhausted,
                        },
                    )
                    rewritten = BrainDecision(
                        selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                        target_id=candidate_target,
                        target_zone=decision.target_zone,
                        goal_update="closure_epistemic_repair",
                        reason_summary=f"Closure repair retargeted to blocker-relevant source {candidate_target}.",
                        confidence=max(0.78, float(rewritten.confidence or decision.confidence or 0.0)),
                    )
                elif repair_update and repair_update.get("stalled"):
                    rewritten = BrainDecision(
                        selected_action=ExecutableActionType.REASSESS_PLAN,
                        target_id=closure_project_id,
                        target_zone=decision.target_zone,
                        goal_update="closure_epistemic_repair_stalled",
                        reason_summary=f"Closure repair stalled for {closure_project_id}; reassess strategy.",
                        confidence=max(0.72, float(rewritten.confidence or decision.confidence or 0.0)),
                    )
                else:
                    self._emit_event(
                        sim_state,
                        "closure_episode_entered_epistemic_repair",
                        {
                            "origin": pivot_origin,
                            "project_id": closure_project_id,
                            "from_action": rewritten.selected_action.value,
                            "to_action": ExecutableActionType.REASSESS_PLAN.value,
                            "blockers": blocker_classification["epistemic_blockers"],
                        },
                    )
                    rewritten = BrainDecision(
                        selected_action=ExecutableActionType.REASSESS_PLAN,
                        target_id=None,
                        target_zone=decision.target_zone,
                        goal_update="closure_epistemic_repair",
                        reason_summary=f"Closure epistemic blockers for {closure_project_id}; reassess (communication is the Pilot's choice)",
                        confidence=max(0.78, float(rewritten.confidence or decision.confidence or 0.0)),
                    )
            if (
                closure_locked
                and closure_epistemic_blocked
                and rewritten.selected_action == ExecutableActionType.INSPECT_INFORMATION_SOURCE
            ):
                pointer_target = None
                pointer = self._active_closure_source_pointer(project_id=closure_project_id, sim_state=sim_state)
                if pointer and pointer.get("source_id"):
                    pointer_target = str(pointer.get("source_id") or "")
                if pointer_target:
                    rewritten = BrainDecision(
                        selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                        target_id=pointer_target,
                        target_zone=decision.target_zone,
                        goal_update="closure_epistemic_repair",
                        reason_summary=f"Closure repair honoring source pointer to {pointer_target}.",
                        confidence=max(0.76, float(rewritten.confidence or decision.confidence or 0.0)),
                    )
                target_id = rewritten.target_id
                blocker_relevant = self._is_closure_relevant_inspect_target(
                    target_id,
                    closure_project_id,
                    environment,
                    blockers=blocker_classification["epistemic_blockers"],
                    sim_state=sim_state,
                )
                if recheck_active and recheck_source_id and str(target_id or "") == str(recheck_source_id):
                    blocker_relevant = True
                if not blocker_relevant:
                    candidate_target = None
                    for candidate in self._candidate_information_sources(environment, sim_state=sim_state):
                        source_id = candidate[1] if isinstance(candidate, (tuple, list)) and len(candidate) >= 2 else None
                        if not source_id:
                            continue
                        if self._is_closure_relevant_inspect_target(
                            source_id,
                            closure_project_id,
                            environment,
                            blockers=blocker_classification["epistemic_blockers"],
                            sim_state=sim_state,
                        ):
                            candidate_target = source_id
                            break
                    comm_available = self._can_attempt_verbal_plan_communication(sim_state)
                    stalled_repair = bool(repair_update and repair_update.get("stalled"))
                    if closure_owner_active and (pointer_target or recheck_source_id):
                        defer_reason = "no_blocker_relevant_target_available"
                        if pointer_target and target_id and str(target_id) != str(pointer_target):
                            defer_reason = "inspected_target_not_pointed_source"
                        self._emit_event(
                            sim_state,
                            "pointed_source_obligation_deferred",
                            {
                                "project_id": closure_project_id,
                                "blocker_signature": str((pointer or {}).get("blocker_signature") or self.project_closure_state.get("repair_blocker_signature") or ""),
                                "source_id": pointer_target or recheck_source_id or target_id,
                                "reason": defer_reason,
                            },
                        )
                        if candidate_target:
                            rewritten = BrainDecision(
                                selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                                target_id=candidate_target,
                                target_zone=decision.target_zone,
                                goal_update="closure_epistemic_repair",
                                reason_summary=f"Closure owner retained inspect priority; retargeted to blocker-relevant source {candidate_target}.",
                                confidence=max(0.74, float(rewritten.confidence or decision.confidence or 0.0)),
                            )
                        else:
                            rewritten = BrainDecision(
                                selected_action=ExecutableActionType.REASSESS_PLAN,
                                target_id=closure_project_id,
                                target_zone=decision.target_zone,
                                goal_update="closure_epistemic_repair_stalled",
                                reason_summary=f"No reachable blocker-relevant inspect target for {closure_project_id}; reassess repair path.",
                                confidence=max(0.68, float(rewritten.confidence or decision.confidence or 0.0)),
                            )
                    elif comm_available:
                        rewritten = BrainDecision(
                            selected_action=ExecutableActionType.REASSESS_PLAN,
                            target_id=None,
                            target_zone=decision.target_zone,
                            goal_update="closure_epistemic_repair",
                            reason_summary=f"Closure repair suppressed non-relevant inspect ({target_id}); reassess (requesting DIK is the Pilot's choice).",
                            confidence=max(0.78, float(rewritten.confidence or decision.confidence or 0.0)),
                        )
                    elif stalled_repair:
                        rewritten = BrainDecision(
                            selected_action=ExecutableActionType.REASSESS_PLAN,
                            target_id=closure_project_id,
                            target_zone=decision.target_zone,
                            goal_update="closure_epistemic_repair_stalled",
                            reason_summary=f"Closure repair stalled for {closure_project_id}; reassess strategy.",
                            confidence=max(0.72, float(rewritten.confidence or decision.confidence or 0.0)),
                        )
                    elif candidate_target:
                        rewritten = BrainDecision(
                            selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                            target_id=candidate_target,
                            target_zone=decision.target_zone,
                            goal_update="closure_epistemic_repair",
                            reason_summary=f"Closure repair retargeted inspection to blocker-relevant source {candidate_target}.",
                            confidence=max(0.74, float(rewritten.confidence or decision.confidence or 0.0)),
                        )
                    else:
                        rewritten = BrainDecision(
                            selected_action=ExecutableActionType.REASSESS_PLAN,
                            target_id=closure_project_id,
                            target_zone=decision.target_zone,
                            goal_update="closure_epistemic_repair_stalled",
                            reason_summary=f"No blocker-relevant inspect target available for {closure_project_id}; reassess.",
                            confidence=max(0.68, float(rewritten.confidence or decision.confidence or 0.0)),
                        )
            elif closure_locked and rewritten.selected_action in closure_guard_actions and not closure_epistemic_blocked:
                self.project_closure_state["repair_mode"] = False
                self.project_closure_state["repair_blocker_signature"] = None
                self.project_closure_state["repair_unchanged_count"] = 0
                self.project_closure_state["repair_missing_rule_ids"] = []
                self._emit_event(
                    sim_state,
                    "project_closure_commitment_preserved",
                    {"origin": pivot_origin, "project_id": closure_project_id, "from_action": rewritten.selected_action.value, "to_action": ExecutableActionType.VALIDATE_CONSTRUCTION.value},
                )
                self._emit_event(
                    sim_state,
                    "closure_episode_returned_to_validation",
                    {"origin": pivot_origin, "project_id": closure_project_id, "from_action": rewritten.selected_action.value},
                )
                rewritten = BrainDecision(
                    selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                    target_id=closure_project_id,
                    target_zone=decision.target_zone,
                    goal_update="close_ready_project",
                    reason_summary=f"Closure commitment preserved for {closure_project_id}",
                    confidence=max(0.82, float(rewritten.confidence or decision.confidence or 0.0)),
                )
        teammate_closure_project_id = None
        teammate_closure_owner = None
        for project in getattr(environment.construction, "projects", {}).values():
            if not isinstance(project, dict) or str(project.get("status")) != "ready_for_validation":
                continue
            owner = str(project.get("closure_owner") or "")
            closure_status = str(project.get("closure_status") or "")
            if owner and owner != self.name and closure_status in {"assigned", "in_progress"}:
                teammate_closure_project_id = str(project.get("id") or "")
                teammate_closure_owner = owner
                break
        if teammate_closure_project_id and rewritten.selected_action in {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT,
            ExecutableActionType.EXTERNALIZE_PLAN,
        }:
            blockers = set(self._build_readiness_blockers(environment, sim_state=sim_state))
            closure_relevant_inspect = bool(
                rewritten.selected_action == ExecutableActionType.INSPECT_INFORMATION_SOURCE
                and self._is_closure_relevant_inspect_target(
                    rewritten.target_id,
                    teammate_closure_project_id,
                    environment,
                    blockers={
                        b for b in blockers
                        if str(b).startswith("missing_expected_rule:")
                        or str(b) in {"missing_validation_rule_knowledge", "insufficient_rule_knowledge"}
                    },
                    sim_state=sim_state,
                )
            )
            if not closure_relevant_inspect:
                can_specific_support = self._can_offer_blocker_specific_support(teammate_closure_project_id, environment, sim_state=sim_state)
                owner_stalled = False
                if sim_state is not None:
                    owner_agent = next((a for a in getattr(sim_state, "agents", []) if a.name == teammate_closure_owner), None)
                    if owner_agent is not None:
                        owner_ctx = sim_state.brain_context_builder.build(sim_state, owner_agent)
                        owner_project_actions = [
                            a
                            for a in list(getattr(owner_ctx, "action_affordances", []) or [])
                            if str(a.get("action_type")) in {
                                ExecutableActionType.TRANSPORT_RESOURCES.value,
                                ExecutableActionType.START_CONSTRUCTION.value,
                                ExecutableActionType.CONTINUE_CONSTRUCTION.value,
                                ExecutableActionType.VALIDATE_CONSTRUCTION.value,
                                ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION.value,
                            }
                            and str(a.get("target_id") or "") in {"", str(teammate_closure_project_id)}
                        ]
                        owner_stalled = not bool(owner_project_actions)
                # Pilot authority: a teammate's closure never replaces the Pilot's legal action (with WAIT or anything else);
                # the closure context is reported, the Pilot's choice stands.
                fallback_action = rewritten.selected_action
                if owner_stalled and not can_specific_support:
                    self._emit_event(
                        sim_state,
                        "closure_support_focus_deferred_owner_stalled",
                        {
                            "origin": pivot_origin,
                            "closure_project_id": teammate_closure_project_id,
                            "closure_owner": teammate_closure_owner,
                            "from_action": rewritten.selected_action.value,
                            "reason": "owner_has_no_executable_project_action_and_helper_has_no_specific_support",
                        },
                    )
                    fallback_action = rewritten.selected_action
                support_signature = f"{teammate_closure_project_id}|{teammate_closure_owner}|{rewritten.selected_action.value}"
                if self._closure_support_focus_exhausted(support_signature):
                    self._emit_event(
                        sim_state,
                        "closure_support_focus_skipped_exhausted",
                        {
                            "origin": pivot_origin,
                            "closure_project_id": teammate_closure_project_id,
                            "closure_owner": teammate_closure_owner,
                            "from_action": rewritten.selected_action.value,
                        },
                    )
                self._emit_event(
                    sim_state,
                    "closure_support_focus_applied",
                    {
                        "origin": pivot_origin,
                        "closure_project_id": teammate_closure_project_id,
                        "closure_owner": teammate_closure_owner,
                        "from_action": rewritten.selected_action.value,
                        "to_action": fallback_action.value,
                        "substituted": False,
                        "can_specific_support": bool(can_specific_support),
                    },
                )
                if fallback_action != rewritten.selected_action:
                    rewritten = BrainDecision(
                        selected_action=fallback_action,
                        target_id=teammate_closure_owner if fallback_action == ExecutableActionType.COMMUNICATE else None,
                        goal_update="support_active_closure",
                        reason_summary=f"Teammate closure support: suppress unrelated {decision.selected_action.value}.",
                        confidence=max(0.74, float(rewritten.confidence or decision.confidence or 0.0)),
                    )
        blocked_support_project = None
        for project in getattr(environment.construction, "projects", {}).values():
            if not isinstance(project, dict):
                continue
            status = _observed_status(project)
            # (An observed repair need no longer turns the Pilot's INSPECT/CONSULT into WAIT: acquiring the grounding a repair
            # needs is a Pilot choice, and silently replacing it would block the only route to a groundable repair.)
            if status == "ready_for_validation" and str(project.get("closure_status") or "") in {"assigned", "in_progress", "failed"}:
                blocked_support_project = str(project.get("id") or "")
                break
        if blocked_support_project and rewritten.selected_action in {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT,
            ExecutableActionType.EXTERNALIZE_PLAN,
        }:
            if (
                self.project_closure_state.get("active")
                and str(self.project_closure_state.get("project_id") or "") == str(blocked_support_project)
            ):
                blocked_support_project = None
        if blocked_support_project and rewritten.selected_action in {
            ExecutableActionType.INSPECT_INFORMATION_SOURCE,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT,
            ExecutableActionType.EXTERNALIZE_PLAN,
        }:
            can_specific_support = self._can_offer_blocker_specific_support(blocked_support_project, environment, sim_state=sim_state)
            fallback_action = rewritten.selected_action  # Pilot authority: report the support context, never replace the Pilot's action
            support_signature = f"{blocked_support_project}|blocked_support|{rewritten.selected_action.value}"
            if self._closure_support_focus_exhausted(support_signature):
                self._emit_event(
                    sim_state,
                    "closure_support_focus_skipped_exhausted",
                    {"origin": pivot_origin, "project_id": blocked_support_project, "from_action": rewritten.selected_action.value},
                )
            self._emit_event(
                sim_state,
                "blocked_project_support_pressure_applied",
                {
                    "origin": pivot_origin,
                    "project_id": blocked_support_project,
                    "from_action": rewritten.selected_action.value,
                    "to_action": fallback_action.value,
                    "substituted": False,
                    "can_specific_support": bool(can_specific_support),
                },
            )
        handoff = dict(self.post_inspect_handoff or {})
        try:
            blocker_partition = self._partition_action_blockers(self._build_readiness_blockers(environment, sim_state=sim_state))
        except Exception:
            blocker_partition = {"hard_blockers": [], "epistemic_advisories": []}
        rule_brain_runtime = self._is_rule_brain_runtime(sim_state)
        artifact_state = self.artifact_coordination_state
        if (
            artifact_state.get("escape_hatch_pending")
            and rewritten.selected_action in {ExecutableActionType.CONSULT_TEAM_ARTIFACT, ExecutableActionType.EXTERNALIZE_PLAN}
        ):
            escape_decision = self._choose_whiteboard_escape_decision(environment, sim_state=sim_state)
            self._emit_event(
                sim_state,
                "whiteboard_escape_hatch_forced",
                {
                    "origin": pivot_origin,
                    "from_action": rewritten.selected_action.value,
                    "to_action": escape_decision.selected_action.value,
                    "suppressed_artifact_id": artifact_state.get("last_suppressed_artifact_id"),
                    "suppressed_repeat_count": int(artifact_state.get("repeated_suppressed_artifact_action_count", 0) or 0),
                },
            )
            rewritten = self._non_mutating_scaffold_choice(escape_decision, reason="whiteboard escape hatch")
            artifact_state["escape_hatch_pending"] = False
        if (
            handoff.get("pending")
            and handoff.get("expires_at", 0.0) >= now_ts
            and rewritten.selected_action in {
                ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                ExecutableActionType.CONSULT_TEAM_ARTIFACT,
                ExecutableActionType.EXTERNALIZE_PLAN,
            }
        ):
            followup = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
            self.post_inspect_handoff["pending"] = False
            if followup.selected_action != rewritten.selected_action:
                same_family = rewritten.selected_action in {
                    ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    ExecutableActionType.COMMUNICATE,
                    ExecutableActionType.REQUEST_ASSISTANCE,
                } and followup.selected_action in {
                    ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                    ExecutableActionType.COMMUNICATE,
                    ExecutableActionType.REQUEST_ASSISTANCE,
                }
                self._emit_event(
                    sim_state,
                    "post_inspect_followup_preferred" if same_family else "post_inspect_followup_forced",
                    {
                        "origin": pivot_origin,
                        "from_action": rewritten.selected_action.value,
                        "to_action": followup.selected_action.value,
                        "outcome": handoff.get("outcome"),
                        "blocker_category": handoff.get("blocker_category"),
                    },
                )
                if not same_family:
                    rewritten = self._non_mutating_scaffold_choice(followup, reason="post-inspect followup")
            self._emit_event(
                sim_state,
                "post_inspect_followup_reroute_skipped",
                {
                    "origin": pivot_origin,
                    "reason": f"post_inspect:{handoff.get('outcome') or 'none'}",
                    "selected_action": rewritten.selected_action.value,
                },
            )
        if context is not None and rewritten.selected_action in {ExecutableActionType.INSPECT_INFORMATION_SOURCE, ExecutableActionType.REQUEST_ASSISTANCE}:
            readiness = context.individual_cognitive_state.get("build_readiness", {})
            epistemic = context.individual_cognitive_state.get("epistemic_sufficiency", {})
            built_state = context.world_snapshot.get("built_state", [])
            active_incomplete_projects = [item for item in built_state if item.get("state") in {"absent", "in_progress"} and float(item.get("progress", 0.0)) < 1.0]
            mismatch_signals = context.history_bands.get("semantic_plan_evolution", {}).get("unresolved_contradictions", [])
            seconds_since_dik_change = context.individual_cognitive_state.get("seconds_since_dik_change")
            recent_meaningful_epistemic_change = seconds_since_dik_change is not None and float(seconds_since_dik_change) <= 2.0 and bool(mismatch_signals)
            if readiness.get("ready_for_build") and active_incomplete_projects and not recent_meaningful_epistemic_change and float(epistemic.get("refresh_pressure", 0.0) or 0.0) < 0.45:
                sorted_affordances = sorted(context.action_affordances, key=lambda a: float(a.get("utility", 0.0)), reverse=True)
                candidate = next((c for c in sorted_affordances if c.get("action_type") in {ExecutableActionType.TRANSPORT_RESOURCES.value, ExecutableActionType.START_CONSTRUCTION.value, ExecutableActionType.CONTINUE_CONSTRUCTION.value} and c.get("start_mode") != "new_project"), None)
                if candidate is not None:
                    if not rule_brain_runtime:
                        rewritten = BrainDecision(
                            selected_action=ExecutableActionType(candidate["action_type"]),
                            target_id=candidate.get("target_id"),
                            target_zone=candidate.get("target_zone"),
                            goal_update="satisfy_build_logistics" if candidate.get("action_type") == ExecutableActionType.TRANSPORT_RESOURCES.value else "execute_build",
                            reason_summary=f"Policy pivot ({pivot_origin}): readiness unlocked productive action.",
                            confidence=max(0.8, float(decision.confidence or 0.0)),
                        )
                        self._emit_event(sim_state, "policy_pivot_applied", {"origin": pivot_origin, "kind": "post_readiness", "previous_action": decision.selected_action.value, "pivoted_to": rewritten.selected_action.value, "reason": "readiness_unlocked"})
                    if sim_state is not None:
                        rerouted = self._reroute_decision_through_rulebrain_controller(
                            context,
                            rewritten,
                            sim_state=sim_state,
                            pivot_origin=pivot_origin,
                            reason="readiness_unlocked",
                        )
                        if rerouted is not None:
                            rewritten = rerouted
                    rewritten = self._bind_project_to_decision_if_needed(
                        rewritten,
                        environment,
                        sim_state=sim_state,
                        reason="readiness_unlocked",
                    )
        if context is not None and rewritten.selected_action in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION, ExecutableActionType.TRANSPORT_RESOURCES, ExecutableActionType.VALIDATE_CONSTRUCTION, ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION}:
            epistemic = context.individual_cognitive_state.get("epistemic_sufficiency", {})
            refresh_pressure = float(epistemic.get("refresh_pressure", 0.0) or 0.0)
            role_missing = bool(epistemic.get("role_missing"))
            local_evidence = self._local_epistemic_evidence(environment, sim_state=sim_state)
            local_refresh_pressure = float(
                (0.2 if local_evidence.get("needs_source_revisit") else 0.0)
                + (0.2 if local_evidence.get("has_missing_rule_blocker") else 0.0)
                + (0.15 if local_evidence.get("recent_epistemic_request") else 0.0)
            )
            if rewritten.selected_action in {ExecutableActionType.VALIDATE_CONSTRUCTION, ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION} and (role_missing or refresh_pressure >= 0.58):
                if closure_project_id and rewritten.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
                    return rewritten
                fallback = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
                if fallback.selected_action == ExecutableActionType.INSPECT_INFORMATION_SOURCE and local_refresh_pressure >= 0.35:
                    rewritten = fallback
                    self._emit_event(sim_state, "policy_pivot_applied", {"origin": pivot_origin, "kind": "epistemic_refresh_guard", "previous_action": decision.selected_action.value, "pivoted_to": rewritten.selected_action.value, "reason": "validation_requires_fresher_grounding"})
                elif fallback.selected_action == ExecutableActionType.INSPECT_INFORMATION_SOURCE:
                    self._emit_event(sim_state, "policy_preference_applied", {"origin": pivot_origin, "kind": "epistemic_refresh_guard", "previous_action": decision.selected_action.value, "preferred_action": fallback.selected_action.value, "reason": "local_evidence_not_strong_enough_for_hard_pivot"})
            elif rewritten.selected_action in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION, ExecutableActionType.TRANSPORT_RESOURCES} and refresh_pressure >= 0.72:
                fallback = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
                if fallback.selected_action in {ExecutableActionType.INSPECT_INFORMATION_SOURCE, ExecutableActionType.VALIDATE_CONSTRUCTION} and local_refresh_pressure >= 0.4:
                    rewritten = fallback
                    self._emit_event(sim_state, "policy_pivot_applied", {"origin": pivot_origin, "kind": "stale_grounding_pressure", "previous_action": decision.selected_action.value, "pivoted_to": rewritten.selected_action.value, "reason": "refresh_assumptions_needed"})
                elif fallback.selected_action in {ExecutableActionType.INSPECT_INFORMATION_SOURCE, ExecutableActionType.VALIDATE_CONSTRUCTION}:
                    self._emit_event(sim_state, "policy_preference_applied", {"origin": pivot_origin, "kind": "stale_grounding_pressure", "previous_action": decision.selected_action.value, "preferred_action": fallback.selected_action.value, "reason": "global_refresh_pressure_without_local_evidence"})
            if blocker_partition["epistemic_advisories"] and not blocker_partition["hard_blockers"]:
                self._emit_event(
                    sim_state,
                    "policy_preference_applied",
                    {
                        "origin": pivot_origin,
                        "kind": "epistemic_advisory_only",
                        "selected_action": rewritten.selected_action.value,
                        "advisories": blocker_partition["epistemic_advisories"][:6],
                    },
                )
            if rewritten.selected_action == ExecutableActionType.TRANSPORT_RESOURCES:
                project_id = rewritten.target_id
                if not project_id or project_id not in getattr(environment.construction, "projects", {}):
                    selected = self._select_build_target(
                        environment,
                        require_readiness=False,
                        include_project=True,
                        action_type=ExecutableActionType.TRANSPORT_RESOURCES.value,
                        requested_project_id=project_id,
                        sim_state=sim_state,
                    )
                    project_id = selected.get("project_id") if isinstance(selected, dict) else None
                project = environment.construction.projects.get(project_id) if project_id else None
                # A legal transport to an unfinished capacity-unlock bridge is real work, not a "satisfied project".
                bridge_needs_transport = self._bridge_needs_transport(environment, rewritten.target_id)
                if not bridge_needs_transport and not self._project_needs_transport(project):
                    next_action = (
                        ExecutableActionType.VALIDATE_CONSTRUCTION
                        if (
                            isinstance(project, dict)
                            and str(project.get("status")) == "ready_for_validation"
                            and (
                                self._project_has_physical_build_progress(project)
                                or bool(project.get("structurally_complete", False))
                            )
                        )
                        else ExecutableActionType.REASSESS_PLAN
                    )
                    if (
                        isinstance(project, dict)
                        and self._project_materially_ready_for_build(project)
                        and self._project_has_incomplete_build_steps(project)
                    ):
                        next_action = ExecutableActionType.CONTINUE_CONSTRUCTION
                    rewritten = BrainDecision(
                        selected_action=next_action,
                        target_id=project_id if next_action in {ExecutableActionType.VALIDATE_CONSTRUCTION, ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION} else None,
                        target_zone=decision.target_zone,
                        goal_update="maintain_forward_progress",
                        reason_summary="Policy pivot: suppress transport to materially satisfied or complete project; prefer direct build continuation when ready.",
                        confidence=max(0.75, float(decision.confidence or 0.0)),
                    )
                    self._emit_event(
                        sim_state,
                        "project_transport_target_suppressed",
                        {
                            "origin": pivot_origin,
                            "project_id": project_id,
                            "status": project.get("status") if isinstance(project, dict) else None,
                            "resource_complete": bool(project.get("resource_complete", False)) if isinstance(project, dict) else None,
                            "required_resources": int(project.get("required_resources", {}).get("bricks", 0) or 0) if isinstance(project, dict) else 0,
                            "delivered_resources": int(project.get("delivered_resources", {}).get("bricks", 0) or 0) if isinstance(project, dict) else 0,
                            "next_action_hint": next_action.value,
                            "incomplete_build_steps": self._project_has_incomplete_build_steps(project) if isinstance(project, dict) else None,
                        },
                    )
        if context is not None and rewritten.selected_action in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION}:
            project_id = rewritten.target_id or self._construction_project_for_action(rewritten, {"project_id": None}, environment)
            if project_id in getattr(environment.construction, "projects", {}):
                project = environment.construction.projects.get(project_id) or {}
                required = int(project.get("required_resources", {}).get("bricks", 0) or 0)
                delivered = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
                stalled = int(self.progress_tracker.get("project_no_progress", {}).get(project_id, 0) or 0)
                if required > delivered and stalled >= 2:
                    rewritten = BrainDecision(
                        selected_action=ExecutableActionType.TRANSPORT_RESOURCES,
                        target_id=project_id,
                        target_zone=rewritten.target_zone,
                        goal_update="satisfy_build_logistics",
                        reason_summary="Logistics handoff forced: construction missing delivered resources.",
                        confidence=max(0.85, float(rewritten.confidence or 0.0)),
                    )
                    self._emit_event(sim_state, "logistics_handoff_forced", {"project_id": project_id, "required": required, "delivered": delivered, "project_no_progress_streak": stalled})
                    self._emit_event(sim_state, "construct_suppressed_due_to_missing_material_progress", {"project_id": project_id, "required": required, "delivered": delivered})
        if (
            sim_state is not None
            and rewritten.selected_action in {ExecutableActionType.COMMUNICATE, ExecutableActionType.REQUEST_ASSISTANCE}
        ):
            no_effect_streak = int((self.communication_state or {}).get("no_effect_streak", 0) or 0)
            if no_effect_streak >= 3:
                fallback = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
                if fallback.selected_action not in {ExecutableActionType.COMMUNICATE, ExecutableActionType.REQUEST_ASSISTANCE}:
                    self._emit_event(
                        sim_state,
                        "controller_pivoted_no_progress_loop",
                        {
                            "origin": pivot_origin,
                            "from_action": rewritten.selected_action.value,
                            "to_action": fallback.selected_action.value,
                            "no_effect_streak": no_effect_streak,
                        },
                    )
                    rewritten = self._non_mutating_scaffold_choice(fallback, reason="communication loop")
                    self._register_no_progress(sim_state, kind="communication_loop_detected", detail={"no_effect_streak": no_effect_streak})
        if sim_state is not None and rewritten.selected_action == ExecutableActionType.OBSERVE_ENVIRONMENT:
            observe_streak = int(self.progress_tracker.get("observe_no_effect", 0) or 0)
            if observe_streak >= 3:
                fallback = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
                if fallback.selected_action != ExecutableActionType.OBSERVE_ENVIRONMENT:
                    self._emit_event(sim_state, "observe_suppressed_due_to_no_effect_streak", {"observe_no_effect_streak": observe_streak, "pivot_to": fallback.selected_action.value})
                    rewritten = self._non_mutating_scaffold_choice(fallback, reason="observe loop")
        if rewritten.selected_action in {ExecutableActionType.CONSULT_TEAM_ARTIFACT, ExecutableActionType.EXTERNALIZE_PLAN}:
            # (Removed: a scaffold that turned a Pilot's consult into externalize_plan. Externalizing is the Pilot's choice.)
            is_redundant = self._artifact_action_is_redundant(rewritten.selected_action.value, environment, sim_state=sim_state, artifact_id="whiteboard")
            if is_redundant:
                self._record_artifact_suppression("whiteboard", sim_state=sim_state)
                evt = "artifact_consult_suppressed_redundant" if rewritten.selected_action == ExecutableActionType.CONSULT_TEAM_ARTIFACT else "artifact_externalization_suppressed_redundant"
                self._emit_event(sim_state, evt, {"origin": pivot_origin, "reason": "recent_no_novelty"})
                if self._should_force_artifact_escape_hatch("whiteboard", sim_state=sim_state):
                    self.artifact_coordination_state["escape_hatch_pending"] = True
                rewritten = self._non_mutating_scaffold_choice(
                    self._choose_whiteboard_escape_decision(environment, sim_state=sim_state), reason="redundant artifact action"
                )
        if (
            live_commitment
            and live_source_id
            and pivot_origin in {"local_refresh", "cached_plan"}
            and rewritten.selected_action != ExecutableActionType.INSPECT_INFORMATION_SOURCE
        ):
            self._emit_event(
                sim_state,
                "epistemic_commitment_preserved",
                {
                    "origin": pivot_origin,
                    "preserved_source_id": live_source_id,
                    "from_action": rewritten.selected_action.value,
                    "reason": live_reason,
                },
            )
            rewritten = BrainDecision(
                selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE,
                target_id=live_source_id,
                goal_update=decision.goal_update,
                reason_summary=f"Preserve live inspect pursuit for {live_source_id}",
                confidence=max(0.8, float(rewritten.confidence or decision.confidence or 0.0)),
            )
        rewritten = self._apply_execution_lock_bias(rewritten, environment, sim_state=sim_state)
        rewritten = self._bind_project_to_decision_if_needed(
            rewritten,
            environment,
            sim_state=sim_state,
            reason=f"{pivot_origin}_finalize",
        )
        rewritten = self._apply_metacognitive_regulation(
            rewritten,
            environment,
            sim_state=sim_state,
            context=context,
            pivot_origin=pivot_origin,
        )
        rewritten = self._apply_execution_lock_bias(rewritten, environment, sim_state=sim_state)
        rewritten = self._bind_project_to_decision_if_needed(
            rewritten,
            environment,
            sim_state=sim_state,
            reason=f"{pivot_origin}_post_regulation",
        )
        if rewritten.selected_action in {
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.TRANSPORT_RESOURCES,
        }:
            lock_project_id = rewritten.target_id
            if (
                lock_project_id
                and self._execution_lock_viable_project(environment, lock_project_id, sim_state=sim_state)
            ):
                self._start_execution_lock(
                    environment,
                    lock_project_id,
                    sim_state=sim_state,
                    reason=f"actionable_{rewritten.selected_action.value}",
                )
        if rewritten.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
            closure_target = rewritten.target_id or self._construction_project_for_action(rewritten, {"project_id": None}, environment)
            if closure_target:
                self._release_execution_lock(sim_state, reason="phase_shift_validation")
                rewritten = BrainDecision(
                    selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                    target_id=closure_target,
                    target_zone=rewritten.target_zone,
                    goal_update=rewritten.goal_update,
                    reason_summary=rewritten.reason_summary,
                    confidence=rewritten.confidence,
                )
                self._start_project_closure_commitment(
                    closure_target,
                    environment=environment,
                    sim_state=sim_state,
                    ttl_s=12.0,
                    reason=f"validate_decision_{pivot_origin}",
                )
        return rewritten

    def _reroute_decision_through_rulebrain_controller(self, context, fallback_decision, *, sim_state, pivot_origin, reason):
        """Route local pivots back through RuleBrain so method/step state remains authoritative."""
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"provider": sim_state.brain_provider}
        provider = runtime.get("provider")
        if provider is None or provider.__class__.__name__ != "RuleBrain":
            return None
        control_state = context.individual_cognitive_state.setdefault("control_state", dict(self.control_state or {}))
        method_state = dict(control_state.get("method_state") or {})
        outcomes = list(method_state.get("recent_step_outcomes", []))
        outcomes.append(
            {
                "tick": int(self.sim_step_count),
                "origin": pivot_origin,
                "reason": reason,
                "fallback_selected_action": fallback_decision.selected_action.value,
            }
        )
        method_state["recent_step_outcomes"] = outcomes[-8:]
        method_state["last_method_switch_reason"] = f"pivot:{reason}"
        control_state["method_state"] = method_state
        context.individual_cognitive_state["control_state"] = control_state
        controller_decision = self._select_decision_through_pilot_adapter(sim_state, context, f"pivot:{reason}", runtime=runtime)
        updated_control_state = context.individual_cognitive_state.get("control_state", {})
        if isinstance(updated_control_state, dict) and updated_control_state:
            self.control_state.update(updated_control_state)
            self._sync_method_state_from_control()
        self._emit_event(
            sim_state,
            "policy_pivot_rerouted_rulebrain",
            {
                "origin": pivot_origin,
                "reason": reason,
                "fallback_action": fallback_decision.selected_action.value,
                "controller_action": controller_decision.selected_action.value,
                "active_method": self.active_method_id,
                "active_step": self.active_method_step,
            },
        )
        return controller_decision

    def _run_rule_brain_controller(self, sim_state, environment, planner_reason):
        runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"provider": sim_state.brain_provider, "configured_backend": sim_state.configured_brain_backend}
        provider = runtime.get("provider")
        backend = runtime.get("configured_backend", sim_state.configured_brain_backend)
        if provider is None or (provider.__class__.__name__ != "RuleBrain" and backend != "rule_brain"):
            return False
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        startup_guard_runtime = self._startup_bootstrap_guard(sim_state=sim_state)
        if self.post_acquisition_stabilization_until and now_ts > self.post_acquisition_stabilization_until:
            self._emit_event(sim_state, "post_acquisition_stabilization_expired", {"expired_at": now_ts})
            self.post_acquisition_stabilization_until = 0.0
        intent_locked = bool(
            self.active_intent.get("intent_id")
            and now_ts < float(self.active_intent.get("min_commit_until", 0.0) or 0.0)
            and int(self.progress_tracker.get("no_progress_streak", 0) or 0) < 4
            and not startup_guard_runtime
        )
        if intent_locked and self.current_action:
            self._emit_event(sim_state, "controller_recalculation_skipped_due_to_commitment", {"intent_id": self.active_intent.get("intent_id"), "planner_reason": planner_reason})
            return True
        if now_ts < float(self.next_rulebrain_recalc_time or 0.0) and self.current_action and not startup_guard_runtime:
            self._emit_event(sim_state, "controller_recalculation_skipped_due_to_commitment", {"intent_id": self.active_intent.get("intent_id"), "planner_reason": "cadence_hold"})
            return True
        live_commitment, live_source_id, live_reason = self._has_live_epistemic_commitment(
            environment,
            sim_state=sim_state,
            now_ts=now_ts,
        )
        if live_commitment and live_source_id and self.current_action:
            self._emit_event(
                sim_state,
                "local_refresh_suppressed_due_to_live_source_pursuit",
                {
                    "planner_reason": planner_reason,
                    "source_id": live_source_id,
                    "reason": live_reason,
                },
            )
            self._emit_event(
                sim_state,
                "epistemic_commitment_preserved",
                {
                    "origin": "local_refresh",
                    "planner_reason": planner_reason,
                    "source_id": live_source_id,
                },
            )
            self.next_rulebrain_recalc_time = now_ts + float(self.rulebrain_recalc_interval_s)
            return True
        context = sim_state.brain_context_builder.build(sim_state, self)
        context.individual_cognitive_state.setdefault("control_state", dict(self.control_state or {}))
        context.individual_cognitive_state["control_state"]["post_acquisition_until"] = int(self.post_acquisition_stabilization_until)
        decision = self._select_decision_through_pilot_adapter(sim_state, context, planner_reason, runtime=runtime)
        if planner_reason in {"no_active_plan", "plan_invalidated", "plan_completed"}:
            decision = self._bind_project_to_decision_if_needed(
                decision,
                environment,
                sim_state=sim_state,
                reason="local_refresh_no_active_plan",
            )
        if self._startup_bootstrap_guard(decision=decision, sim_state=sim_state):
            # Start-up grounding is the Pilot's own behaviour (its BOOTSTRAP mode prefers inspecting the required sources). The
            # Mecha no longer rewrites a different Pilot choice into INSPECT; it only reports what the Pilot chose, and the
            # ActionGate/translation block an action that start-up grounding genuinely makes illegal, with the reason.
            pending = [s for s in self._fallback_bootstrap_required_sources() if not self._is_source_bootstrap_satisfied(s)]
            self._emit_event(
                sim_state,
                "startup_grounding_pilot_choice",
                {
                    "planner_reason": planner_reason,
                    "pilot_action": decision.selected_action.value,
                    "target_id": decision.target_id,
                    "required_sources_pending": pending,
                    "grounding_inspect": bool(decision.selected_action == ExecutableActionType.INSPECT_INFORMATION_SOURCE and decision.target_id in pending),
                    "substituted": False,
                },
            )
        decision = self._apply_policy_pivots(decision, environment, sim_state=sim_state, context=context, pivot_origin="local_refresh")
        if planner_reason == "no_active_plan":
            decision = self._no_active_plan_successor_for_materially_satisfied_project(
                decision,
                environment,
                sim_state=sim_state,
            )
            decision = self._suppress_reassess_when_project_work_available(
                decision,
                environment,
                sim_state=sim_state,
            )
            decision = self._enforce_pilot_substantive_authority(decision, sim_state=sim_state, pivot_origin="local_refresh_successor")
        updated_control_state = context.individual_cognitive_state.get("control_state", {})
        if isinstance(updated_control_state, dict) and updated_control_state:
            self.control_state.update(updated_control_state)
            self._sync_method_state_from_control()
        self.current_action = self._translate_brain_decision_to_legacy_action(decision, environment, sim_state=sim_state)
        self._note_pilot_episode_translation(sim_state)
        self.next_rulebrain_recalc_time = now_ts + float(self.rulebrain_recalc_interval_s)
        self.planner_state["deterministic_rulebrain_decision_count"] = int(self.planner_state.get("deterministic_rulebrain_decision_count", 0) or 0) + 1
        self._emit_event(sim_state, "local_policy_refresh_used", {"reason": planner_reason, "backend": backend, "selected_action": decision.selected_action.value, "control_mode": self.control_state.get("mode"), "mode_dwell_steps": self.control_state.get("mode_dwell_steps")})
        return True

    def _run_llm_pilot_controller(self, sim_state, environment, planner_reason):
        """Decision cycle for a synchronous generative Pilot (Local Ollama).

        The Pilot's choice goes through the same grounding/validation and ActionGate/translation path as every Pilot, with NO policy pivots,
        project rebinding, successor rewrites or bootstrap/fallback scaffolds in between: the Mecha neither strengthens nor substitutes the
        model's strategy. If the controller cannot produce a valid choice the failure is recorded explicitly (never replaced by RuleBrain).
        Wall-clock inference time is measured separately and does not advance simulated time."""
        from modules.ollama_pilot import ControllerFailure

        runtime = sim_state.get_agent_brain_runtime(self)
        job = getattr(self, "_llm_job", None)
        try:
            if job is not None:
                if not job["future"].done():
                    return False  # still thinking: this agent takes no decision (the simulation is held by the inference barrier)
                if getattr(sim_state, "inference_closed", False):
                    self._llm_job = None
                    return False  # the run was stopped: a late result never mutates it
                decision = self._complete_inference_job(sim_state)
            else:
                context = sim_state.brain_context_builder.build(sim_state, self)
                decision = self._select_decision_through_pilot_adapter(sim_state, context, planner_reason, runtime=runtime, allow_defer=True)
                if decision is None:
                    return False  # submitted to the worker; consumed on a later tick
        except ControllerFailure as failure:
            self._handle_controller_failure(sim_state, failure)
            return False
        self._llm_consecutive_failures = 0
        self.current_action = self._translate_brain_decision_to_legacy_action(decision, environment, sim_state=sim_state)
        self._note_pilot_episode_translation(sim_state)
        first = (self.current_action[0] if isinstance(self.current_action, list) and self.current_action else self.current_action) or {}
        sim_state.record_controller_trace({
            "kind": "translation_outcome", "request_id": getattr(self, "_last_controller_request_id", None), "agent_id": self.agent_id, "role": self.role, "sim_time": float(sim_state.time),
            "controller_type": self.controller_type_id(), "selected_action": decision.selected_action.value, "target_id": decision.target_id,
            "translated_action_type": first.get("type") if isinstance(first, dict) else None, "gate_blocked": bool(isinstance(first, dict) and first.get("blocked_action")),
            "blockers": list(first.get("blockers") or []) if isinstance(first, dict) else [],
        })
        return True

    def _handle_controller_failure(self, sim_state, failure):
        if (getattr(failure, "trace", None) or {}).get("failure_class") == "cancelled" or (getattr(sim_state, "inference_closed", False) and (getattr(failure, "trace", None) or {}).get("validation_outcome") == "cancelled"):
            # The experimenter stopped the run while this decision was waiting (for the model or for host resources). That is a stop, not a controller
            # failure: it is recorded as a cancelled decision and neither halts with a controller error nor consults any other controller.
            trace = dict(getattr(failure, "trace", {}) or {})
            trace.update(kind="ollama_decision", controller_failure=False, cancelled=True)
            sim_state.record_controller_trace(trace)
            self._emit_event(sim_state, "controller_decision_cancelled", {"controller_type": self.controller_type_id(), "validation_outcome": trace.get("validation_outcome"), "resource_wait_s": trace.get("resource_wait_s")})
            return
        full = getattr(self, "controller_spec", None).full_settings() if getattr(self, "controller_spec", None) else {}
        policy = str(full.get("failure_policy") or "stop_run")
        trace = dict(getattr(failure, "trace", {}) or {})
        self._llm_consecutive_failures = int(getattr(self, "_llm_consecutive_failures", 0) or 0) + 1
        trace.update(kind="ollama_decision", controller_failure=True, failure_policy=policy, consecutive_failures=self._llm_consecutive_failures)
        if policy == "unattended":
            limit = int(full.get("max_consecutive_failures") or 20)
            halt = trace.get("failure_class") == "outage" or self._llm_consecutive_failures >= limit
            trace["unattended_outcome"] = ("halt_outage" if trace.get("failure_class") == "outage" else "halt_consecutive_failures") if halt else "idle_one_tick"
            policy_effective = "stop_run" if halt else "idle_and_log"
        else:
            policy_effective = policy
        sim_state.record_controller_trace(trace)
        self._emit_event(sim_state, "controller_failure", {"controller_type": self.controller_type_id(), "message": str(failure), "failure_policy": policy,
                                                            "retry_count": trace.get("retry_count"), "validation_outcome": trace.get("validation_outcome"), "prompt_hash": trace.get("prompt_hash")})
        if policy_effective == "idle_and_log":
            # Explicit, configured, logged idling of THIS agent for one tick. It is not a strategy substitution by another controller.
            self.current_action = [{"type": "idle", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.WAIT.value, "controller_failure_idle": True}]
        else:
            sim_state.halt_for_controller_error(self, failure)

    def _attempt_local_rule_brain_refresh(self, sim_state, environment, planner_reason):
        """Backward-compatible alias for deterministic RuleBrain controller path."""
        return self._run_rule_brain_controller(sim_state, environment, planner_reason)

    def _validate_and_repair_validation_target_binding(self, action, environment, sim_state=None):
        if not isinstance(action, dict):
            return action
        if str(action.get("decision_action") or "") != ExecutableActionType.VALIDATE_CONSTRUCTION.value:
            return action
        project_id = str(action.get("project_id") or "").strip()
        if not project_id:
            return action
        construction = getattr(environment, "construction", None)
        if construction is None:
            return action
        project_id = construction.resolve_project_id(project_id, create_if_missing=False) or project_id
        project = (construction.projects or {}).get(project_id)
        if not isinstance(project, dict):
            return action
        expected_target = environment.get_interaction_target_position(project_id, from_position=self.position)
        expected_target_id = project_id
        expected_target_kind = "construction_project"
        old_target_id = action.get("target_id")
        old_target_kind = action.get("target_kind")
        old_target = action.get("target")
        if action.get("_validation_target_binding_checked_project_id") != project_id:
            action["_validation_target_binding_checked_project_id"] = project_id
            self._emit_event(
                sim_state,
                "validation_target_binding_checked",
                {
                    "project_id": project_id,
                    "target_id": old_target_id,
                    "target_kind": old_target_kind,
                    "target": old_target,
                },
            )
        mismatch = (
            old_target_id != expected_target_id
            or old_target_kind != expected_target_kind
            or tuple(old_target or ()) != tuple(expected_target or ())
        )
        if not mismatch:
            action.setdefault("validation_target_project_id", project_id)
            action.setdefault("target_bound", expected_target)
            if expected_target is not None:
                self.target = expected_target
            return action
        action["project_id"] = project_id
        action["target_id"] = expected_target_id
        action["target_kind"] = expected_target_kind
        action["target"] = expected_target
        action["target_bound"] = expected_target
        action["validation_target_project_id"] = project_id
        if expected_target is not None:
            self.target = expected_target
        nav = self.navigation if isinstance(self.navigation, dict) else {}
        if tuple(nav.get("path_target") or ()) != tuple(expected_target or ()):
            nav["active_path"] = []
            nav["path_target"] = None
            nav["path_index"] = 0
        reason = "target_binding_mismatch"
        if str(old_target_id or "").strip().lower() == "whiteboard":
            reason = "nonproject_artifact_target_override"
            self._emit_event(
                sim_state,
                "validation_nonproject_target_overridden",
                {
                    "project_id": project_id,
                    "old_target_id": old_target_id,
                    "old_target_kind": old_target_kind,
                    "old_target": old_target,
                    "new_target_id": expected_target_id,
                    "new_target_kind": expected_target_kind,
                    "new_target": expected_target,
                },
            )
        self._emit_event(
            sim_state,
            "validation_target_binding_repaired",
            {
                "project_id": project_id,
                "old_target_id": old_target_id,
                "old_target_kind": old_target_kind,
                "old_target": old_target,
                "new_target_id": expected_target_id,
                "new_target_kind": expected_target_kind,
                "new_target": expected_target,
                "reason": reason,
            },
        )
        return action
    # Planner-to-execution boundary: advisory brain output is converted to
    # executable legacy action dictionaries only after schema checks. Actions may
    # be downgraded/rejected here if missing targets, illegal params, or context
    # mismatches are detected.
    def _action_gate_decision_label(self, decision):
        action = getattr(decision, "selected_action", None)
        return getattr(action, "value", str(action))

    def _action_gate_reroute_labels(self, gate_result):
        return [self._action_gate_decision_label(candidate) for candidate in list(getattr(gate_result, "available_reroutes", []) or [])]

    def _log_action_gate_blocked(self, sim_state, event_type, decision, gate_result, extra=None):
        if sim_state is None or not hasattr(sim_state, "logger"):
            return
        payload = {
            "agent": self.name,
            "selected_action": self._action_gate_decision_label(decision),
            "target_id": getattr(decision, "target_id", None),
            "project_id": getattr(gate_result, "project_id", None),
            "blockers": list(getattr(gate_result, "blockers", []) or []),
            "available_reroutes": self._action_gate_reroute_labels(gate_result),
            "source": getattr(gate_result, "source", "mecha_action_gate"),
        }
        if extra:
            payload.update(extra)
        self._emit_event(sim_state, event_type, payload)

    def _translate_brain_decision_to_legacy_action(self, decision, environment, sim_state=None):
        if sim_state is not None and hasattr(sim_state, "action_gate") and not getattr(decision, "_action_gate_checked", False):
            gate_result = sim_state.action_gate.evaluate(agent=self, decision=decision, sim_state=sim_state)
            if getattr(gate_result, "legal", False):
                decision = gate_result.normalized_decision
                setattr(decision, "_action_gate_checked", True)
            else:
                self._log_action_gate_blocked(sim_state, "mecha_action_blocked", decision, gate_result)
                adapter = self._pilot_adapter_for_runtime(sim_state)
                reroute = None
                if adapter is not None and hasattr(adapter, "handle_blocked_action"):
                    reroute = adapter.handle_blocked_action(agent=self, original_decision=decision, gate_result=gate_result, sim_state=sim_state)
                if reroute is not None:
                    sim_state.logger.log_event(sim_state.time, "pilot_blocked_action_reroute_selected", {
                        "agent": self.name,
                        "pilot_id": getattr(adapter, "pilot_id", getattr(sim_state, "pilot_id", None)),
                        "original_action": self._action_gate_decision_label(decision),
                        "reroute_action": self._action_gate_decision_label(reroute),
                        "project_id": getattr(gate_result, "project_id", None),
                        "reason": getattr(reroute, "reason_summary", ""),
                    })
                    reroute_gate = sim_state.action_gate.evaluate(agent=self, decision=reroute, sim_state=sim_state)
                    if getattr(reroute_gate, "legal", False):
                        setattr(reroute_gate.normalized_decision, "_action_gate_checked", True)
                        return self._translate_brain_decision_to_legacy_action(reroute_gate.normalized_decision, environment, sim_state=sim_state)
                    self._log_action_gate_blocked(sim_state, "pilot_reroute_blocked", reroute, reroute_gate, {"original_action": self._action_gate_decision_label(decision)})
                else:
                    self._log_action_gate_blocked(sim_state, "blocked_action_observed", decision, gate_result)
                return [{"type": "idle", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.WAIT.value, "blocked_action": self._action_gate_decision_label(decision), "blockers": list(getattr(gate_result, "blockers", []) or [])}]
        # NOTE: This is still a live legacy adapter in the execution path.
        # Planner outputs are normalized to action-dict records consumed by the
        # existing simulator executor. Retain this bridge until executor cleanup.
        if not self.startup_state.get("first_productive_action_started"):
            self._emit_event(sim_state, "first_action_translation_started", {"planner_action_type": decision.selected_action.value})
        self._emit_event(sim_state, "planner_next_action_selected", {"planner_action_type": decision.selected_action.value, "plan_id": getattr(self.current_plan, "plan_id", None)})
        self._emit_event(sim_state, "executable_action_attempted", {"planner_action_type": decision.selected_action.value, "plan_id": getattr(self.current_plan, "plan_id", None)})
        if decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
            self._emit_event(
                sim_state,
                "validate_construction_selected",
                {"planner_action_type": decision.selected_action.value, "target_id": decision.target_id, "plan_id": getattr(self.current_plan, "plan_id", None)},
            )
        if self.task_model is not None:
            enabled = set(self.task_model.enabled_actions_for_role(self.role))
            if decision.selected_action.value not in enabled:
                self._emit_event(
                    sim_state,
                    "action_translation_failed",
                    {
                        "planner_action_type": decision.selected_action.value,
                        "failure_category": "illegal_action",
                        "target_id": decision.target_id,
                    },
                )
                self._emit_event(sim_state, "action_legality_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "illegal_action", "target_id": decision.target_id})
                return [{"type": "idle", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.WAIT.value}]

        mapping = {
            ExecutableActionType.MOVE_TO_TARGET: {"type": "move_to", "duration": 1.0, "priority": 1},
            ExecutableActionType.INSPECT_INFORMATION_SOURCE: {"type": "move_to", "duration": 1.0, "priority": 1},
            ExecutableActionType.COMMUNICATE: {"type": "communicate", "duration": 0.5, "priority": 1},
            ExecutableActionType.REQUEST_ASSISTANCE: {"type": "communicate", "duration": 0.5, "priority": 1},
            ExecutableActionType.MEETING: {"type": "communicate", "duration": 0.8, "priority": 1},
            ExecutableActionType.EXTERNALIZE_PLAN: {"type": "idle", "duration": 1.0, "priority": 1},
            ExecutableActionType.EXTERNALIZE_KNOWLEDGE: {"type": "idle", "duration": 1.0, "priority": 1},
            ExecutableActionType.CONSULT_TEAM_ARTIFACT: {"type": "idle", "duration": 1.0, "priority": 1},
            ExecutableActionType.TRANSPORT_RESOURCES: {"type": "transport_resources", "duration": 30.0, "priority": 1},
            ExecutableActionType.START_CONSTRUCTION: {"type": "construct", "duration": 2.0, "priority": 1},
            ExecutableActionType.CONTINUE_CONSTRUCTION: {"type": "construct", "duration": 2.0, "priority": 1},
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION: {"type": "construct", "duration": 2.0, "priority": 1},
            ExecutableActionType.VALIDATE_CONSTRUCTION: {"type": "idle", "duration": 1.0, "priority": 1},
            ExecutableActionType.CONNECT_STRUCTURES: {"type": "idle", "duration": 2.0, "priority": 1},
            ExecutableActionType.OBSERVE_ENVIRONMENT: {"type": "idle", "duration": 0.8, "priority": 1},
            ExecutableActionType.REASSESS_PLAN: {"type": "idle", "duration": 0.8, "priority": 1},
            ExecutableActionType.WAIT: {"type": "idle", "duration": 1.0, "priority": 1},
        }
        action = dict(mapping[decision.selected_action])
        action["decision_action"] = decision.selected_action.value
        if decision_action_args(decision):
            action["action_args"] = decision_action_args(decision)
        if self.task_model is not None:
            params = self.task_model.action_parameters.get(decision.selected_action.value)
            if params is not None:
                action["duration"] = params.duration_s
                action["task_parameters"] = dict(params.metadata)

        if decision.selected_action == ExecutableActionType.INSPECT_INFORMATION_SOURCE:
            handoff = dict(self.post_inspect_handoff or {})
            now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
            if handoff.get("pending") and handoff.get("expires_at", 0.0) >= now_ts:
                self.post_inspect_handoff["pending"] = False
            committed_source = self.inspect_pursuit.get("source_id")
            pilot_target = str(decision.target_id or "").strip()
            if committed_source and self._inspect_pursuit_active_for(committed_source, now_ts) and (not pilot_target or pilot_target == str(committed_source)):
                # Reuse of a live pursuit is continuation of the SAME source. It never replaces a different source the Pilot has just chosen.
                source_id = committed_source
                interaction_target = self.inspect_pursuit.get("target_position")
                self._emit_event(
                    sim_state,
                    "pursuit_reused",
                    {
                        "source_id": source_id,
                        "target": interaction_target,
                        "expires_at": self.inspect_pursuit.get("expires_at"),
                    },
                )
            else:
                source_id, interaction_target = self._resolve_inspect_target(decision, environment, sim_state=sim_state)
            if source_id is None or interaction_target is None:
                if not self.startup_state.get("first_productive_action_started"):
                    self.planner_state["startup_target_resolution_failures"] = int(self.planner_state.get("startup_target_resolution_failures", 0)) + 1
                    self._emit_event(sim_state, "first_target_resolution_failed", {"target_type": "information_source", "requested_target_id": decision.target_id})
                self._emit_event(
                    sim_state,
                    "action_translation_failed",
                    {
                        "planner_action_type": decision.selected_action.value,
                        "failure_category": "unresolved_target",
                        "target_id": decision.target_id,
                    },
                )
                if isinstance(getattr(self, "post_inspect_handoff", None), dict) and self.post_inspect_handoff.get("source_id"):
                    self._emit_event(sim_state, "post_inspect_action_translation_failed", {
                        "source_id": self.post_inspect_handoff.get("source_id"),
                        "dik_changed": bool(self.post_inspect_handoff.get("dik_changed")),
                        "readiness_changed": bool(self.post_inspect_handoff.get("readiness_changed")),
                        "selected_next_action": decision.selected_action.value,
                        "failure_category": "unresolved_target",
                        "post_inspect_blocker_category": self.post_inspect_handoff.get("blocker_category"),
                    })
                self._emit_event(sim_state, "first_action_translation_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "unresolved_target"})
                return [{"type": "idle", "duration": 1.0, "priority": 1}]
            action["target"] = interaction_target
            action["source_target_id"] = source_id
            current_source = self.inspect_session.get("source_id")
            current_state = self.inspect_session.get("state")
            if current_source == source_id and current_state in {"target_selected", "target_reached", "inspection_started", "inspection_completed", "dik_acquired", "post_inspect_derivation_attempted"}:
                self._emit_event(
                    sim_state,
                    "inspect_restarted_duplicate",
                    {
                        "source_id": source_id,
                        "duplicate_reason": "inspect_already_active",
                        "inspect_state": current_state,
                        "goal": self.goal,
                    },
                )
            elif current_source and current_source != source_id and current_state not in {"idle"}:
                self._release_source_slot(environment, source_id=current_source, emit=True, sim_state=sim_state, reason="retargeted_source")
                self._emit_event(
                    sim_state,
                    "inspect_reset",
                    {
                        "source_id": current_source,
                        "new_source_id": source_id,
                        "reason": "retargeted_source",
                        "prior_state": current_state,
                    },
                )
            self.current_inspect_target_id = source_id
            current_zone = environment.get_zone(self.position)
            next_zone = None
            target_meta = environment.interaction_targets.get(source_id)
            if isinstance(target_meta, dict):
                next_zone = target_meta.get("zone")
            if next_zone and current_zone != next_zone:
                self._emit_event(sim_state, "movement_between_knowledge_locations", {"from_zone": current_zone, "to_zone": next_zone, "source_id": source_id})
            if source_id == "Team_Info":
                self._emit_event(sim_state, "moving_to_shared_source", {"source_id": source_id, "from_zone": current_zone, "to_zone": next_zone})
            now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
            if current_source != source_id:
                self.inspect_session = {
                    "source_id": source_id,
                    "target": interaction_target,
                    "state": "target_selected",
                    "started_at": now_ts,
                    "last_updated_at": now_ts,
                    "restarts": 0,
                }
                self._emit_event(
                    sim_state,
                    "inspect_target_selected",
                    {"source_id": source_id, "target": interaction_target, "goal": self.goal},
                )
            if not self._inspect_pursuit_active_for(source_id, now_ts):
                self._commit_inspect_pursuit(
                    source_id,
                    interaction_target,
                    now_ts,
                    slot_id=self.source_access_state.get("slot_id"),
                    sim_state=sim_state,
                )
            if self.source_inspection_state.get(source_id) == "inspected":
                self._set_status(f"Source skipped due to completion: {source_id}")
            self._sync_active_intent(sim_state, action_type=decision.selected_action.value, target=source_id)
            self._emit_startup_once(sim_state, "first_productive_action_started", "first_productive_action_started", {"planner_action_type": decision.selected_action.value, "translated_action_type": action.get("type")})
            return [action]

        if decision.target_id:
            lookup_target_id = decision.target_id
            if (
                decision.selected_action in {ExecutableActionType.EXTERNALIZE_PLAN, ExecutableActionType.CONSULT_TEAM_ARTIFACT, ExecutableActionType.EXTERNALIZE_KNOWLEDGE}
                and str(lookup_target_id).strip().lower() == "team_artifact"
            ):
                lookup_target_id = "whiteboard"
            interaction_target = environment.get_interaction_target_position(lookup_target_id, from_position=self.position)
            if interaction_target is not None:
                action["target"] = interaction_target
                if lookup_target_id == "whiteboard":
                    self._emit_event(sim_state, "whiteboard_target_resolved", {"target_id": lookup_target_id, "target_position": interaction_target})
                    zone = environment.zones.get("Zone_Whiteboard", {}) if hasattr(environment, "zones") else {}
                    corners = zone.get("corners") if isinstance(zone, dict) else None
                    if corners:
                        (x1, y1), (x2, y2) = corners
                        cx = (float(x1) + float(x2)) / 2.0
                        cy = (float(y1) + float(y2)) / 2.0
                        if math.hypot(float(interaction_target[0]) - cx, float(interaction_target[1]) - cy) > 0.18:
                            self._emit_event(sim_state, "whiteboard_target_adjusted_to_reachable_point", {"target_id": lookup_target_id, "target_position": interaction_target})
            if decision.selected_action in {
                ExecutableActionType.START_CONSTRUCTION,
                ExecutableActionType.CONTINUE_CONSTRUCTION,
                ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
                ExecutableActionType.VALIDATE_CONSTRUCTION,
            }:
                action["project_id"] = decision.target_id
        if decision.selected_action == ExecutableActionType.TRANSPORT_RESOURCES:
            action["duration"] = self._scaled_duration(action.get("duration", 30.0), "transport_resources")
            exact_project = str(decision.target_id or "") in environment.construction.projects
            bridge_named = str(decision.target_id or "") == "bridge_bc"
            build_selection = None if bridge_named else self._select_build_target(
                environment,
                require_readiness=False,
                include_project=True,
                action_type=decision.selected_action.value,
                requested_project_id=decision.target_id,
                sim_state=sim_state,
                require_supplied_target=exact_project,  # an exact project is delivered to or reported blocked, never swapped
            )
            if bridge_named:
                # The Pilot named the capacity-unlock bridge: ground it as named. (A bridge is not a project dict, so the
                # project selector used to swap in some unfinished project instead.)
                action["project_id"] = "bridge_bc"
                bridge_point = environment.get_interaction_target_position("bridge_bc", from_position=self.position)
                if bridge_point is not None:
                    action["target"] = bridge_point
            if exact_project and not isinstance(build_selection, dict):
                self._emit_event(sim_state, "action_legality_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "project_does_not_need_material", "project_id": decision.target_id, "blockers": ["project_does_not_need_material"]})
                return [{"type": "idle", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.WAIT.value, "blocked_action": self._action_gate_decision_label(decision), "blockers": ["project_does_not_need_material"]}]
            if isinstance(build_selection, dict):
                action["project_id"] = build_selection.get("project_id")
                action["target"] = build_selection.get("target")
            if not action.get("project_id"):
                fallback = self._choose_post_inspect_followup_decision(environment, sim_state=sim_state)
                if fallback.selected_action in {ExecutableActionType.CONTINUE_CONSTRUCTION, ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.VALIDATE_CONSTRUCTION}:
                    self._emit_event(sim_state, "transport_pruned_materially_satisfied", {"requested_project_id": decision.target_id, "fallback_action": fallback.selected_action.value})
                    return self._translate_brain_decision_to_legacy_action(fallback, environment, sim_state=sim_state)
                rebound_project = self._acquire_project_focus_for_action(
                    environment,
                    action_type=decision.selected_action.value,
                    requested_project_id=decision.target_id,
                    sim_state=sim_state,
                    reason="translate_transport_missing_project_binding",
                )
                if rebound_project:
                    action["project_id"] = rebound_project
                    selected = self._select_build_target(
                        environment,
                        require_readiness=False,
                        include_project=True,
                        action_type=decision.selected_action.value,
                        requested_project_id=rebound_project,
                        sim_state=sim_state,
                    )
                    if isinstance(selected, dict) and selected.get("target") is not None:
                        action["target"] = selected.get("target")

        if decision.selected_action in {
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
        }:
            action["duration"] = self._scaled_duration(action["duration"], decision.selected_action.value)

        if self._is_typed_start(decision):
            typed_project_id, typed_blockers = self._commit_typed_start(decision, environment, sim_state=sim_state)
            if typed_project_id is None:
                self._record_known_gaps_from_blockers(typed_blockers, sim_state=sim_state, project_id=None)
                self._emit_event(sim_state, "execution_readiness_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "start_not_committed", "blockers": typed_blockers, "project_id": None})
                self._emit_event(sim_state, "action_legality_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "start_not_committed", "project_id": None, "blockers": typed_blockers})
                return [{"type": "idle", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.WAIT.value, "blocked_action": self._action_gate_decision_label(decision), "blockers": list(typed_blockers)}]
            action["project_id"] = typed_project_id
            target_point = environment.get_interaction_target_position(typed_project_id, from_position=self.position) or environment.get_interaction_target_position(decision.target_id, from_position=self.position)
            if target_point is not None:
                action["target"] = target_point

        if decision.selected_action in {
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
        } and action.get("project_id") not in environment.construction.projects and action.get("project_id") != "bridge_bc":
            selected = self._select_build_target(
                environment,
                require_readiness=False,
                include_project=True,
                action_type=decision.selected_action.value,
                requested_project_id=decision.target_id,
                sim_state=sim_state,
            )
            if isinstance(selected, dict):
                action["project_id"] = selected.get("project_id")
                if not action.get("target"):
                    action["target"] = selected.get("target")

        if decision.selected_action in {
            ExecutableActionType.TRANSPORT_RESOURCES,
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
        } and not action.get("project_id"):
            rebound_project = self._acquire_project_focus_for_action(
                environment,
                action_type=decision.selected_action.value,
                requested_project_id=decision.target_id,
                sim_state=sim_state,
                reason="translate_missing_project_binding_guard",
            )
            if rebound_project:
                action["project_id"] = rebound_project
            if not action.get("project_id"):
                self._emit_event(
                    sim_state,
                    "project_action_blocked_missing_binding_guard",
                    {"decision_action": decision.selected_action.value, "target_id": decision.target_id},
                )
                self._emit_event(sim_state, "planner_action_rejected_missing_requirements", {"planner_action_type": decision.selected_action.value, "failure_category": "missing_project_binding"})
                return [{
                    "type": "idle",
                    "duration": 1.0,
                    "priority": 1,
                    "decision_action": ExecutableActionType.REASSESS_PLAN.value,
                    "translation_outcome": "project_reacquisition_required",
                }]

        if decision.selected_action in {
            ExecutableActionType.START_CONSTRUCTION,
            ExecutableActionType.CONTINUE_CONSTRUCTION,
            ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION,
            ExecutableActionType.VALIDATE_CONSTRUCTION,
        }:
            blockers, project_id = self._construction_action_blockers(decision, action, environment, sim_state=sim_state)
            partitioned = self._partition_action_blockers(blockers)
            if project_id:
                action["project_id"] = project_id
            if decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
                classified = self._classify_validation_blockers(blockers)
                epistemic_blockers = list(classified.get("epistemic_blockers", []))
                non_epistemic_blockers = list(classified.get("non_epistemic_blockers", []))
                if blockers and epistemic_blockers and not non_epistemic_blockers:
                    self._record_known_gaps_from_blockers(blockers, sim_state=sim_state, project_id=project_id)
                    self._queue_project_state_communication_obligation(
                        project_id=project_id,
                        state_event="validation_blocked_epistemic",
                        sim_state=sim_state,
                        include_rules=[b.split(":", 1)[1] for b in epistemic_blockers if str(b).startswith("missing_expected_rule:")],
                        detail={"blockers": list(epistemic_blockers), "origin": "translate_validation"},
                        priority="high",
                    )
                    self._emit_event(
                        sim_state,
                        "validation_blocked_epistemic",
                        {"project_id": project_id, "blockers": blockers, "epistemic_blockers": epistemic_blockers},
                    )
                    if self.project_closure_state.get("active") and project_id and project_id == self.project_closure_state.get("project_id"):
                        repair_update = self._update_closure_repair_state(
                            project_id,
                            epistemic_blockers,
                            environment,
                            sim_state=sim_state,
                            origin="translation",
                        )
                        if not repair_update.get("stalled"):
                            self._emit_event(
                                sim_state,
                                "closure_episode_entered_epistemic_repair",
                                {"project_id": project_id, "blockers": epistemic_blockers, "origin": "translation"},
                            )
                    if self._can_attempt_verbal_plan_communication(sim_state):
                        if (
                            self.project_closure_state.get("active")
                            and project_id
                            and project_id == self.project_closure_state.get("project_id")
                            and int(self.project_closure_state.get("repair_unchanged_count", 0) or 0) >= 3
                        ):
                            return [{
                                "type": "idle",
                                "duration": 1.0,
                                "priority": 1,
                                "decision_action": ExecutableActionType.REASSESS_PLAN.value,
                                "translation_outcome": "validate_epistemic_repair_stalled",
                                "project_id": project_id,
                            }]
                        if not (
                            self.project_closure_state.get("active")
                            and project_id
                            and project_id == self.project_closure_state.get("project_id")
                            and int(self.project_closure_state.get("repair_unchanged_count", 0) or 0) >= 1
                        ):
                            self._emit_event(
                                sim_state,
                                "closure_repair_request_sent",
                                {"project_id": project_id, "blockers": epistemic_blockers, "origin": "translate_validation"},
                            )
                        self._emit_event(
                            sim_state,
                            "validate_construction_downgraded_to_communication",
                            {"project_id": project_id, "blockers": epistemic_blockers, "decision_action": decision.selected_action.value},
                        )
                        self._emit_event(sim_state, "planner_action_downgraded", {"from_action": ExecutableActionType.VALIDATE_CONSTRUCTION.value, "to_action": ExecutableActionType.COMMUNICATE.value, "project_id": project_id, "reason": "epistemic_validation_blockers"})
                        return [{
                            "type": "communicate",
                            "duration": 1.0,
                            "priority": 1,
                            "decision_action": ExecutableActionType.COMMUNICATE.value,
                            "translation_outcome": "validate_downgraded_epistemic",
                            "downgraded_from": ExecutableActionType.VALIDATE_CONSTRUCTION.value,
                            "project_id": project_id,
                        }]
                    self._emit_event(
                        sim_state,
                        "validation_blocked_epistemic",
                        {"project_id": project_id, "blockers": blockers, "reason": "epistemic_blockers_without_communication_path"},
                    )
                    if (
                        self.project_closure_state.get("active")
                        and project_id
                        and project_id == self.project_closure_state.get("project_id")
                    ):
                        return [{
                            "type": "idle",
                            "duration": 1.0,
                            "priority": 1,
                            "decision_action": ExecutableActionType.REASSESS_PLAN.value,
                            "translation_outcome": "validate_blocked_epistemic_closure_no_comm_path",
                            "project_id": project_id,
                        }]
                    return [{
                        "type": "idle",
                        "duration": 1.0,
                        "priority": 1,
                        "decision_action": ExecutableActionType.WAIT.value,
                        "translation_outcome": "validate_blocked_epistemic_no_comm_path",
                        "project_id": project_id,
                    }]
                if blockers and non_epistemic_blockers:
                    if self.project_closure_state.get("active") and project_id and project_id == self.project_closure_state.get("project_id"):
                        self.project_closure_state["repair_mode"] = False
                    self._record_known_gaps_from_blockers(blockers, sim_state=sim_state, project_id=project_id)
                    self._emit_event(
                        sim_state,
                        "validation_blocked_non_epistemic",
                        {"project_id": project_id, "blockers": blockers, "non_epistemic_blockers": non_epistemic_blockers},
                    )
                    return [{
                        "type": "idle",
                        "duration": 1.0,
                        "priority": 1,
                        "decision_action": ExecutableActionType.WAIT.value,
                        "translation_outcome": "validate_blocked_non_epistemic",
                        "project_id": project_id,
                    }]
            if blockers and partitioned["hard_blockers"]:
                self._record_known_gaps_from_blockers(blockers, sim_state=sim_state, project_id=project_id)
                self._emit_event(sim_state, "execution_readiness_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "readiness_not_unlocked", "blockers": blockers, "project_id": project_id})
                self._emit_event(sim_state, "action_legality_failed", {"planner_action_type": decision.selected_action.value, "failure_category": "readiness_not_unlocked", "project_id": project_id, "blockers": blockers})
                if decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
                    self.project_closure_state["blocked_count"] = int(self.project_closure_state.get("blocked_count", 0) or 0) + 1
                    if self.project_closure_state["blocked_count"] >= 3:
                        self._clear_project_closure_commitment(
                            sim_state=sim_state,
                            environment=environment,
                            reason="validation_readiness_blocked_threshold",
                        )
                if (
                    decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION
                    and project_id
                    and
                    any(str(b).startswith("missing_") or str(b).startswith("insufficient_") for b in blockers)
                    and self._can_attempt_verbal_plan_communication(sim_state)
                ):
                    self._emit_event(
                        sim_state,
                        "execution_readiness_blocked_requests_communication",
                        {"project_id": project_id, "blockers": blockers, "decision_action": decision.selected_action.value},
                    )
                    return [{"type": "communicate", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.COMMUNICATE.value}]
                return [{"type": "idle", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.WAIT.value}]
            elif blockers:
                self._record_known_gaps_from_blockers(blockers, sim_state=sim_state, project_id=project_id)
                self._emit_event(
                    sim_state,
                    "execution_readiness_advisory_only",
                    {
                        "planner_action_type": decision.selected_action.value,
                        "project_id": project_id,
                        "epistemic_advisories": partitioned["epistemic_advisories"],
                    },
                )
                if (
                    decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION
                    and project_id
                    and any(str(b).startswith("missing_expected_rule:") for b in blockers)
                    and self._can_attempt_verbal_plan_communication(sim_state)
                ):
                    self._emit_event(
                        sim_state,
                        "execution_readiness_blocked_requests_communication",
                        {"project_id": project_id, "blockers": blockers, "decision_action": decision.selected_action.value},
                    )
                    return [{"type": "communicate", "duration": 1.0, "priority": 1, "decision_action": ExecutableActionType.COMMUNICATE.value}]
            else:
                if self.project_closure_state.get("active") and project_id and project_id == self.project_closure_state.get("project_id"):
                    self.project_closure_state["repair_mode"] = False
                    self.project_closure_state["repair_blocker_signature"] = None
                    self.project_closure_state["repair_unchanged_count"] = 0
                    self.project_closure_state["repair_missing_rule_ids"] = []
                payload = {"planner_action_type": decision.selected_action.value, "project_id": project_id}
                goal_id = self._canonical_readiness_goal_id()
                if goal_id:
                    payload["goal_id"] = goal_id
                self._emit_event(sim_state, "execution_readiness_passed", payload)
                if decision.selected_action in {ExecutableActionType.START_CONSTRUCTION, ExecutableActionType.CONTINUE_CONSTRUCTION, ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION}:
                    self._emit_event(sim_state, "build_action_selected", {"agent": self.name, "project_id": project_id, "decision_action": decision.selected_action.value})
                if decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
                    self._emit_event(
                        sim_state,
                        "validate_construction_translated",
                        {"project_id": project_id, "translated_action_type": action.get("type"), "decision_action": decision.selected_action.value},
                    )
                    if self.project_closure_state.get("active") and project_id and project_id == self.project_closure_state.get("project_id"):
                        self._emit_event(
                            sim_state,
                            "closure_episode_returned_to_validation",
                            {"project_id": project_id, "origin": "translation"},
                        )
                if project_id and not action.get("target"):
                    resolved_target = environment.get_interaction_target_position(project_id, from_position=self.position)
                    if resolved_target is not None:
                        action["target"] = resolved_target
                if decision.selected_action == ExecutableActionType.VALIDATE_CONSTRUCTION:
                    action["target_id"] = action.get("project_id") or project_id
                    action["target_kind"] = "construction_project"
                    action = self._validate_and_repair_validation_target_binding(action, environment, sim_state=sim_state)
                    if action.get("target") is not None:
                        action["target_bound"] = action.get("target")

        if decision.selected_action == ExecutableActionType.EXTERNALIZE_KNOWLEDGE:
            action["artifact_action"] = decision.selected_action.value
            self._emit_event(sim_state, "artifact_externalization_action_selected", {"agent": self.name, "epistemic_action": "externalize_knowledge", **{k: v for k, v in decision_action_args(decision).items()}})
        if decision.selected_action in {ExecutableActionType.EXTERNALIZE_PLAN, ExecutableActionType.CONSULT_TEAM_ARTIFACT}:
            action["artifact_action"] = decision.selected_action.value
            if decision.selected_action == ExecutableActionType.EXTERNALIZE_PLAN:
                selected_project = self._select_build_target(
                    environment,
                    require_readiness=False,
                    include_project=True,
                    action_type=ExecutableActionType.START_CONSTRUCTION.value,
                    sim_state=sim_state,
                )
                if isinstance(selected_project, dict) and selected_project.get("project_id"):
                    action["project_id"] = selected_project.get("project_id")
                epistemic_action = "externalize_design_note"
                project = (getattr(environment, "construction", None) or object()).projects.get(action.get("project_id")) if getattr(environment, "construction", None) is not None else None
                if isinstance(project, dict):
                    workspace = dict(project.get("epistemic_workspace") or {})
                    covered = {str(e.get("entry_type") or "") for e in list(workspace.get("entries") or [])}
                    if "claim" not in covered:
                        epistemic_action = "externalize_claim"
                    elif "evidence" not in covered:
                        epistemic_action = "externalize_evidence"
                    elif "uncertainty" not in covered:
                        epistemic_action = "externalize_uncertainty"
                action["epistemic_action"] = epistemic_action
                self._emit_event(sim_state, "artifact_externalization_action_selected", {"agent": self.name, "project_id": action.get("project_id"), "epistemic_action": epistemic_action})
            else:
                self._emit_event(sim_state, "artifact_externalization_action_selected", {"agent": self.name, "epistemic_action": "consult_shared_artifact"})
            self._emit_event(sim_state, "moving_to_externalization_site", {"selected_next_action": decision.selected_action.value, "current_location": self.position})
        if decision.selected_action == ExecutableActionType.REQUEST_ASSISTANCE:
            action["assist_action"] = decision.selected_action.value
        if decision.selected_action == ExecutableActionType.COMMUNICATE and sim_state is not None:
            addressee = next((o for o in sim_state.agents if o is not self and o.name == str(decision.target_id or "")), None)
            if addressee is not None:
                action["recipient"] = addressee.name  # the Pilot addressed a specific teammate (e.g. a requester)
                record = self.request_ledger.open_record(addressee.name)
                if record is not None:
                    action["response_to_request"] = record["request_id"]
                    self.request_ledger.mark_selected(addressee.name)
                    self._emit_event(sim_state, "dik_response_selected", {"request_id": record["request_id"], "requester": addressee.name, "can_provide": self.request_ledger.actionable(addressee.name, self._held_tokens())[0]})
        self._sync_active_intent(sim_state, action_type=decision.selected_action.value, target=decision.target_id or action.get("project_id") or action.get("source_target_id"))

        self._emit_event(sim_state, "action_translation_succeeded", {"planner_action_type": decision.selected_action.value, "translated_action_type": action.get("type"), "target_id": decision.target_id, "target_zone": decision.target_zone})
        self._emit_event(sim_state, "planner_action_translated", {"from_action": decision.selected_action.value, "to_action_type": action.get("type"), "project_id": action.get("project_id")})
        if decision.selected_action != ExecutableActionType.INSPECT_INFORMATION_SOURCE and isinstance(getattr(self, "post_inspect_handoff", None), dict):
            self.post_inspect_handoff["pending"] = False
        if (
            decision.selected_action != ExecutableActionType.INSPECT_INFORMATION_SOURCE
            and self.inspect_pursuit.get("source_id")
        ):
            self._clear_inspect_pursuit(
                reason="non_inspect_action_selected",
                sim_state=sim_state,
                release_slot=True,
                environment=environment,
            )
        if decision.selected_action != ExecutableActionType.INSPECT_INFORMATION_SOURCE:
            self.current_inspect_target_id = None
        if action.get("type") in {"move_to", "communicate", "construct", "transport_resources"}:
            self._emit_startup_once(sim_state, "first_productive_action_started", "first_productive_action_started", {"planner_action_type": decision.selected_action.value, "translated_action_type": action.get("type")})
        return [action]

    def perceive_environment(self, sim_state):
        self_visible_range = 2.0
        for agent in sim_state.agents:
            if agent.name == self.name:
                continue
            dist = math.hypot(agent.position[0] - self.position[0], agent.position[1] - self.position[1])
            if dist <= self_visible_range:
                # Observation yields what is publicly visible (whether the teammate is moving or idle), NOT its hidden holdings.
                inferred_goal = "moving" if agent.target else "idle"
                entry = self._tom_entry(agent.name)
                entry["goals"] = [inferred_goal]
                entry["last_seen"] = sim_state.time
                entry["requested_dik_ids"] = set()  # a request is transient (cleared on the next observation, as before)

    def perform_action(self, actions):
        if not isinstance(actions, list):
            actions = [actions]

        actions = sorted(actions, key=lambda x: x.get("priority", 1), reverse=True)

        for action in actions:
            if action["type"] == "move_to":
                self.target = action["target"]
                if action.get("source_target_id"):
                    self.current_inspect_target_id = action["source_target_id"]
            elif action["type"] == "communicate":
                self.has_shared = True
                self.activity_log.append("Shared with teammates")
            elif action["type"] == "construct":
                self.activity_log.append("Building...")
            elif action["type"] == "transport_resources":
                if action.get("project_id"):
                    self.activity_log.append(f"Transporting resources to {action.get('project_id')}...")
                else:
                    self.inventory_resources["bricks"] = self.inventory_resources.get("bricks", 0) + 1
                    self.activity_log.append("Transporting resources... (+1 bricks inventory)")
            elif action["type"] == "idle":
                self.activity_log.append("Idling...")

    def absorb_packet(self, packet, accuracy=1.0, sim_state=None, source_id=None):
        source_ref = source_id or packet.get("source_id") or "unknown_source"
        accuracy_modifier = max(-0.2, min(0.2, (float(accuracy) - 1.0) * 0.35))
        dik_changed = False
        for d in packet.get("data", []):
            success, _ = self._attempt_epistemic_transition(
                hook_target="absorb_packet",
                sim_state=sim_state,
                event_payload={
                    "source_id": source_ref,
                    "element_id": d.id,
                    "element_type": "data",
                    "requested_accuracy": float(accuracy),
                },
                attempt_event="packet_absorption_attempted",
                failed_event="packet_absorption_failed",
                context_modifier=accuracy_modifier,
                retry_bonus=0.0,
            )
            if success:
                newly = d not in self.mental_model["data"]
                if self._dik_errors_active():
                    if newly:
                        self.mental_model["data"].add(d)
                    self._encode_dik_version(d.id, 0, sim_state, via="source", source=source_ref, newly_acquired=newly)
                if newly:
                    self.mental_model["data"].add(d)
                    d.acquired_by[self.name] = {"mode": "direct", "from": d.source}
                    DIK_LOG.append({
                        "time": getattr(self, "current_time", 0.0),
                        "agent": self.name,
                        "type": "Data",
                        "id": d.id,
                        "mode": "direct",
                        "from": d.source
                    })
                    self.activity_log.append(f"Absorbed data: {d.id} (from {d.source})")
                    self.last_dik_change_time = getattr(self, "current_time", 0.0)
                    dik_changed = True

        for info in packet.get("information", []):
            success, _ = self._attempt_epistemic_transition(
                hook_target="absorb_packet",
                sim_state=sim_state,
                event_payload={
                    "source_id": source_ref,
                    "element_id": info.id,
                    "element_type": "information",
                    "requested_accuracy": float(accuracy),
                },
                attempt_event="packet_absorption_attempted",
                failed_event="packet_absorption_failed",
                context_modifier=accuracy_modifier,
                retry_bonus=0.0,
            )
            if success:
                newly = info not in self.mental_model["information"]
                if self._dik_errors_active():
                    if newly:
                        self.mental_model["information"].add(info)
                    self._encode_dik_version(info.id, 0, sim_state, via="source", source=source_ref, newly_acquired=newly)
                if newly:
                    self.mental_model["information"].add(info)
                    info.acquired_by[self.name] = {"mode": "direct", "from": info.source}
                    DIK_LOG.append({
                        "time": getattr(self, "current_time", 0.0),
                        "agent": self.name,
                        "type": "Information",
                        "id": info.id,
                        "mode": "direct",
                        "from": info.source
                    })
                    self.activity_log.append(f"Absorbed info: {info.id} (from {info.source})")
                    self.last_dik_change_time = getattr(self, "current_time", 0.0)
                    dik_changed = True
        if dik_changed:
            self._trigger_epistemic_update_pipeline(sim_state=sim_state, trigger_source=source_ref)

    def move_toward(self, target, dt, environment, sim_state=None):
        nav = self.navigation
        path_mode = nav.get("path_mode", "grid_astar")
        origin = tuple(self.position)
        rounded_target = (round(float(target[0]), 4), round(float(target[1]), 4))

        def _is_active_build_target(point):
            point_key = (round(float(point[0]), 4), round(float(point[1]), 4))
            for action in self.active_actions:
                if action.get("type") not in {"construct", "transport_resources"}:
                    continue
                project_id = action.get("project_id")
                if not project_id:
                    continue
                meta = environment.interaction_targets.get(project_id, {})
                if meta.get("kind") != "build":
                    continue
                action_target = action.get("target")
                if action_target is None:
                    continue
                action_key = (round(float(action_target[0]), 4), round(float(action_target[1]), 4))
                if action_key == point_key:
                    return project_id
            return None

        def _clear_build_target_binding(project_id, point):
            point_key = (round(float(point[0]), 4), round(float(point[1]), 4))
            for action in self.active_actions:
                if action.get("project_id") != project_id:
                    continue
                action_target = action.get("target")
                if action_target is None:
                    continue
                action_key = (round(float(action_target[0]), 4), round(float(action_target[1]), 4))
                if action_key == point_key:
                    action["target"] = None
            for action in self.current_action if isinstance(self.current_action, list) else []:
                if not isinstance(action, dict) or action.get("project_id") != project_id:
                    continue
                action_target = action.get("target")
                if action_target is None:
                    continue
                action_key = (round(float(action_target[0]), 4), round(float(action_target[1]), 4))
                if action_key == point_key:
                    action["target"] = None

        def _emit(stage, extra=None):
            payload = {
                "stage": stage,
                "path_mode": path_mode,
                "current_location": self.position,
                "target_location": target,
                "retry_count": int(nav.get("retry_count", 0)),
                "ignore_agent_collision": bool(nav.get("ignore_agent_collision", True)),
            }
            if extra:
                payload.update(extra)
            self._emit_event(sim_state, stage, payload)

        def _apply_stale_inspect_recovery(target_point, arrival_count):
            source_id = self.current_inspect_target_id
            if not source_id:
                return
            inspect_target = self.inspect_pursuit.get("target_position") or self.target
            if inspect_target is None:
                return
            if math.hypot(float(inspect_target[0]) - float(target_point[0]), float(inspect_target[1]) - float(target_point[1])) > 0.25:
                return
            self.inspect_stall_counts[source_id] = int(self.inspect_stall_counts.get(source_id, 0) or 0) + 1
            memory = self.source_memory_state.setdefault(source_id, {})
            now_ts_local = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
            stall_backoff = min(30.0, 8.0 + (2.0 * float(self.inspect_stall_counts.get(source_id, 1))))
            memory["revisit_cooldown_until"] = max(float(memory.get("revisit_cooldown_until", 0.0) or 0.0), now_ts_local + stall_backoff)
            self.inspect_session = {
                "source_id": None,
                "target": None,
                "state": "idle",
                "started_at": None,
                "last_updated_at": now_ts_local,
                "restarts": 0,
            }
            self.current_inspect_target_id = None
            for action in self.active_actions:
                if action.get("source_target_id") == source_id:
                    action["source_target_id"] = None
                    action["target"] = None
            if isinstance(self.current_action, list):
                for action in self.current_action:
                    if isinstance(action, dict) and action.get("source_target_id") == source_id:
                        action["source_target_id"] = None
                        action["target"] = None
            self._release_source_slot(environment, source_id=source_id, emit=True, sim_state=sim_state, reason="target_stale_inspect_recovery")
            self._clear_inspect_pursuit(reason="target_stale_inspect_recovery", sim_state=sim_state, release_slot=False, environment=environment)
            self._emit_event(
                sim_state,
                "inspect_target_stale_recovery",
                {
                    "source_id": source_id,
                    "target": target_point,
                    "arrival_count": arrival_count,
                    "revisit_cooldown_until": memory["revisit_cooldown_until"],
                },
            )
            self.target = None

        def is_blocking_object(obj):
            obj_type = obj.get("type")
            return obj_type in {"rect", "circle", "blocked"} and not obj.get("passable", False)

        def can_occupy(point):
            blocked_by_env = any(
                environment.is_near_object(point, name, threshold=0.15)
                for name, obj in environment.objects.items()
                if is_blocking_object(obj)
            )
            if blocked_by_env:
                return False, "blocked_zone"
            if not nav.get("ignore_agent_collision", True):
                near_source_slot = False
                if self.current_inspect_target_id and hasattr(environment, "is_source_slot_context"):
                    near_source_slot = environment.is_source_slot_context(point, self.current_inspect_target_id)
                for other in getattr(environment, "agents", []):
                    if other is self:
                        continue
                    threshold = 0.1 if near_source_slot else 0.15
                    if math.hypot(point[0] - other.position[0], point[1] - other.position[1]) < threshold:
                        return False, "agent_collision_block"
            return True, None

        # Determine path freshness.
        needs_new_path = (
            not nav.get("active_path")
            or nav.get("path_target") != tuple(target)
            or nav.get("path_index", 0) >= len(nav.get("active_path", []))
        )

        if math.hypot(target[0] - self.position[0], target[1] - self.position[1]) < 0.01:
            if nav.get("last_target") is not None and tuple(target) != tuple(nav.get("last_target")):
                nav["last_blocker_category"] = "zero_distance_retarget"
                _emit("movement_blocked", {"destination": target, "blocker_category": "zero_distance_retarget"})
                self._emit_event(sim_state, "movement_failed", {"failure_category": "zero_distance_retarget", "path_mode": path_mode})
            else:
                _emit("movement_arrived", {"distance": 0.0})
                target_sig = f"{round(target[0],2)}:{round(target[1],2)}"
                arrivals = self.progress_tracker.setdefault("target_arrival_no_effect", {})
                arrivals[target_sig] = int(arrivals.get(target_sig, 0) or 0) + 1
                count = arrivals[target_sig]
                self._register_no_progress(
                    sim_state,
                    kind="movement_arrived_no_effect",
                    detail={"target": target, "arrival_count": count},
                    category="target",
                    key=target_sig,
                )
                if count >= 3:
                    self._emit_event(sim_state, "target_stale", {"target": target, "arrival_count": count})
                    _apply_stale_inspect_recovery(target, count)
                    self.target = None
            nav["last_target"] = tuple(target)
            return

        if needs_new_path:
            if nav.get("active_path") and nav.get("path_target") is not None and tuple(target) != tuple(nav.get("path_target")):
                self._emit_event(sim_state, "movement_abandoned", {"path_mode": path_mode, "previous_target": nav.get("path_target"), "new_target": target, "reason": "retargeted"})
            _emit("path_planning_started", {"origin": self.position, "destination": target})
            plan = environment.plan_path(self.position, target, mode=path_mode)
            if plan.get("status") != "ok" or not plan.get("waypoints"):
                blocker = plan.get("blocker_category", "unknown")
                build_project_id = _is_active_build_target(target)
                if blocker == "target_unreachable" and build_project_id:
                    nav["active_path"] = []
                    nav["path_target"] = None
                    nav["path_index"] = 0
                    nav["last_blocker_category"] = "planner_incompatible_target"
                    nav["retry_count"] = 0
                    nav["last_rejected_target"] = rounded_target
                    _clear_build_target_binding(build_project_id, target)
                    self.target = None
                    self.activity_log.append(
                        f"Rejected build target {target} for {build_project_id} (planner-incompatible quantized target); forcing retarget."
                    )
                    _emit(
                        "movement_blocked",
                        {
                            "blocker_category": "planner_incompatible_target",
                            "project_id": build_project_id,
                            "rejected_target": target,
                        },
                    )
                    self._emit_event(
                        sim_state,
                        "movement_failed",
                        {
                            "failure_category": "planner_incompatible_target",
                            "path_mode": path_mode,
                            "project_id": build_project_id,
                        },
                    )
                    return
                nav["retry_count"] = int(nav.get("retry_count", 0)) + 1
                if nav["retry_count"] > 1:
                    blocker = "repeated_move_retry"
                nav["last_blocker_category"] = blocker
                _emit("path_planning_failed", {"blocker_category": blocker})
                _emit("movement_blocked", {"blocker_category": blocker})
                self._emit_event(sim_state, "movement_failed", {"failure_category": blocker, "path_mode": path_mode})
                self.activity_log.append(f"Blocked while moving toward {target} ({blocker})")
                return

            nav["active_path"] = list(plan.get("waypoints") or [])
            nav["path_target"] = tuple(target)
            nav["path_index"] = 0
            nav["retry_count"] = 0
            _emit(
                "path_planning_succeeded",
                {
                    "path_length": len(nav["active_path"]),
                    "waypoint_count": len(nav["active_path"]),
                    "from_cache": bool(plan.get("from_cache")),
                },
            )
            if plan.get("from_cache"):
                _emit("path_cached_reused", {"path_length": len(nav["active_path"]), "waypoint_count": len(nav["active_path"])})

        waypoint = nav["active_path"][nav["path_index"]]
        dx, dy = waypoint[0] - self.position[0], waypoint[1] - self.position[1]
        dist = math.hypot(dx, dy)
        while dist < 0.01:
            nav["path_index"] += 1
            if nav["path_index"] >= len(nav["active_path"]):
                nav["last_arrival_position"] = tuple(self.position)
                _emit("movement_arrived", {"destination": target, "path_mode": path_mode, "path_length": len(nav["active_path"])})
                target_sig = f"{round(target[0],2)}:{round(target[1],2)}"
                arrivals = self.progress_tracker.setdefault("target_arrival_no_effect", {})
                arrivals[target_sig] = int(arrivals.get(target_sig, 0) or 0) + 1
                count = arrivals[target_sig]
                self._register_no_progress(
                    sim_state,
                    kind="movement_arrived_no_effect",
                    detail={"target": target, "arrival_count": count},
                    category="target",
                    key=target_sig,
                )
                if count >= 3:
                    self._emit_event(sim_state, "target_stale", {"target": target, "arrival_count": count})
                    _apply_stale_inspect_recovery(target, count)
                    self.target = None
                return
            waypoint = nav["active_path"][nav["path_index"]]
            dx, dy = waypoint[0] - self.position[0], waypoint[1] - self.position[1]
            dist = math.hypot(dx, dy)

        _emit("movement_started", {"origin": origin, "destination": target, "path_length": len(nav.get("active_path", [])), "waypoint_index": nav.get("path_index", 0)})
        if not self.startup_state.get("first_movement_started"):
            self._emit_startup_once(sim_state, "first_movement_started", "first_movement_started", {"destination": target, "distance": round(dist, 3)})

        angle = math.atan2(dy, dx)
        self.orientation = angle
        step = min(self.speed * dt, dist)
        new_x = self.position[0] + math.cos(angle) * step
        new_y = self.position[1] + math.sin(angle) * step
        can_move, blocker = can_occupy((new_x, new_y))

        if can_move:
            self.position = (new_x, new_y)
            nav["last_position"] = tuple(self.position)
            nav["last_target"] = tuple(target)
            self.blocked_zone_recovery["consecutive_failures"] = 0
            target_sig = f"{round(target[0],2)}:{round(target[1],2)}"
            self.progress_tracker.setdefault("target_arrival_no_effect", {}).pop(target_sig, None)
            _emit("movement_progressed", {"remaining_distance": round(max(0.0, dist - step), 3), "waypoint_index": nav.get("path_index", 0)})
            self._emit_event(sim_state, "movement_progress", {"destination": target, "remaining_distance": round(max(0.0, dist - step), 3), "path_mode": path_mode})
        else:
            nav["retry_count"] = int(nav.get("retry_count", 0)) + 1
            block_cat = blocker or "unknown"
            if nav["retry_count"] > 1:
                block_cat = "repeated_move_retry"
                self._emit_event(sim_state, "movement_retried", {"destination": target, "retry_count": nav["retry_count"], "blocker_category": block_cat, "path_mode": path_mode})
            nav["last_blocker_category"] = block_cat
            nav["active_path"] = []
            nav["path_index"] = 0
            _emit("movement_blocked", {"destination": target, "blocker_category": block_cat, "waypoint": waypoint})
            self._emit_event(sim_state, "movement_failed", {"failure_category": block_cat, "path_mode": path_mode})
            if not self.startup_state.get("left_spawn"):
                self.planner_state["startup_movement_blockers"] = int(self.planner_state.get("startup_movement_blockers", 0)) + 1
                self._emit_event(sim_state, "first_movement_blocked", {"destination": target, "blocker_category": block_cat})
            if self.current_inspect_target_id:
                self.inspect_stall_counts[self.current_inspect_target_id] = self.inspect_stall_counts.get(self.current_inspect_target_id, 0) + 1
            if block_cat == "blocked_zone":
                self._register_blocked_zone_failure(target, sim_state=sim_state, environment=environment)

        self.heart_rate += 1

    def update_physiology(self, exertion=0.0, speaking=False):
        self.heart_rate += exertion * 2
        if speaking:
            self.heart_rate += 1
            self.gsr += 0.01
            self.co2_output += 0.02
        else:
            self.gsr *= 0.95
        self.temperature += 0.005 * exertion
        self.heart_rate = max(60, min(self.heart_rate, 160))
        self.temperature = max(96.0, min(self.temperature, 101.0))
        self.co2_output = 0.04 + 0.01 * abs(self.heart_rate - 70)

    def update_knowledge(self, environment, sim_state=None):
        """Observational DIK/source bookkeeping; epistemic derivation is trigger-owned."""
        self._ensure_source_state(environment)
        if "mismatch with construction" in " ".join(self.activity_log[-6:]).lower() and self.current_inspect_target_id:
            self.mark_source_revisitable(self.current_inspect_target_id, reason="construction_mismatch")

    def update(self, dt, environment, sim_state=None, planner_lifecycle_already_polled=False):
        self.update_physiology(exertion=0.5)
        if sim_state is None:
            raise ValueError("Agent.update requires sim_state in the SimulationState-authoritative runtime")
        self.update_knowledge(environment, sim_state=sim_state)
        self.perceive_environment(sim_state)
        self._env_ref = environment
        self._sync_dik_ledger(sim_state)
        self._update_recognized_gaps(sim_state)
        self._reconcile_known_gaps(sim_state)
        self._expire_received_requests(sim_state)
        self._update_memory(sim_state)
        self.sim_step_count += 1
        self._record_team_plan_commitment_tick(sim_state)
        self._team_plan_lifecycle_tick(sim_state)
        uptake_summary, uptake_source = self._plan_uptake_candidate(sim_state)
        if uptake_summary is not None:
            self._adopt_committed_team_plan(sim_state, uptake_summary, reason="active_team_plan_requires_uptake", source=uptake_source)
        rule_brain_runtime = self._is_rule_brain_runtime(sim_state)
        sync_llm_pilot = self._is_sync_llm_pilot(sim_state)
        if not planner_lifecycle_already_polled:
            self._check_inflight_timeout(sim_state)
            if not rule_brain_runtime and not sync_llm_pilot:
                self._poll_planner_request(sim_state, environment)
            self._poll_dik_integration_request(sim_state)
        if self.pilot_episode and self.pilot_episode["status"] != "closed":
            self.pilot_episode["ticks"] += 1
            self.pilot_episode_stats["ticks"] += 1
        if self.active_actions:
            self._advance_active_actions(dt, sim_state=sim_state)
        else:
            trigger_reason = self._plan_trigger_reason(sim_state, environment)
            dik_trigger_reason = self._dik_integration_trigger_reason(sim_state, trigger_reason)
            dik_allowed, dik_reason = self._dik_integration_allowed(sim_state, dik_trigger_reason)
            if sync_llm_pilot:
                dik_allowed = False  # no LLM-driven DIK integration side channel: the controller only chooses among offered affordances
            if dik_allowed and self.dik_integration_state.get("status") != "in_flight":
                self._emit_event(sim_state, "dik_integration_invocation_requested", {"tick": self.sim_step_count, "trigger_reason": dik_reason})
                self._submit_dik_integration_request_async(sim_state, dik_reason)
            planner_allowed, planner_reason = self._planner_decision_allowed(sim_state, trigger_reason)
            if sync_llm_pilot:
                self._run_llm_pilot_controller(sim_state, environment, planner_reason or trigger_reason or "llm_pilot_tick")
            elif rule_brain_runtime:
                if self.planner_state.get("status") == "in_flight":
                    self.clear_planner_inflight_state(sim_state=sim_state, reason="rule_brain_authoritative_controller")
                if not self._run_rule_brain_controller(sim_state, environment, planner_reason or trigger_reason or "rule_brain_tick"):
                    decision = BrainDecision(selected_action=ExecutableActionType.WAIT, reason_summary="rule_brain controller unavailable", confidence=1.0)
                    self.current_action = self._translate_brain_decision_to_legacy_action(decision, environment)
            elif planner_allowed:
                cooldown_remaining = self._planner_cooldown_remaining(sim_state)
                if cooldown_remaining > 0.0:
                    self.planner_state["total_skipped_cooldown"] += 1
                    runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"config": sim_state.brain_backend_config, "configured_backend": sim_state.configured_brain_backend}
                    self._emit_event(sim_state, "planner_request_skipped_cooldown", {"reason": planner_reason, "cooldown_remaining": cooldown_remaining, "consecutive_failures": self.planner_state["consecutive_failures"], "backend": runtime.get("configured_backend", sim_state.configured_brain_backend), "model": runtime["config"].local_model})
                elif self.planner_state.get("status") == "in_flight":
                    self.planner_state["total_skipped_inflight"] += 1
                    self.planner_state["consecutive_inflight_skips"] = int(self.planner_state.get("consecutive_inflight_skips", 0)) + 1
                    runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"configured_backend": sim_state.configured_brain_backend, "effective_backend": sim_state.effective_brain_backend, "provider": sim_state.brain_provider}
                    self._emit_event(sim_state, "planner_request_skipped_inflight", {"reason": planner_reason, "request_id": self.planner_state.get("request_id"), "backend": runtime.get("configured_backend", sim_state.configured_brain_backend)})
                    stall_threshold = max(3, int(self.planner_cadence.planner_interval_steps) * 3)
                    early_window_steps = max(4, int(self.planner_cadence.planner_interval_steps) * 12)
                    if (
                        self.sim_step_count <= early_window_steps
                        and int(self.planner_state.get("consecutive_inflight_skips", 0)) >= stall_threshold
                        and int(self.planner_state.get("total_completed", 0)) == 0
                    ):
                        demoted = self._maybe_hard_demote_backend(
                            sim_state,
                            reason="early_inflight_stall",
                            activate_bootstrap=True,
                        )
                        if demoted:
                            self.clear_planner_inflight_state(sim_state=sim_state, reason="early_inflight_stall")
                        else:
                            self.clear_planner_inflight_state(sim_state=sim_state, reason="early_inflight_stall_recover")
                            self.activate_fallback_bootstrap(sim_state=sim_state, reason="early_inflight_stall")
                    if self.current_plan is None and not self.active_actions and not self.current_action:
                        if self.planner_cadence.unrestricted_local_qwen_mode:
                            self._emit_event(sim_state, "planner_waiting_on_inflight_unrestricted", {"reason": "inflight_without_plan", "request_state": self.planner_state.get("status"), "backend": runtime.get("configured_backend", sim_state.configured_brain_backend)})
                        else:
                            startup_decision = BrainDecision(selected_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE, reason_summary="startup-safe action while planner request is in flight", confidence=0.4)
                            self.current_action = self._translate_brain_decision_to_legacy_action(startup_decision, environment, sim_state=sim_state)
                            self._emit_event(sim_state, "ui_safe_fallback_used", {"reason": "inflight_without_plan", "request_state": self.planner_state.get("status"), "backend": runtime.get("configured_backend", sim_state.configured_brain_backend)})
                else:
                    pending_trace_id = self._make_planner_trace_id(f"{self.agent_id}-{self.sim_step_count}")
                    self._emit_event(sim_state, "planner_invocation_started", {"trigger_reason": planner_reason, "tick": self.sim_step_count, "current_plan_id": getattr(self.current_plan, "plan_id", None), "trace_id": pending_trace_id})
                    runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"configured_backend": sim_state.configured_brain_backend, "effective_backend": sim_state.effective_brain_backend, "provider": sim_state.brain_provider}
                    self._emit_event(sim_state, "planner_invocation_requested", {"tick": self.sim_step_count, "trigger_reason": planner_reason, "configured_backend": runtime.get("configured_backend", sim_state.configured_brain_backend), "effective_backend": runtime.get("effective_backend", sim_state.effective_brain_backend), "request_explanation": self._should_request_explanation(), "current_plan_id": getattr(self.current_plan, "plan_id", None), "current_active_goal_ids": [g.get("goal_id") for g in self.goal_stack[:6]], "trace_id": pending_trace_id})
                    self._emit_event(sim_state, "brain_provider_request_started", {"configured_backend": runtime.get("configured_backend", sim_state.configured_brain_backend), "effective_backend": runtime.get("effective_backend", sim_state.effective_brain_backend), "provider_class": runtime["provider"].__class__.__name__, "trace_id": pending_trace_id})
                    self._submit_planner_request_async(sim_state, planner_reason)
            elif self._continue_cached_plan(sim_state, environment):
                self.planner_state["stale_plan_reuse_count"] += 1
                sim_state.logger.log_event(sim_state.time, "planner_skipped_due_to_cadence", {"agent": self.name, "reason": planner_reason})
            elif self._run_rule_brain_controller(sim_state, environment, planner_reason):
                sim_state.logger.log_event(sim_state.time, "planner_skipped_local_policy_refresh", {"agent": self.name, "reason": planner_reason})
            else:
                decision = BrainDecision(selected_action=ExecutableActionType.WAIT, reason_summary="no active cached plan while planner cadence skips", confidence=1.0)
                self.current_action = self._translate_brain_decision_to_legacy_action(decision, environment)
                self.planner_state["ui_safe_fallback_count"] += 1
                runtime = sim_state.get_agent_brain_runtime(self) if hasattr(sim_state, "get_agent_brain_runtime") else {"configured_backend": sim_state.configured_brain_backend}
                self._emit_event(sim_state, "ui_safe_fallback_used", {"reason": planner_reason, "request_state": self.planner_state.get("status"), "backend": runtime.get("configured_backend", sim_state.configured_brain_backend)})
                sim_state.logger.log_event(sim_state.time, "planner_skipped_without_plan", {"agent": self.name, "reason": planner_reason})
            if not rule_brain_runtime and not sync_llm_pilot:
                bootstrap_decision = self._bootstrap_override_decision(environment, sim_state=sim_state)
                if bootstrap_decision is not None:
                    self.current_action = self._translate_brain_decision_to_legacy_action(bootstrap_decision, environment, sim_state=sim_state)
                    self._emit_event(
                        sim_state,
                        "fallback_bootstrap_action_forced",
                        {
                            "action_type": bootstrap_decision.selected_action.value,
                            "target_id": bootstrap_decision.target_id,
                            "activation_reason": self.fallback_bootstrap.get("activation_reason"),
                        },
                    )
            self._advance_active_actions(dt, sim_state=sim_state)

        self._apply_externalization_and_construction_effects(environment, sim_state, dt)
        now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
        if (now_ts - float(self.last_support_goal_update_time)) >= float(self.support_goal_update_interval_s):
            self._update_goal_states_from_runtime(sim_state, environment)
            self.last_support_goal_update_time = now_ts
        else:
            self._emit_event(
                sim_state,
                "support_goal_update_skipped_due_to_cadence",
                {
                    "next_update_in_s": round(
                        max(0.0, float(self.support_goal_update_interval_s) - (now_ts - float(self.last_support_goal_update_time))),
                        3,
                    ),
                },
            )
        if not self.startup_state.get("initial_goal_selected"):
            current = self.current_goal()
            if current:
                self._emit_startup_once(sim_state, "initial_goal_selected", "initial_goal_selected", {"goal": current.get("goal"), "goal_id": current.get("goal_id")})

        if self.target:
            self.move_toward(self.target, dt, environment, sim_state=sim_state)

        if self.current_inspect_target_id and self._controller_allows_inspect_execution():
            self._inspect_source(environment, self.current_inspect_target_id, sim_state=sim_state)
        elif self.current_inspect_target_id:
            self.current_inspect_target_id = None

        if sim_state is not None and not self.startup_state.get("left_spawn"):
            moved = math.hypot(self.position[0] - self.spawn_position[0], self.position[1] - self.spawn_position[1])
            if moved > 0.2:
                self._emit_startup_once(sim_state, "left_spawn", "agent_left_spawn", {"distance": round(moved, 3)})


    def _apply_externalization_and_construction_effects(self, environment, sim_state, dt):
        if sim_state is None:
            return

        def _build_access(project_id):
            return environment.get_interaction_access(self.position, project_id, role=self.role)

        def _build_target(project_id):
            return environment.get_interaction_target_position(project_id, from_position=self.position)

        def _pickup_candidates(material="bricks"):
            construction = getattr(environment, "construction", None)
            if construction is None:
                return []
            if material != "bricks" and hasattr(construction, "material_piles"):
                holding = set(construction.material_piles(material))
                return [(pid, tuple(construction.resource_nodes[pid].position)) for pid in sorted(holding)]
            nodes = []
            for pile in construction.resource_nodes.values():
                if int(getattr(pile, "quantity", 0) or 0) <= 0:
                    continue
                if hasattr(construction, "pile_accessible") and not construction.pile_accessible(pile.pile_id):
                    continue  # Bin B is reachable only once the bridge is built
                nodes.append((pile.pile_id, tuple(pile.position)))
            return nodes

        def _log_mutation_blocked(event_type, payload):
            payload = dict(payload or {})
            payload.setdefault("agent", self.name)
            payload.setdefault("agent_position", (round(self.position[0], 3), round(self.position[1], 3)))
            payload.setdefault("current_action_type", event_type)
            payload.setdefault("transport_state", dict(self.transport_state))
            self._emit_event(sim_state, event_type, payload)

        def _set_action_stage(action, stage, extra=None):
            action["execution_stage"] = stage
            payload = {
                "action_type": action.get("type"),
                "decision_action": action.get("decision_action"),
                "project_id": action.get("project_id"),
                "execution_stage": stage,
                "target_bound": action.get("target"),
            }
            if extra:
                payload.update(extra)
            self._emit_event(sim_state, "action_execution_stage", payload)
            if stage == "mutation_execution_succeeded":
                self._emit_event(sim_state, "action_execution_succeeded", payload)
            elif stage in {"mutation_execution_blocked", "terminally_blocked"}:
                self._emit_event(sim_state, "action_execution_failed", payload)

        def _validate_and_repair_transport_target_binding(action, *, project_id, pickup_lookup):
            state = self.transport_state
            stage = str(state.get("stage") or "pickup")
            pickup_source_id = state.get("pickup_source_id")
            current_target_position = action.get("target")
            current_target_id = action.get("target_id")
            current_target_kind = action.get("target_kind")

            expected_target_id = None
            expected_target_kind = None
            expected_target_position = None
            reason = None
            if stage == "pickup":
                expected_target_id = pickup_source_id
                expected_target_kind = "pickup"
                expected_target_position = pickup_lookup.get(pickup_source_id) if pickup_source_id else None
                if expected_target_position is None:
                    reason = "missing_pickup_source_position"
            else:
                expected_target_id = project_id
                expected_target_kind = "dropoff"
                expected_target_position = _build_target(project_id) if project_id else None
                if expected_target_position is None:
                    reason = "missing_dropoff_target_position"

            payload = {
                "agent": self.name,
                "agent_id": self.agent_id,
                "project_id": project_id,
                "stage": stage,
                "pickup_source_id": pickup_source_id,
                "current_target_id": current_target_id,
                "current_target_kind": current_target_kind,
                "current_target_position": current_target_position,
                "expected_target_id": expected_target_id,
                "expected_target_kind": expected_target_kind,
                "expected_target_position": expected_target_position,
                "repair_applied": False,
                "reason": reason or "validated",
            }

            checked_signature = (project_id, stage, pickup_source_id)
            if action.get("_transport_target_binding_checked_signature") != checked_signature:
                action["_transport_target_binding_checked_signature"] = checked_signature
                self._emit_event(sim_state, "transport_target_binding_checked", dict(payload))

            if reason is not None:
                self._emit_event(sim_state, "transport_target_binding_invariant_failed", dict(payload))
                return False

            mismatch = (
                current_target_id != expected_target_id
                or current_target_kind != expected_target_kind
                or tuple(current_target_position or ()) != tuple(expected_target_position or ())
            )
            if not mismatch:
                if self.target is None or tuple(self.target) != tuple(expected_target_position):
                    self.target = expected_target_position
                return True

            action["target"] = expected_target_position
            action["target_id"] = expected_target_id
            action["target_kind"] = expected_target_kind
            self.target = expected_target_position
            nav = self.navigation if isinstance(self.navigation, dict) else {}
            if tuple(nav.get("path_target") or ()) != tuple(expected_target_position or ()):
                nav["active_path"] = []
                nav["path_target"] = None
                nav["path_index"] = 0

            payload.update(
                {
                    "repair_applied": True,
                    "reason": "target_binding_mismatch",
                }
            )
            self._emit_event(sim_state, "transport_target_binding_repaired", dict(payload))
            if stage == "pickup":
                self._emit_event(sim_state, "transport_pickup_target_mismatch_repaired", dict(payload))
            else:
                self._emit_event(sim_state, "transport_dropoff_target_mismatch_repaired", dict(payload))
            return True

        def _location_ready(action, target_id):
            if not target_id:
                return True, {"accessible": True, "reason": "no_target_binding"}
            access = environment.get_interaction_access(self.position, target_id, role=self.role)
            if access.get("accessible"):
                if action.get("execution_stage") != "arrived":
                    _set_action_stage(action, "arrived", {"target_id": target_id})
                    self._emit_event(sim_state, "arrived_at_interaction_location", {"target_id": target_id, "decision_action": action.get("decision_action")})
                return True, access
            _set_action_stage(action, "en_route", {"target_id": target_id, "access_reason": access.get("reason")})
            return False, access

        for action in list(self.active_actions):
            if action["progress"] == 0 and action.get("execution_stage") is None:
                _set_action_stage(action, "selected")

            if action["type"] == "idle" and action.get("artifact_action") == ExecutableActionType.EXTERNALIZE_KNOWLEDGE.value:
                ready, access = _location_ready(action, "whiteboard")
                if not ready:
                    self._emit_event(sim_state, "externalization_en_route", {"target_id": "whiteboard", "access_reason": access.get("reason")})
                    continue
                action["effect_done"] = True
                _set_action_stage(action, "mutation_execution_started", {"target_id": "whiteboard"})
                entry = self._execute_knowledge_externalization(action, environment, sim_state)
                if entry is None:
                    _set_action_stage(action, "mutation_execution_blocked", {"target_id": "whiteboard", "failure_category": "knowledge_externalization_blocked"})
                else:
                    _set_action_stage(action, "mutation_execution_succeeded", {"target_id": "whiteboard", "artifact_id": "knowledge_workspace"})
                if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                    self.target = None

            if action["type"] == "idle" and action.get("artifact_action") == ExecutableActionType.EXTERNALIZE_PLAN.value:
                ready, access = _location_ready(action, "whiteboard")
                if not ready:
                    self._emit_event(sim_state, "externalization_en_route", {"target_id": "whiteboard", "access_reason": access.get("reason")})
                    continue
                action["effect_done"] = True  # the artifact effect runs once on arrival; only then may the action complete
                if self._artifact_action_is_redundant(ExecutableActionType.EXTERNALIZE_PLAN.value, environment, sim_state=sim_state, artifact_id="whiteboard"):
                    _set_action_stage(action, "mutation_execution_blocked", {"target_id": "whiteboard", "failure_category": "redundant_externalization"})
                    self._emit_event(sim_state, "artifact_externalization_suppressed_redundant", {"target_id": "whiteboard"})
                    if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                        self.target = None
                    continue
                _set_action_stage(action, "mutation_execution_started", {"target_id": "whiteboard"})
                epistemic_action = str(action.get("epistemic_action") or "externalize_design_note")
                project_id = action.get("project_id")
                artifact_id = f"whiteboard:{self.name}:{int(sim_state.time*10)}"
                rules = list(self.mental_model["knowledge"].rules)[-3:]
                fidelity = (self._hook_value("construction_fidelity", "start_construction", "fidelity_score", default=0.5) + self._trait_value("rule_accuracy")) / 2.0
                ext_signal = (
                    self._trait_value("artifact_externalization_tendency")
                    + self._hook_value("action_utility", "externalize_plan", "utility_weight", default=0.5)
                    + self._hook_value("action_utility", "start_construction", "externalization_weight", default=0.5)
                ) / 3.0
                if rules and fidelity < 0.5:
                    rules = rules[:-1]
                plan_assignments = self._build_plan_assignments(sim_state)
                plan_targets = sorted({str(a["project_target"]) for a in plan_assignments.values() if isinstance(a, dict) and a.get("project_target")}) or [str(action.get('project_id') or "active_construction")]
                plan_supersedes = (self.team_plan_state.get("adopted_plan_summary") or {}).get("plan_id") if self.team_plan_state.get("revision_due") else None
                plan_signature = (
                    tuple([str(self.goal)] if self.goal else []),
                    tuple(plan_targets),
                    json.dumps(plan_assignments, sort_keys=True, default=str),
                    tuple(sorted(str(r) for r in rules)),
                    self.role,
                )
                previous_plan = self.artifact_coordination_state.get("last_proposed_plan")
                if (
                    hasattr(sim_state.team_knowledge_manager, "propose_team_plan")
                    and previous_plan
                    and previous_plan["signature"] == plan_signature
                    and previous_plan["artifact_id"] in sim_state.team_knowledge_manager.artifacts
                    and float(sim_state.time) < float(previous_plan["expires_at"])
                ):
                    # Same goal, targets, role and evidence as this agent's still-live plan: not a new plan.
                    self.experimental_metrics["externalization_noop_duplicates"] += 1
                    self._emit_event(sim_state, "externalization_noop_duplicate_plan", {"plan_artifact_id": previous_plan["artifact_id"]})
                    _set_action_stage(action, "mutation_execution_succeeded", {"target_id": "whiteboard", "artifact_id": previous_plan["artifact_id"]})
                    self._record_plan_externalization(environment, sim_state=sim_state)
                    if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                        self.target = None
                    continue
                if hasattr(sim_state.team_knowledge_manager, "propose_team_plan"):
                    plan_id = f"{self.name}-{int(sim_state.time*10)}"
                    proposed_artifact = sim_state.team_knowledge_manager.propose_team_plan(
                        plan_id=plan_id,
                        proposed_by=self.name,
                        sim_time=sim_state.time,
                        goal_ids=[str(self.goal)] if self.goal else [],
                        goal_summary=f"{self.name} proposes next logistics/build objective",
                        trigger_reason="no_active_plan",
                        project_targets=plan_targets,
                        assignments_by_role=plan_assignments,
                        supersedes_plan_id=plan_supersedes,
                        evidence_refs=rules,
                        blocked_reasons=["no_active_plan"],
                        success_criteria=["establish coordinated project direction", "resume concrete execution"],
                        review_at=sim_state.time + 20.0,
                        expires_at=sim_state.time + max(45.0, 50.0 + (60.0 * ext_signal)),
                        supporters=[self.name],
                    )
                    if proposed_artifact is None:
                        # Single-active-plan rule: the workspace already carries a live plan that this proposal does not explicitly supersede.
                        # The competing PLAN is not posted, but what the author knows is still externalised onto the existing plan artifact.
                        contributed = self._contribute_to_live_plan_artifact(sim_state)
                        self._emit_event(sim_state, "externalization_plan_refused_active_plan", {"plan_id": plan_id, "supersedes_plan_id": plan_supersedes, "dik_contributed_to_existing_plan": contributed})
                        if contributed:
                            self.experimental_metrics["externalization_episodes"] += 1
                            self.experimental_metrics["externalized_dik_elements"] += len(contributed)
                            self.experimental_metrics["shared_artifact_contributions"] += 1
                            self._emit_event(sim_state, "knowledge_externalized", {"artifact_id": "existing_team_plan", "kind": "plan_contribution", "element_ids": list(contributed)})
                            self._emit_event(sim_state, "shared_artifact_contribution", {"artifact_id": "existing_team_plan", "kind": "plan_contribution", "element_ids": list(contributed)})
                            _set_action_stage(action, "mutation_execution_succeeded", {"target_id": "whiteboard", "artifact_id": "existing_team_plan", "contributed_dik_ids": contributed})
                            self._record_plan_externalization(environment, sim_state=sim_state)
                        else:
                            _set_action_stage(action, "mutation_execution_blocked", {"target_id": "whiteboard", "failure_category": "active_team_plan_exists"})
                        if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                            self.target = None
                        continue
                    self._note_known_plan(sim_state, sim_state.team_knowledge_manager._team_plan_summary(dict(proposed_artifact.content)), via="authored")
                    self._attach_carried_information(proposed_artifact, sim_state)
                    carried_ids = sorted(str(getattr(i, "id", i)) for i in (proposed_artifact.carried_information or []))
                    if carried_ids:  # the plan artifact also carries information the author holds: that part IS knowledge externalization
                        self.experimental_metrics["externalization_episodes"] += 1
                        self.experimental_metrics["externalized_dik_elements"] += len(carried_ids)
                        self._emit_event(sim_state, "knowledge_externalized", {"artifact_id": proposed_artifact.artifact_id, "kind": "plan_carried_information", "element_ids": carried_ids})
                    self.artifact_coordination_state["last_proposed_plan"] = {
                        "signature": plan_signature,
                        "artifact_id": getattr(proposed_artifact, "artifact_id", None),
                        "expires_at": sim_state.time + max(45.0, 50.0 + (60.0 * ext_signal)),
                    }
                    self.experimental_metrics["team_plan_proposals"] += 1
                    self.team_plan_state["revision_due"] = None
                    self._emit_event(sim_state, "team_plan_proposed", {"plan_id": plan_id, "agent_role": self.role, "assignments_by_role": plan_assignments, "project_targets": plan_targets, "supersedes_plan_id": plan_supersedes, "review_at": sim_state.time + 20.0})
                else:
                    sim_state.team_knowledge_manager.externalize_artifact(
                        artifact_id=artifact_id,
                        artifact_type="whiteboard_plan",
                        summary=f"Plan externalized by {self.name}",
                        content={"rules": rules, "goal": self.goal},
                        author=self.name,
                        sim_time=sim_state.time,
                        contributors=[self.name],
                        knowledge_summary=rules,
                        validation_state="validated" if fidelity >= 0.7 else "tentative",
                    )
                if project_id and getattr(environment, "construction", None) is not None:
                    note = f"{self.name} {epistemic_action} for {project_id}"
                    references = list(rules[:2])
                    entry_type_map = {
                        "externalize_claim": "claim",
                        "externalize_evidence": "evidence",
                        "externalize_uncertainty": "uncertainty",
                        "externalize_design_note": "design_note",
                    }
                    environment.construction.record_project_epistemic_externalization(
                        project_id,
                        entry_type=entry_type_map.get(epistemic_action, "design_note"),
                        note=note,
                        references=references,
                        actor=self.name,
                        sim_time=sim_state.time if sim_state is not None else None,
                    )
                    self._emit_event(sim_state, "project_epistemic_externalization_updated", {"agent": self.name, "project_id": project_id, "epistemic_action": epistemic_action})
                _set_action_stage(action, "mutation_execution_succeeded", {"target_id": "whiteboard", "artifact_id": artifact_id})
                self._emit_event(sim_state, "artifact_externalization_action_executed", {"agent": self.name, "project_id": project_id, "epistemic_action": epistemic_action, "artifact_id": artifact_id})
                self._record_plan_externalization(environment, sim_state=sim_state)
                if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                    self.target = None
                sim_state.logger.log_event(sim_state.time, "externalization_created", {"agent": self.name, "artifact_id": artifact_id, "type": "whiteboard_plan"})

            if action["type"] == "idle" and action.get("artifact_action") == ExecutableActionType.CONSULT_TEAM_ARTIFACT.value:
                ready, access = _location_ready(action, "whiteboard")
                if not ready:
                    self._emit_event(sim_state, "artifact_consult_en_route", {"target_id": "whiteboard", "access_reason": access.get("reason")})
                    continue
                action["effect_done"] = True  # the artifact effect runs once on arrival; only then may the action complete
                _set_action_stage(action, "mutation_execution_started", {"target_id": "whiteboard"})
                artifacts = dict(sim_state.team_knowledge_manager.artifacts or {})
                if artifacts:
                    planless_consult = self._planless_consult()
                    candidate_artifacts = list(artifacts.values())
                    if planless_consult:
                        candidate_artifacts = [
                            a for a in candidate_artifacts
                            if a.artifact_type == "team_plan"
                            and not self._in_cooldown("planless_consult_artifact", a.artifact_id, sim_state=sim_state)
                        ]
                    assessment = self._consult_assessment(environment, sim_state=sim_state)
                    _, held_info_now, _ = self._held_dik_ids()
                    exec_ctx = self._artifact_coordination_context_signature(environment, sim_state=sim_state)
                    reasons_by_id = {a.artifact_id: self._artifact_consult_reasons(a.artifact_id, a, held_info_now, exec_ctx.get("blocker_category"), str(self.goal or ""))[0] for a in candidate_artifacts}
                    useful_ids = {aid for aid, rs in reasons_by_id.items() if rs}
                    consult_pool = [a for a in candidate_artifacts if a.artifact_id in useful_ids] or candidate_artifacts
                    preferred = sorted(consult_pool, key=self._artifact_preference_key, reverse=True)[0] if consult_pool else None
                    if preferred is None:
                        _set_action_stage(
                            action,
                            "mutation_execution_blocked",
                            {"target_id": "whiteboard", "failure_category": "no_valid_team_plan_artifact"},
                        )
                        self._emit_event(
                            sim_state,
                            "artifact_consult_skipped",
                            {
                                "target_id": "whiteboard",
                                "reason": "no_valid_team_plan_artifact",
                                "planless_consult": planless_consult,
                            },
                        )
                        continue
                    preferred_reasons = list(reasons_by_id.get(preferred.artifact_id, []))
                    self._emit_event(
                        sim_state,
                        "artifact_consult_assessed",
                        {
                            "artifact_id": preferred.artifact_id,
                            "useful": bool(preferred_reasons),
                            "reasons": preferred_reasons,
                            "artifact_changed_since_consult": "artifact_changed_since_consult" in preferred_reasons,
                            "blocker_relevant": "blocker_context_changed" in preferred_reasons,
                            "goal_relevant": "goal_context_changed" in preferred_reasons,
                            "suppression_reason": None if preferred_reasons else "same_version_no_new_context",
                        },
                    )
                    if not preferred_reasons or self._artifact_action_is_redundant(ExecutableActionType.CONSULT_TEAM_ARTIFACT.value, environment, sim_state=sim_state, artifact_id=preferred.artifact_id):
                        _set_action_stage(
                            action,
                            "mutation_execution_blocked",
                            {"target_id": "whiteboard", "failure_category": "redundant_artifact_consult", "artifact_id": preferred.artifact_id},
                        )
                        self._record_artifact_suppression(preferred.artifact_id, sim_state=sim_state)
                        self._emit_event(sim_state, "artifact_consult_suppressed_redundant", {"target_id": "whiteboard", "artifact_id": preferred.artifact_id})
                        # (Removed: forcing a communication after a redundant consult. Whether to communicate is the Pilot's choice.)
                        if self._should_force_artifact_escape_hatch(preferred.artifact_id, sim_state=sim_state):
                            self.artifact_coordination_state["escape_hatch_pending"] = True
                            self._force_recovery_pivot(
                                sim_state,
                                to_action=ExecutableActionType.REASSESS_PLAN.value,
                                reason="runtime_redundant_artifact_escape_hatch",
                                ttl_s=4.0,
                            )
                        if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                            self.target = None
                        continue
                    adopt_prob = (
                        self._trait_value("artifact_adoption_tendency")
                        + self._hook_value("artifact_use", "adopt_externalized_knowledge", "adoption_weight", default=0.5)
                        + self._trait_value("artifact_consultation_tendency")
                        + self._trait_value("goal_alignment")
                    ) / 4.0
                    if preferred.artifact_type == "team_plan" and str((preferred.content or {}).get("status", "")).lower() == "committed":
                        adopt_prob = min(1.0, adopt_prob + (0.2 * self._trait_value("goal_alignment")))
                    dik_gained = 0
                    if self._rng.random() <= adopt_prob:
                        sim_state.team_knowledge_manager.adopt_artifact(preferred.artifact_id, self.name, sim_state.time)
                        dik_gained = self._adopt_artifact_information(preferred, sim_state)
                    if planless_consult and preferred.artifact_type != "team_plan":
                        self._set_cooldown(
                            "planless_consult_artifact",
                            preferred.artifact_id,
                            8.0,
                            sim_state=sim_state,
                            reason="non_plan_artifact_not_valid_for_no_active_plan",
                        )
                        _set_action_stage(
                            action,
                            "mutation_execution_blocked",
                            {"target_id": "whiteboard", "failure_category": "non_plan_artifact_not_valid_for_no_active_plan", "artifact_id": preferred.artifact_id},
                        )
                        self._emit_event(
                            sim_state,
                            "artifact_consult_skipped",
                            {
                                "target_id": "whiteboard",
                                "reason": "non_plan_artifact_not_valid_for_no_active_plan",
                                "artifact_id": preferred.artifact_id,
                                "planless_consult": True,
                            },
                        )
                        continue
                    if preferred.artifact_type == "team_plan" and isinstance(preferred.content, dict):
                        plan_summary = sim_state.team_knowledge_manager._team_plan_summary(dict(preferred.content))
                        self._note_known_plan(sim_state, plan_summary, via="consulted")
                        self._emit_event(sim_state, "team_plan_consulted", {"plan_id": plan_summary.get("plan_id"), "agent_role": self.role, "plan_status": plan_summary.get("status"), "proposed_by": plan_summary.get("proposed_by")})
                        if str(plan_summary.get("status", "")).lower() == "committed":
                            self._adopt_committed_team_plan(sim_state, plan_summary, reason="consult_team_artifact", source="artifact")
                        elif str(plan_summary.get("status", "")).lower() == "proposed":
                            response_type, response_reason = self._evaluate_team_plan_fit(sim_state, plan_summary)
                            if self._should_emit_team_plan_response(sim_state, plan_summary, response_type):
                                if hasattr(sim_state.team_knowledge_manager, "record_team_plan_response"):
                                    sim_state.team_knowledge_manager.record_team_plan_response(
                                        plan_id=str(plan_summary.get("plan_id", "")),
                                        responder=self.name,
                                        response_type=response_type,
                                        sim_time=sim_state.time,
                                        role=self.role,
                                        reason=response_reason,
                                    )
                                self._record_team_plan_response_immediately(
                                    sim_state,
                                    plan_summary=plan_summary,
                                    response_type=response_type,
                                    response_reason=response_reason,
                                )
                                response_msg = {
                                    "type": CommunicationIntent.TPA.value,
                                    "sender": self.name,
                                    "content": {
                                        "plan_id": str(plan_summary.get("plan_id", "")),
                                        "response_type": response_type,
                                        "reason": response_reason,
                                        "agent_role": self.role,
                                        "assignment": self._get_my_team_plan_assignment(sim_state, plan_summary),
                                    },
                                }
                                self.team_plan_state.setdefault("pending_outbound_plan_responses", []).append(response_msg)
                                self._mark_team_plan_response_emitted(sim_state, plan_summary, response_type)
                    self.activity_log.append(f"Consulted shared artifact {preferred.artifact_id}")
                    self._record_artifact_consult(preferred.artifact_id, environment, sim_state=sim_state, dik_gained=dik_gained, useful=bool(preferred_reasons))
                    self._emit_event(sim_state, "artifact_consult_outcome", {"artifact_id": preferred.artifact_id, "reasons": preferred_reasons, "dik_gained": dik_gained, "useful": bool(preferred_reasons)})
                    self._recompute_project_state_after_dik_change(
                        sim_state=sim_state,
                        trigger_source=f"artifact_consult:{preferred.artifact_id}",
                    )
                    sim_state.logger.log_event(sim_state.time, "artifact_consulted", {"agent": self.name, "artifact_id": preferred.artifact_id})
                    self._emit_event(sim_state, "artifact_externalization_action_executed", {"agent": self.name, "epistemic_action": "consult_shared_artifact", "artifact_id": preferred.artifact_id})
                    _set_action_stage(action, "mutation_execution_succeeded", {"target_id": "whiteboard", "artifact_id": preferred.artifact_id})
                    if action.get("target") is not None and self.target is not None and tuple(self.target) == tuple(action.get("target")):
                        self.target = None

            if action["type"] == "communicate" and action.get("assist_action") == ExecutableActionType.REQUEST_ASSISTANCE.value and action["progress"] == 0:
                sim_state.logger.log_event(sim_state.time, "assistance_requested", {"agent": self.name})

            if action["type"] == "idle" and action.get("decision_action") == ExecutableActionType.VALIDATE_CONSTRUCTION.value:
                action = self._validate_and_repair_validation_target_binding(action, environment, sim_state=sim_state)
                project_id = action.get("project_id")
                if not project_id:
                    _log_mutation_blocked(
                        "construction_validation_blocked",
                        {"failure_category": "missing_project_binding", "decision_action": action.get("decision_action")},
                    )
                    self.project_closure_state["blocked_count"] = int(self.project_closure_state.get("blocked_count", 0) or 0) + 1
                    continue
                project = environment.construction.projects.get(project_id)
                if project:
                    if action.get("target") is not None and action.get("_validation_movement_target_selected_project") != project_id:
                        action["_validation_movement_target_selected_project"] = project_id
                        self._emit_event(
                            sim_state,
                            "validation_movement_target_selected",
                            {"project_id": project_id, "target_id": action.get("target_id"), "target": action.get("target")},
                        )
                    ready, access = _location_ready(action, project_id)
                    if not ready:
                        if action.get("_validation_arrival_pending_project") != project_id:
                            action["_validation_arrival_pending_project"] = project_id
                            self._emit_event(
                                sim_state,
                                "validation_arrival_pending",
                                {"project_id": project_id, "target_id": action.get("target_id"), "target": action.get("target"), "access_reason": access.get("reason")},
                            )
                        self._emit_event(sim_state, "construction_validation_en_route", {"project_id": project_id, "access_reason": access.get("reason"), "expected_interaction_location": _build_target(project_id)})
                        self.project_closure_state["blocked_count"] = int(self.project_closure_state.get("blocked_count", 0) or 0) + 1
                        if int(self.project_closure_state.get("blocked_count", 0) or 0) >= 5:
                            self._clear_project_closure_commitment(
                                sim_state=sim_state,
                                environment=environment,
                                reason="validation_access_threshold_exceeded",
                            )
                        continue
                    if action.get("_validation_arrival_pending_project") == project_id:
                        self._emit_event(
                            sim_state,
                            "validation_arrival_confirmed",
                            {"project_id": project_id, "target_id": action.get("target_id"), "target": action.get("target")},
                        )
                        action["_validation_arrival_pending_project"] = None
                    action = self._validate_and_repair_validation_target_binding(action, environment, sim_state=sim_state)
                    _set_action_stage(action, "mutation_execution_started", {"project_id": project_id})
                    self._emit_event(sim_state, "construction_validation_attempted", {"project_id": project_id, "decision_action": action.get("decision_action")})
                    self.project_closure_state["attempt_count"] = int(self.project_closure_state.get("attempt_count", 0) or 0) + 1
                    self.project_closure_state["blocked_count"] = 0
                    snapshot = self._snapshot_dik_provenance(sim_state=sim_state)
                    validation_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
                    if hasattr(environment.construction, "note_project_closure_attempt"):
                        environment.construction.note_project_closure_attempt(project_id, actor=self.name, sim_time=validation_ts)
                    environment.construction.update_project_provenance(
                        project_id,
                        event="validation_attempted",
                        actor=self.name,
                        sim_time=validation_ts,
                        held_data_ids=snapshot["held_data_ids_at_build"],
                        held_information_ids=snapshot["held_information_ids_at_build"],
                        held_rule_ids=snapshot["held_rule_ids_at_build"],
                        team_rule_snapshot_ids=snapshot["team_rule_snapshot_ids"],
                    )
                    readiness_report = environment.construction.evaluate_project_validation_readiness(
                        project_id,
                        actor=self.name,
                        agent_supported_rules=list(self.mental_model["knowledge"].rules),
                    )
                    # project["status"] is a cache refreshed once per tick; the ActionGate judges legality
                    # from fresh readiness. Execution must agree with the gate, so a project that is
                    # validation-ready now is validatable even if the cached status has not caught up.
                    if project.get("status") not in {"ready_for_validation", "needs_repair"} and not bool(readiness_report.get("validation_ready", False)):
                        _log_mutation_blocked(
                            "construction_validation_blocked",
                            {
                                "project_id": project_id,
                                "failure_category": "illegal_project_status",
                                "project_status": project.get("status"),
                                "validation_blockers": list(readiness_report.get("blockers") or []),
                            },
                        )
                        continue
                    has_required_rules = bool(readiness_report.get("rule_ready", False))
                    missing_rules = list(readiness_report.get("missing_rules") or [])
                    physical_ready = bool(readiness_report.get("physical_ready", False))
                    support_ready = bool(readiness_report.get("support_ready", False))
                    epistemic_ready = bool(readiness_report.get("epistemic_ready", False))
                    data_ids_now, info_ids_now, knowledge_ids_now = self._held_dik_ids()
                    validation_assessment = environment.construction.assess_validation(project_id, set(data_ids_now) | set(info_ids_now) | set(knowledge_ids_now), self.dik_belief_variants)
                    # judged_valid exists only when a wrong version shaped the judgment; otherwise the verdict is the structural truth as before
                    is_valid = bool(validation_assessment.get("judged_valid", validation_assessment["structural_valid"])) and physical_ready and support_ready and has_required_rules and epistemic_ready
                    environment.construction.mark_validated(
                        project_id,
                        is_valid=bool(is_valid and has_required_rules),
                        actor=self.name,
                        sim_time=validation_ts,
                        held_data_ids=snapshot["held_data_ids_at_build"],
                        held_information_ids=snapshot["held_information_ids_at_build"],
                        held_rule_ids=snapshot["held_rule_ids_at_build"],
                        team_rule_snapshot_ids=snapshot["team_rule_snapshot_ids"],
                        event="validation_passed" if (is_valid and has_required_rules) else "validation_failed",
                    )
                    project = environment.construction.projects.get(project_id, project)
                    environment.construction.record_validation_observation(
                        project_id, actor=self.name, sim_time=validation_ts, passed=bool(is_valid and has_required_rules), assessment=validation_assessment,
                        support_missing=dict((readiness_report.get("evidence_summary") or {}).get("support_missing") or {}),
                    )
                    self._emit_event(sim_state, "construction_validation_assessed", {"project_id": project_id, "structurally_valid": bool(validation_assessment["structural_valid"]), "support_ready": support_ready,
                                                                                        "validator_rules_ready": has_required_rules, "epistemic_ready": epistemic_ready, "observed_violations": list(validation_assessment["observed_violations"]),
                                                                                        "cannot_assess": list(validation_assessment["cannot_assess"]), "passed": bool(is_valid and has_required_rules),
                                                                                        **({"judged_valid": bool(validation_assessment["judged_valid"])} if "judged_valid" in validation_assessment else {})})
                    self.experimental_metrics["validation_attempts"] += 1
                    if not (is_valid and has_required_rules):
                        self.experimental_metrics["validation_failures"] += 1
                    if project.get("last_validation_was_revalidation"):
                        self.experimental_metrics["revalidations"] += 1
                    self._note_taskwork(project_id, "validate", sim_state=sim_state)
                    support_missing = dict((readiness_report.get("evidence_summary") or {}).get("support_missing") or {})
                    actually_completed = bool(project.get("validated_complete", False))
                    sim_state.team_knowledge_manager.upsert_construction_artifact(project, sim_state.time)
                    self._emit_event(sim_state, "construction_artifact_provenance_updated", {"project_id": project_id, "event": "validation"})
                    _set_action_stage(action, "mutation_execution_succeeded", {"project_id": project_id, "is_valid": is_valid, "validation_result": "passed" if is_valid else "failed"})
                    if bool(is_valid) and not actually_completed and support_missing:
                        self._emit_event(
                            sim_state,
                            "support_deficit_detected",
                            {
                                "project_id": project_id,
                                "missing_support": dict(support_missing),
                                "support_counts": dict(project.get("support_counts") or {}),
                                "support_requirements": dict(project.get("support_requirements") or {}),
                                "status": project.get("status"),
                            },
                        )
                        self._emit_event(
                            sim_state,
                            "construction_validation_blocked",
                            {
                                "project_id": project_id,
                                "failure_category": "missing_functional_support",
                                "missing_support": dict(support_missing),
                                "project_status": project.get("status"),
                                "readiness_report": readiness_report,
                            },
                        )
                    else:
                        self._emit_event(
                            sim_state,
                            "construction_validated_correct" if is_valid else "construction_validated_incorrect",
                            {
                                "agent": self.name,
                                "project_id": project_id,
                                "structure_type": project.get("type", "unknown"),
                                "decision_action": action.get("decision_action"),
                                "missing_expected_rules": missing_rules,
                            },
                        )
                    self._queue_project_state_communication_obligation(
                        project_id=project_id,
                        state_event="validated" if (is_valid and actually_completed) else ("support_deficit_detected" if (is_valid and support_missing) else "validation_failed_needs_repair"),
                        sim_state=sim_state,
                        include_rules=missing_rules,
                        detail={
                            "status": project.get("status"),
                            "decision_action": action.get("decision_action"),
                            "missing_support": dict(support_missing),
                        },
                        priority="high",
                    )
                    if actually_completed:
                        self._clear_project_closure_commitment(
                            sim_state=sim_state,
                            environment=environment,
                            reason="validation_succeeded",
                        )
                        self._emit_event(
                            sim_state,
                            "construction_completed",
                            {
                                "agent": self.name,
                                "project_id": project_id,
                                "structure_type": project.get("type", "unknown"),
                                "completion_mode": "validated",
                            },
                        )
                        self._queue_project_state_communication_obligation(
                            project_id=project_id,
                            state_event="completed",
                            sim_state=sim_state,
                            detail={"completion_mode": "validated"},
                            priority="high",
                        )
                    else:
                        self._clear_project_closure_commitment(
                            sim_state=sim_state,
                            environment=environment,
                            reason="validation_failed_or_needs_repair",
                        )

            if action["type"] == "construct":
                project_id = action.get("project_id")
                if not project_id:
                    _log_mutation_blocked(
                        "construction_progress_blocked",
                        {"failure_category": "missing_project_binding", "decision_action": action.get("decision_action")},
                    )
                    continue
                project = environment.construction.projects.get(project_id)
                if project:
                    decision_action = action.get("decision_action")
                    status_before = project.get("status", "in_progress")
                    ready, access = _location_ready(action, project_id)
                    if not ready:
                        self._emit_event(sim_state, "construction_progress_en_route", {"project_id": project_id, "access_reason": access.get("reason"), "decision_action": decision_action, "expected_interaction_location": _build_target(project_id)})
                        continue
                    _set_action_stage(action, "mutation_execution_started", {"project_id": project_id})
                    if project_id not in self._construction_attempted_projects:
                        self._construction_attempted_projects.add(project_id)
                        self._emit_event(
                            sim_state,
                            "construction_attempt_started",
                            {
                                "agent": self.name,
                                "project_id": project_id,
                                "structure_type": project.get("type", "unknown"),
                                "decision_action": decision_action,
                            },
                        )
                    self._emit_event(
                        sim_state,
                        "construction_build_episode",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "decision_action": decision_action,
                            "status_before": status_before,
                        },
                    )
                    environment.construction.assign_builder(project_id, self.name)
                    self._refresh_construction_provenance(environment, project_id, sim_state=sim_state, event="build_attempt")
                    steps_before = sum(1 for step in list(project.get("build_steps") or []) if bool(step.get("completed")))
                    delivered_before = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)

                    fidelity = (self._hook_value("construction_fidelity", "start_construction", "fidelity_score", default=0.5) + self._trait_value("rule_accuracy")) / 2.0
                    is_repair_action = decision_action == ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION.value
                    construction = environment.construction
                    spec_project = construction.has_specification(project)
                    design_args = dict(action.get("action_args") or {})
                    now_t = sim_state.time if sim_state is not None else None
                    episode = f"{self.name}@{float(now_t or 0.0):.1f}:{project_id}"
                    build_kwargs = {}
                    pending_slot = None
                    if spec_project and not is_repair_action:
                        # Knowledge shapes what the Pilot ATTEMPTS (the option it names); the Environment decides correctness from the realized
                        # features. One execution-fidelity exposure per build action, exactly as before; a slip realizes a different option.
                        pending_slot = construction.pending_specification(project_id) if bool(project.get("build_ready", False)) else None
                        if pending_slot is not None:
                            if str(design_args.get("design_slot") or "") != pending_slot["slot_id"] or not design_args.get("design_option"):
                                _log_mutation_blocked("construction_progress_blocked", {"project_id": project_id, "failure_category": "specification_required", "slot_id": pending_slot["slot_id"], "project_status": project.get("status")})
                                continue
                            intended = str(design_args["design_option"])
                            if intended not in pending_slot["options"]:
                                _log_mutation_blocked("construction_progress_blocked", {"project_id": project_id, "failure_category": "design_option_not_offered", "slot_id": pending_slot["slot_id"], "project_status": project.get("status")})
                                continue
                            slipped = self._rng.random() > fidelity
                            realized = intended if not slipped else self._rng.choice(sorted(o for o in pending_slot["options"] if o != intended))
                            build_kwargs = dict(intended_option=intended, realized_option=realized, slipped=slipped, fidelity=fidelity, episode=episode)
                    elif not spec_project and not is_repair_action and self._rng.random() > fidelity:
                        # (task packages without a construction specification keep the earlier single-flag semantics)
                        if construction.record_build_quality(project_id, correct=False, actor=self.name, sim_time=now_t, cause="construction_fidelity"):
                            self._emit_event(sim_state, "construction_build_error_introduced", {"project_id": project_id, "cause": "construction_fidelity", "fidelity": round(float(fidelity), 3)})

                    if spec_project and is_repair_action:
                        build_ok, build_reason, completed_step = False, "repair_by_specification", None
                    else:
                        build_ok, build_reason, completed_step = construction.execute_build_step(project_id, actor=self.name, sim_time=now_t, **build_kwargs)
                    if build_ok:
                        self._note_taskwork(project_id, "build", sim_state=sim_state)
                        if pending_slot is not None:
                            self._emit_specification_events(construction, project, pending_slot["slot_id"], sim_state, repair=False)
                    if not build_ok and not is_repair_action:
                        if self._execution_lock_active_for_project(project_id):
                            self._release_execution_lock(sim_state, reason=f"real_blocker:{build_reason}")
                        _log_mutation_blocked(
                            "construction_progress_blocked",
                            {
                                "project_id": project_id,
                                "failure_category": build_reason,
                                "project_status": project.get("status"),
                            },
                        )
                        continue

                    if is_repair_action:
                        if project.get("status") not in {"needs_repair", "ready_for_validation", "in_progress"}:
                            _log_mutation_blocked(
                                "construction_repair_blocked",
                                {
                                    "project_id": project_id,
                                    "failure_category": "illegal_project_status",
                                    "project_status": project.get("status"),
                                },
                            )
                            continue
                        if spec_project:
                            slot_id, new_option = design_args.get("design_slot"), design_args.get("design_option")
                            errors = construction.check_design_choice(project_id, slot_id, new_option, for_repair=True)
                            if errors:
                                _log_mutation_blocked("construction_repair_blocked", {"project_id": project_id, "failure_category": "specification_required" if not slot_id else errors[0], "project_status": project.get("status")})
                                continue
                            spec = next(sp for _st, sp in construction.project_slots(project) if sp.slot_id == slot_id)
                            if hasattr(construction, "missing_materials_for_option") and construction.missing_materials_for_option(project_id, slot_id, str(new_option)):
                                # the rework's materials must be carried first (typed bricks); no exposure is consumed and nothing changes
                                _log_mutation_blocked("construction_repair_blocked", {"project_id": project_id, "failure_category": "materials_needed", "slot_id": slot_id, "project_status": project.get("status")})
                                continue
                            slipped = self._rng.random() > fidelity
                            realized = str(new_option) if not slipped else self._rng.choice(sorted(o for o in spec.options if o != str(new_option)))
                            if construction.repair_specification(project_id, slot_id=slot_id, intended=str(new_option), realized=realized, slipped=slipped, fidelity=fidelity, actor=self.name, sim_time=now_t, episode=episode):
                                self._note_taskwork(project_id, "repair", sim_state=sim_state)
                                self._emit_event(sim_state, "construction_repair_episode", {"project_id": project_id, "decision_action": decision_action, "slot_id": slot_id})
                                self.experimental_metrics["repair_applications"] += 1
                                self._emit_specification_events(construction, project, slot_id, sim_state, repair=True)
                                if spec.is_compliant(realized):
                                    self.experimental_metrics["repair_successes"] += 1  # the reworked feature now satisfies the requirement
                        elif construction.repair_project(project_id, actor=self.name, sim_time=now_t):
                            self._note_taskwork(project_id, "repair", sim_state=sim_state)
                            self._emit_event(sim_state, "construction_repair_episode", {"project_id": project_id, "decision_action": decision_action})
                            self.experimental_metrics["repair_applications"] += 1
                            if self._rng.random() > fidelity and construction.record_build_quality(project_id, correct=False, actor=self.name, sim_time=now_t, cause="repair_fidelity"):
                                self._emit_event(sim_state, "construction_build_error_introduced", {"project_id": project_id, "cause": "repair_fidelity", "fidelity": round(float(fidelity), 3)})
                            else:
                                self.experimental_metrics["repair_successes"] += 1  # the error was actually cleared
                        self._refresh_construction_provenance(environment, project_id, sim_state=sim_state, event="repair")
                    sim_state.team_knowledge_manager.upsert_construction_artifact(project, sim_state.time)
                    self._emit_event(sim_state, "construction_artifact_provenance_updated", {"project_id": project_id, "event": "build_or_repair"})
                    _set_action_stage(action, "mutation_execution_succeeded", {"project_id": project_id})
                    self._emit_event(
                        sim_state,
                        "construction_externalization_updated",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "correct": project.get("correct", True),
                            "structure_type": project.get("type", "unknown"),
                            "status": project.get("status", "in_progress"),
                            "decision_action": decision_action,
                            "progress": round((int(project.get("delivered_resources", {}).get("bricks", 0) or 0) / max(1, int(project.get("required_resources", {}).get("bricks", 0) or 0))), 4),
                        },
                    )
                    sim_state.logger.log_event(
                        sim_state.time,
                        "construction_externalization_update",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "correct": project.get("correct", True),
                            "structure_type": project.get("type", "unknown"),
                            "status": project.get("status", "in_progress"),
                            "decision_action": decision_action,
                            "inventory_bricks_remaining": self.inventory_resources.get("bricks", 0),
                        },
                    )
                    if project.get("status") == "complete":
                        self._emit_event(
                            sim_state,
                            "construction_validated_correct" if project.get("correct", True) else "construction_validated_incorrect",
                            {
                                "agent": self.name,
                                "project_id": project_id,
                                "structure_type": project.get("type", "unknown"),
                                "decision_action": decision_action,
                            },
                        )
                    delivered_after = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
                    steps_after = sum(1 for step in list(project.get("build_steps") or []) if bool(step.get("completed")))
                    if steps_after > steps_before:
                        self._emit_event(sim_state, "project_build_step_completed", {"agent": self.name, "project_id": project_id, "component": (completed_step or {}).get("component"), "step_id": (completed_step or {}).get("step_id")})
                        if "connector" in str((completed_step or {}).get("component") or ""):
                            self._emit_event(sim_state, "project_connection_added", {"agent": self.name, "project_id": project_id, "component": (completed_step or {}).get("component")})
                        self._emit_event(sim_state, "build_action_executed", {"agent": self.name, "project_id": project_id, "decision_action": decision_action})
                        self.progress_tracker.setdefault("project_no_progress", {})[project_id] = 0
                        self._register_progress(
                            sim_state,
                            kind="construction_progress_updated",
                            detail={"project_id": project_id, "steps_before": steps_before, "steps_after": steps_after},
                        )
                        self._emit_event(
                            sim_state,
                            "construction_build_progress_updated",
                            {
                                "agent": self.name,
                                "project_id": project_id,
                                "steps_before": steps_before,
                                "steps_after": steps_after,
                                "decision_action": decision_action,
                            },
                        )
                        # Backward-compatible alias: historically this event mixed
                        # material and build progress. Keep emitting while providing
                        # explicit build/material variants.
                        self._emit_event(
                            sim_state,
                            "construction_progress_updated",
                            {
                                "agent": self.name,
                                "project_id": project_id,
                                "progress_kind": "build_step",
                                "steps_before": steps_before,
                                "steps_after": steps_after,
                                "decision_action": decision_action,
                            },
                        )
                    else:
                        project_streaks = self.progress_tracker.setdefault("project_no_progress", {})
                        project_streaks[project_id] = int(project_streaks.get(project_id, 0) or 0) + 1
                        streak = project_streaks[project_id]
                        self._emit_event(sim_state, "project_stalled", {"project_id": project_id, "no_progress_count": streak, "status": project.get("status")})
                        self._register_no_progress(
                            sim_state,
                            kind="construct_no_material_progress",
                            detail={"project_id": project_id, "no_progress_count": streak, "status": project.get("status")},
                            category="project",
                            key=project_id,
                        )
                        if streak >= 2:
                            if self._execution_lock_active_for_project(project_id):
                                self._emit_event(
                                    sim_state,
                                    "execution_lock_extended",
                                    {"project_id": project_id, "reason": "construct_stall_within_lock", "streak": streak},
                                )
                            else:
                                self._force_recovery_pivot(
                                    sim_state,
                                    to_action=ExecutableActionType.TRANSPORT_RESOURCES.value,
                                    reason=f"construct_stalled:{project_id}",
                                    ttl_s=15.0,
                                )

            if action["type"] == "transport_resources":
                def _release_carried_bricks():
                    held = self.transport_state.get("carrying") or {}
                    held_qty = int(held.get("quantity", 0) or 0)
                    source_id = self.transport_state.get("pickup_source_id")
                    if held_qty > 0 and source_id:
                        held_load = dict(held.get("load") or {str(held.get("resource_type") or "bricks"): held_qty})
                        for held_material, qty in held_load.items():
                            if held_material == "bricks" or not hasattr(environment.construction, "return_material_to_pile"):
                                environment.construction.return_to_pile(source_id, qty)
                            else:
                                environment.construction.return_material_to_pile(source_id, held_material, qty)

                def _reset_transport_episode():
                    _release_carried_bricks()
                    self.transport_state.update(
                        {
                            "stage": "idle",
                            "carrying": {"resource_type": None, "quantity": 0},
                            "pickup_source_id": None,
                            "bound_project_id": None,
                        }
                    )

                def _terminal_transport_abort(
                    *,
                    project_id,
                    failure_category,
                    status_before=None,
                    status_after=None,
                    required_before=None,
                    delivered_before=None,
                    publish_project_state=False,
                ):
                    project = environment.construction.projects.get(project_id) if project_id else None
                    if publish_project_state and isinstance(project, dict):
                        sim_state.team_knowledge_manager.upsert_construction_artifact(project, sim_state.time)
                        self._emit_event(
                            sim_state,
                            "project_state_published_to_team_knowledge",
                            {
                                "project_id": project_id,
                                "status": project.get("status"),
                                "resource_complete": bool(project.get("resource_complete", False)),
                                "required_resources": int(project.get("required_resources", {}).get("bricks", 0) or 0),
                                "delivered_resources": int(project.get("delivered_resources", {}).get("bricks", 0) or 0),
                            },
                        )

                    _set_action_stage(
                        action,
                        "terminally_blocked",
                        {
                            "project_id": project_id,
                            "failure_category": failure_category,
                        },
                    )
                    _reset_transport_episode()
                    if project_id:
                        self.progress_tracker.setdefault("project_no_progress", {})[project_id] = 0
                    self._register_progress(
                        sim_state,
                        kind="transport_terminal_abort",
                        detail={"project_id": project_id, "failure_category": failure_category},
                    )

                    # Recovery reports the failure; it does not pick the next project (that is a new Pilot decision).
                    next_action = ExecutableActionType.REASSESS_PLAN.value
                    if isinstance(project, dict) and str(project.get("status")) == "ready_for_validation":
                        next_action = ExecutableActionType.VALIDATE_CONSTRUCTION.value
                        self._start_project_closure_commitment(
                            project_id,
                            environment=environment,
                            sim_state=sim_state,
                            ttl_s=14.0,
                            reason="transport_terminal_project_satisfied",
                        )
                    else:
                        epistemic = self._epistemic_sufficiency(environment, sim_state=sim_state)
                        if bool(epistemic.get("stale_grounding")) or bool(epistemic.get("role_missing")):
                            next_action = ExecutableActionType.INSPECT_INFORMATION_SOURCE.value

                    self._force_recovery_pivot(
                        sim_state,
                        to_action=next_action,
                        reason=f"transport_terminal_block:{failure_category}:{project_id}",
                        ttl_s=8.0,
                    )
                    self._emit_event(
                        sim_state,
                        "transport_terminal_block_project_satisfied" if failure_category == "resources_already_satisfied" else "transport_terminal_blocked",
                        {
                            "project_id": project_id,
                            "failure_category": failure_category,
                            "required_before": required_before,
                            "delivered_before": delivered_before,
                            "status_before": status_before,
                            "status_after": status_after or (project.get("status") if isinstance(project, dict) else None),
                            "resource_complete": bool(project.get("resource_complete", False)) if isinstance(project, dict) else None,
                            "next_action_hint": next_action,
                        },
                    )
                    self._emit_event(
                        sim_state,
                        "transport_action_aborted_project_satisfied" if failure_category == "resources_already_satisfied" else "transport_action_aborted_terminal_block",
                        {
                            "project_id": project_id,
                            "failure_category": failure_category,
                            "next_action_hint": next_action,
                        },
                    )
                    self._emit_event(
                        sim_state,
                        "transport_rerouted_after_project_satisfied" if failure_category == "resources_already_satisfied" else "transport_rerouted_after_terminal_block",
                        {
                            "project_id": project_id,
                            "failure_category": failure_category,
                            "next_action_hint": next_action,
                        },
                    )
                    if action in self.active_actions:
                        self.active_actions.remove(action)
                    return

                project_id = action.get("project_id")
                if not project_id:
                    self._emit_event(
                        sim_state,
                        "construction_transport_blocked",
                        {
                            "agent": self.name,
                            "failure_category": "missing_project_binding",
                            "decision_action": action.get("decision_action"),
                        },
                    )
                    self._emit_event(sim_state, "transport_suppressed_stale_or_unbound", {"agent": self.name, "failure_category": "missing_project_binding"})
                    _terminal_transport_abort(
                        project_id=None,
                        failure_category="missing_project_binding",
                        publish_project_state=False,
                    )
                    continue
                project = environment.construction.projects.get(project_id)
                if project_id == "bridge_bc":
                    bridge = environment.construction.bridges.get("bridge_bc")
                    if not bridge:
                        continue
                    delivered_ok = environment.construction.build_bridge_bc(quantity=1)
                    self._note_taskwork("bridge_bc", "transport", sim_state=sim_state)
                    self._emit_event(sim_state, "bridge_resource_delivered", {"bridge_id":"bridge_bc","delivered_resources": int(bridge.delivered_resources), "required_resources": int(bridge.required_resources)})
                    if bool(delivered_ok):
                        self._emit_event(sim_state, "bridge_completed_site_unlocked", {"bridge_id":"bridge_bc", "site_id":"site_c"})
                        self._emit_event(sim_state, "site_unlocked_by_bridge", {"site_id":"site_c", "bridge_id":"bridge_bc"})
                    _set_action_stage(action, "mutation_execution_succeeded", {"project_id": "bridge_bc", "target_kind": "dropoff"})
                    continue
                if not project:
                    self._emit_event(
                        sim_state,
                        "construction_transport_blocked",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "failure_category": "unknown_project",
                            "decision_action": action.get("decision_action"),
                        },
                    )
                    self._emit_event(sim_state, "transport_suppressed_stale_or_unbound", {"agent": self.name, "project_id": project_id, "failure_category": "unknown_project"})
                    _terminal_transport_abort(
                        project_id=project_id,
                        failure_category="unknown_project",
                        publish_project_state=False,
                    )
                    continue
                if project.get("status") == "complete":
                    self._emit_event(
                        sim_state,
                        "construction_transport_blocked",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "failure_category": "project_already_complete",
                            "decision_action": action.get("decision_action"),
                        },
                    )
                    _terminal_transport_abort(
                        project_id=project_id,
                        failure_category="project_already_complete",
                        status_before=project.get("status"),
                        publish_project_state=True,
                    )
                    continue

                if not environment.is_interaction_target_unlocked(project_id):
                    self._emit_event(
                        sim_state,
                        "construction_transport_blocked",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "failure_category": "bridge_access_locked",
                            "decision_action": action.get("decision_action"),
                        },
                    )
                    self._register_no_progress(sim_state, kind="transport_blocked", detail={"project_id": project_id, "failure_category": "bridge_access_locked"}, category="project", key=project_id)
                    continue

                required_before = int(project.get("required_resources", {}).get("bricks", 0) or 0)
                delivered_before = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
                status_before = project.get("status", "in_progress")
                # Cart model (task package v2): a trip fills a cart with a load and unloads it into the project's site stock. The load is the
                # Pilot's `load` ("material:units,..."), or one `material` the project waits on, or (no args) the structural bricks it needs.
                transport_args = dict(action.get("action_args") or {})
                requested_load = parse_cart_load(transport_args.get("load")) if transport_args.get("load") else None
                material = "cart" if requested_load else str(transport_args.get("material") or "bricks")
                if material not in ("bricks", "cart"):
                    outstanding_fn = getattr(environment.construction, "outstanding_materials", None)
                    material_satisfied = int(((outstanding_fn(project_id) if callable(outstanding_fn) else {}) or {}).get(material, 0) or 0) <= 0
                    carrying_now = self.transport_state.get("carrying") or {}
                    if material_satisfied and str(carrying_now.get("resource_type")) != material:
                        self._emit_event(sim_state, "construction_transport_blocked", {"agent": self.name, "project_id": project_id, "material": material, "failure_category": "resources_already_satisfied", "decision_action": action.get("decision_action")})
                        _terminal_transport_abort(project_id=project_id, failure_category="resources_already_satisfied", status_before=status_before, required_before=required_before, delivered_before=delivered_before, publish_project_state=True)
                        continue
                if material == "bricks" and required_before > 0 and (delivered_before >= required_before or bool(project.get("resource_complete"))):
                    self._emit_event(
                        sim_state,
                        "construction_transport_blocked",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "failure_category": "resources_already_satisfied",
                            "decision_action": action.get("decision_action"),
                        },
                    )
                    _terminal_transport_abort(
                        project_id=project_id,
                        failure_category="resources_already_satisfied",
                        status_before=status_before,
                        required_before=required_before,
                        delivered_before=delivered_before,
                        publish_project_state=True,
                    )
                    continue

                state = self.transport_state
                bound_key = material if material != "cart" else f"cart:{transport_args.get('load')}"
                if state.get("bound_project_id") != project_id or str(state.get("bound_material") or "bricks") != bound_key:
                    _release_carried_bricks()
                    state.update(
                        {
                            "stage": "pickup",
                            "carrying": {"resource_type": None, "quantity": 0},
                            "pickup_source_id": None,
                            "bound_project_id": project_id,
                            "bound_material": bound_key,
                        }
                    )
                pickup_id = state.get("pickup_source_id")
                if material == "cart":
                    pickup_lookup = {}
                    for wanted in requested_load:
                        pickup_lookup.update(dict(_pickup_candidates(wanted)))
                else:
                    pickup_lookup = dict(_pickup_candidates(material))
                if state.get("stage") == "pickup":
                    if pickup_id not in pickup_lookup:
                        if not pickup_lookup:
                            _log_mutation_blocked(
                                "construction_transport_blocked",
                                {"project_id": project_id, "failure_category": "no_pickup_resource_source", "decision_action": action.get("decision_action")},
                            )
                            # No brick source exists anywhere: the attempt ends here (the outcome is recorded
                            # for the Pilot) rather than re-issuing the identical rejected action every tick.
                            _set_action_stage(action, "terminally_blocked", {"project_id": project_id, "failure_category": "no_pickup_resource_source"})
                            _reset_transport_episode()
                            if action in self.active_actions:
                                self.active_actions.remove(action)
                            continue
                        pickup_id = sorted(
                            pickup_lookup.keys(),
                            key=lambda pid: math.hypot(self.position[0] - pickup_lookup[pid][0], self.position[1] - pickup_lookup[pid][1]),
                        )[0]
                        state["pickup_source_id"] = pickup_id
                        action["target"] = pickup_lookup[pickup_id]
                        action["target_id"] = pickup_id
                        action["target_kind"] = "pickup"
                    if not _validate_and_repair_transport_target_binding(
                        action,
                        project_id=project_id,
                        pickup_lookup=pickup_lookup,
                    ):
                        continue
                    pickup_pos = pickup_lookup.get(pickup_id)
                    if pickup_pos is None:
                        continue
                    pickup_dist = math.hypot(self.position[0] - pickup_pos[0], self.position[1] - pickup_pos[1])
                    if pickup_dist > 0.4:
                        _set_action_stage(action, "en_route", {"target_id": pickup_id, "target_kind": "pickup"})
                        continue
                    _set_action_stage(action, "arrived", {"target_id": pickup_id, "target_kind": "pickup"})
                    # One trip carries a load: up to carry_capacity units (a cart load; a task-condition factor), never more than the
                    # project still needs or the pile holds.
                    cm_ = environment.construction
                    if material == "cart":
                        requested = requested_load
                    elif material == "bricks":
                        requested = None
                    else:
                        requested = {material: int((cm_.outstanding_materials(project_id) or {}).get(material, 0) or 0)}
                    load = cm_.cart_load(pickup_id, project_id, requested) if hasattr(cm_, "cart_load") else {"bricks": 1}
                    taken_load = {}
                    for load_material, qty in load.items():
                        ok = cm_.take_from_pile(pickup_id, qty) if load_material == "bricks" else cm_.take_material_from_pile(pickup_id, load_material, qty)
                        if ok:
                            taken_load[load_material] = qty
                    if not taken_load:
                        # Another agent took the last brick first (or the pile holds nothing requested), so nothing is carried.
                        state["pickup_source_id"] = None
                        continue
                    state["carrying"] = {"resource_type": material, "quantity": sum(taken_load.values()), "load": taken_load}
                    state["stage"] = "in_transit"
                    dropoff = _build_target(project_id)
                    if dropoff is not None:
                        action["target"] = dropoff
                        self.target = dropoff
                    self._emit_event(
                        sim_state,
                        "construction_transport_pickup",
                        {"agent": self.name, "project_id": project_id, "pickup_source_id": pickup_id, "pickup_distance": round(pickup_dist, 4)},
                    )
                    continue

                if not _validate_and_repair_transport_target_binding(
                    action,
                    project_id=project_id,
                    pickup_lookup=pickup_lookup,
                ):
                    continue
                ready, access = _location_ready(action, project_id)
                expected_location = _build_target(project_id)
                if not ready:
                    continue
                _set_action_stage(action, "mutation_execution_started", {"project_id": project_id, "target_kind": "dropoff"})
                carrying = state.get("carrying") or {}
                if str(carrying.get("resource_type")) != material or int(carrying.get("quantity", 0) or 0) <= 0:
                    _log_mutation_blocked(
                        "construction_transport_blocked",
                        {
                            "project_id": project_id,
                            "failure_category": "missing_carried_resource_state",
                            "decision_action": action.get("decision_action"),
                            "expected_interaction_location": expected_location,
                        },
                    )
                    state["stage"] = "pickup"
                    continue

                environment.construction.assign_builder(project_id, self.name)
                carried_load = dict(carrying.get("load") or {material: max(1, int(carrying.get("quantity", 1) or 1))})
                if hasattr(environment.construction, "unload_cart"):
                    # the cart is unloaded into the construction zone of the project's site; any project there builds from it
                    delivered_ok = environment.construction.unload_cart(project.get("site_id"), carried_load)
                else:
                    delivered_ok = environment.construction.deliver_resource(project_id, "bricks", quantity=sum(carried_load.values()), from_carried=True)
                if delivered_ok:
                    self._note_taskwork(project_id, "transport", sim_state=sim_state)
                if not delivered_ok:
                    _log_mutation_blocked(
                        "construction_transport_blocked",
                        {
                            "project_id": project_id,
                            "failure_category": "construction_delivery_rejected",
                            "decision_action": action.get("decision_action"),
                            "expected_interaction_location": expected_location,
                        },
                    )
                    self._register_no_progress(sim_state, kind="transport_delivery_rejected", detail={"project_id": project_id}, category="project", key=project_id)
                    continue
                state["carrying"] = {"resource_type": None, "quantity": 0}
                state["stage"] = "pickup"
                state["pickup_source_id"] = None
                self._emit_event(sim_state, "construction_cart_unloaded", {"agent": self.name, "project_id": project_id, "site_id": project.get("site_id"), "load": carried_load})
                self._refresh_construction_provenance(environment, project_id, sim_state=sim_state, event="resource_delivered")
                sim_state.team_knowledge_manager.upsert_construction_artifact(project, sim_state.time)
                self._emit_event(sim_state, "construction_artifact_provenance_updated", {"project_id": project_id, "event": "resource_delivered"})
                _set_action_stage(action, "mutation_execution_succeeded", {"project_id": project_id, "target_kind": "dropoff"})

                delivered_after = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
                required_after = int(project.get("required_resources", {}).get("bricks", 0) or 0)
                status_after = project.get("status", "in_progress")
                progress_before = (delivered_before / required_before) if required_before > 0 else 0.0
                progress_after = (delivered_after / required_after) if required_after > 0 else 0.0

                self._emit_event(
                    sim_state,
                    "construction_resource_delivered",
                    {
                        "agent": self.name,
                        "project_id": project_id,
                        "resource_type": "bricks",
                        "quantity": max(0, delivered_after - delivered_before),
                        "delivered_before": delivered_before,
                        "delivered_after": delivered_after,
                        "required_total": required_after,
                        "progress_before": round(progress_before, 4),
                        "progress_after": round(progress_after, 4),
                        "decision_action": action.get("decision_action"),
                        "legality_checks_passed": True,
                        "expected_interaction_location": expected_location,
                        "agent_position": (round(self.position[0], 3), round(self.position[1], 3)),
                        "distance_to_required_location": round(
                            math.hypot(self.position[0] - expected_location[0], self.position[1] - expected_location[1])
                            if expected_location
                            else -1.0,
                            4,
                        ),
                        "current_action_type": action.get("type"),
                        "transport_state": dict(self.transport_state),
                    },
                )

                if delivered_after != delivered_before:
                    self.progress_tracker.setdefault("project_no_progress", {})[project_id] = 0
                    self._register_progress(
                        sim_state,
                        kind="construction_resource_delivered",
                        detail={"project_id": project_id, "delivered_before": delivered_before, "delivered_after": delivered_after},
                    )
                    self._emit_event(
                        sim_state,
                        "construction_material_progress_updated",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "delivered_before": delivered_before,
                            "delivered_after": delivered_after,
                            "required_total": required_after,
                            "progress_before": round(progress_before, 4),
                            "progress_after": round(progress_after, 4),
                            "status_after": status_after,
                            "decision_action": action.get("decision_action"),
                            "agent_position": (round(self.position[0], 3), round(self.position[1], 3)),
                            "expected_interaction_location": expected_location,
                            "distance_to_required_location": round(
                                math.hypot(self.position[0] - expected_location[0], self.position[1] - expected_location[1])
                                if expected_location
                                else -1.0,
                                4,
                            ),
                            "current_action_type": action.get("type"),
                            "transport_state": dict(self.transport_state),
                            "legality_checks_passed": True,
                        },
                    )
                else:
                    self._register_no_progress(
                        sim_state,
                        kind="transport_no_delivery_delta",
                        detail={"project_id": project_id, "delivered_before": delivered_before, "delivered_after": delivered_after},
                        category="project",
                        key=project_id,
                    )
                if (
                    status_before != "ready_for_validation"
                    and status_after == "ready_for_validation"
                ):
                    self._emit_event(
                        sim_state,
                        "construction_ready_for_validation",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "required_total": required_after,
                            "delivered_total": delivered_after,
                            "decision_action": action.get("decision_action"),
                        },
                    )
                    self._queue_project_state_communication_obligation(
                        project_id=project_id,
                        state_event="ready_for_validation",
                        sim_state=sim_state,
                        detail={"reason": "physical_build_and_epistemic_threshold_reached"},
                        priority="high",
                    )
                    self._start_project_closure_commitment(
                        project_id,
                        environment=environment,
                        sim_state=sim_state,
                        ttl_s=14.0,
                        reason="project_ready_for_validation_status_transition",
                    )
                if status_before != "complete" and status_after == "complete":
                    self._emit_event(
                        sim_state,
                        "construction_completed",
                        {
                            "agent": self.name,
                            "project_id": project_id,
                            "structure_type": project.get("type", "unknown"),
                            "decision_action": action.get("decision_action"),
                        },
                    )

    def _advance_active_actions(self, dt, sim_state=None):
        completed = []
        artifact_idle_actions = {
            ExecutableActionType.EXTERNALIZE_PLAN.value,
            ExecutableActionType.EXTERNALIZE_KNOWLEDGE.value,
            ExecutableActionType.CONSULT_TEAM_ARTIFACT.value,
        }

        for action in self.active_actions:
            if action.get("type") == "communicate" and not action.get("communication_attempted"):
                action["communication_attempted"] = True
                nearby = []
                if sim_state is not None:
                    for other in sim_state.agents:
                        if other is self:
                            continue
                        dist = math.hypot(other.position[0] - self.position[0], other.position[1] - self.position[1])
                        if dist <= COMMUNICATION_RADIUS:
                            nearby.append((dist, other))
                if action.get("recipient"):
                    nearby = [(d, o) for d, o in nearby if o.name == action["recipient"]]  # spatial requirement: only the addressee, only in range
                    if not nearby:
                        self._emit_event(sim_state, "dik_response_delivery_failed", {"request_id": action.get("response_to_request"), "requester": action["recipient"], "reason": "out_of_range"})
                if not nearby:
                    self.communication_state["no_effect_streak"] = int(self.communication_state.get("no_effect_streak", 0) or 0) + 1
                    self.progress_tracker["communication_no_effect"] = int(self.progress_tracker.get("communication_no_effect", 0) or 0) + 1
                    self._register_no_progress(
                        sim_state,
                        kind="communication_ineffective",
                        detail={"failure_category": "no_receiver", "no_effect_streak": self.communication_state["no_effect_streak"]},
                    )
                    self._emit_event(
                        sim_state,
                        "communication_ineffective",
                        {"decision_action": action.get("decision_action"), "no_effect_streak": self.communication_state["no_effect_streak"]},
                    )
                else:
                    _, receiver = sorted(nearby, key=lambda row: row[0])[0]
                    request_mode = action.get("assist_action") == ExecutableActionType.REQUEST_ASSISTANCE.value
                    if request_mode:
                        receiver = self._route_request_receiver(nearby)
                    outcome = self.communicate_with(receiver, sim_state=sim_state, mode="request" if request_mode else "provide") or {}
                    changed = bool(outcome.get("meaningful"))
                    if changed:
                        self.communication_state["last_exchange_tick"] = int(getattr(self, "sim_step_count", 0))
                        self.communication_state["no_effect_streak"] = 0
                        self.progress_tracker["communication_no_effect"] = 0
                        self._register_progress(sim_state, kind="communication_exchange_succeeded", detail={"receiver": receiver.name})
                        self._emit_event(
                            sim_state,
                            "communication_exchange_succeeded",
                            {"receiver": receiver.name, "decision_action": action.get("decision_action")},
                        )
                    else:
                        self.communication_state["no_effect_streak"] = int(self.communication_state.get("no_effect_streak", 0) or 0) + 1
                        self.progress_tracker["communication_no_effect"] = int(self.progress_tracker.get("communication_no_effect", 0) or 0) + 1
                        self._register_no_progress(
                            sim_state,
                            kind="communication_ineffective",
                            detail={"receiver": receiver.name, "no_effect_streak": self.communication_state["no_effect_streak"]},
                        )
                        self._emit_event(
                            sim_state,
                            "communication_ineffective",
                            {"receiver": receiver.name, "decision_action": action.get("decision_action"), "no_effect_streak": self.communication_state["no_effect_streak"]},
                        )
            if (
                action.get("type") == "idle"
                and action.get("artifact_action") in artifact_idle_actions
                and sim_state is not None
                and getattr(sim_state, "environment", None) is not None
            ):
                access = sim_state.environment.get_interaction_access(self.position, "whiteboard", role=self.role)
                if not access.get("accessible"):
                    continue
                if not action.get("effect_done"):
                    # Arrived this tick: let the effect step run it before the action can complete. (It used to complete and
                    # be removed first, so the travelled consult never executed and the Pilot had to select it a second time.)
                    continue
            if (
                action.get("type") == "idle"
                and action.get("decision_action") == ExecutableActionType.VALIDATE_CONSTRUCTION.value
                and sim_state is not None
                and getattr(sim_state, "environment", None) is not None
            ):
                project_id = action.get("project_id")
                access = sim_state.environment.get_interaction_access(self.position, project_id, role=self.role)
                if not access.get("accessible"):
                    continue
            action["progress"] += dt
            if action["progress"] >= action["duration"]:
                completed.append(action)

        for action in completed:
            if action.get("decision_action") in {a.value for a in self._PROJECT_TASKWORK_ACTIONS}:
                self.experimental_metrics["taskwork_seconds"] += float(action.get("duration", 0.0) or 0.0)
                self.experimental_metrics["taskwork_completed"] += 1
                kind = str(action.get("decision_action"))
                secs = self.experimental_metrics["duration_seconds_by_action"]
                cnt = self.experimental_metrics["duration_count_by_action"]
                secs[kind] = float(secs.get(kind, 0.0)) + float(action.get("duration", 0.0) or 0.0)
                cnt[kind] = int(cnt.get(kind, 0)) + 1
            if action.get("decision_action") == ExecutableActionType.CONNECT_STRUCTURES.value:
                self._execute_connect_structures(action, sim_state)
            self.perform_action([action])
            if action.get("decision_action") == ExecutableActionType.OBSERVE_ENVIRONMENT.value:
                self.progress_tracker["observe_no_effect"] = int(self.progress_tracker.get("observe_no_effect", 0) or 0) + 1
                streak = self.progress_tracker["observe_no_effect"]
                self._register_no_progress(sim_state, kind="observe_no_effect", detail={"streak": streak})
                if streak >= 3:
                    self._emit_event(sim_state, "observe_suppressed_due_to_no_effect_streak", {"streak": streak})
            elif action.get("decision_action") in {
                ExecutableActionType.TRANSPORT_RESOURCES.value,
                ExecutableActionType.START_CONSTRUCTION.value,
                ExecutableActionType.CONTINUE_CONSTRUCTION.value,
                ExecutableActionType.REPAIR_OR_CORRECT_CONSTRUCTION.value,
                ExecutableActionType.VALIDATE_CONSTRUCTION.value,
            }:
                self.progress_tracker["observe_no_effect"] = 0
            self._emit_event(sim_state, "executable_action_completed", {"action_type": action.get("type"), "decision_action": action.get("decision_action"), "project_id": action.get("project_id")})
            self.active_actions.remove(action)

        if not self.active_actions and not self.current_action and completed:
            env = getattr(sim_state, "environment", None) if sim_state is not None else None
            if env is not None:
                now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
                live_commitment, source_id, reason = self._has_live_epistemic_commitment(
                    env,
                    sim_state=sim_state,
                    now_ts=now_ts,
                )
                target_pos = self.inspect_pursuit.get("target_position")
                if live_commitment and source_id and target_pos is not None:
                    self.current_action = [{
                        "type": "move_to",
                        "target": target_pos,
                        "duration": 1.0,
                        "priority": 1,
                        "decision_action": ExecutableActionType.INSPECT_INFORMATION_SOURCE.value,
                        "source_target_id": source_id,
                    }]
                    self._emit_event(
                        sim_state,
                        "micro_action_completed_pursuit_continues",
                        {
                            "source_id": source_id,
                            "reason": reason,
                            "completed_action_types": [a.get("type") for a in completed],
                        },
                    )

        if not self.active_actions and self.current_action:
            for action in self.current_action:
                self.active_actions.append({
                    "type": action["type"],
                    "target": action.get("target"),
                    "duration": action.get("duration", 1.0),
                    "progress": 0.0,
                    "priority": action.get("priority", 1),
                    "project_id": action.get("project_id"),
                    "artifact_action": action.get("artifact_action"),
                    "assist_action": action.get("assist_action"),
                    "decision_action": action.get("decision_action"),
                    "source_target_id": action.get("source_target_id"),
                    "action_args": dict(action.get("action_args") or {}),
                })
                if (
                    action.get("type") in {"move_to", "construct", "transport_resources"}
                    or (
                        action.get("type") == "idle"
                        and action.get("artifact_action") in artifact_idle_actions
                    )
                ) and action.get("target") is not None:
                    self.target = action.get("target")
            self.current_action = []

    def _extract_requested_dik_ids(self, items):
        requested = set()
        for raw in list(items or []):
            token = str(raw or "").strip()
            if not token:
                continue
            if token.startswith("missing_expected_rule:"):
                rid = normalize_rule_token(token.split(":", 1)[1])
                if rid:
                    requested.add(f"rule:{rid}")
            elif token.startswith("rule:"):
                rid = normalize_rule_token(token.split(":", 1)[1])
                if rid:
                    requested.add(f"rule:{rid}")
            elif token.startswith("information:") or token.startswith("data:"):
                requested.add(token)
            elif token.startswith("R_"):
                rid = normalize_rule_token(token)
                if rid:
                    requested.add(f"rule:{rid}")
        return requested

    def _build_dik_payload_for_ids(self, requested_ids):
        data_payload = []
        info_payload = []
        rule_payload = []
        wanted = set(requested_ids or [])
        if not wanted:
            return data_payload, info_payload, rule_payload
        for d in self.mental_model["data"]:
            if f"data:{d.id}" in wanted:
                data_payload.append(d)
        for info in self.mental_model["information"]:
            if f"information:{info.id}" in wanted:
                info_payload.append(info)
        for rule in self.mental_model["knowledge"].rules:
            rid = normalize_rule_token(rule)
            if f"rule:{rid}" in wanted:
                rule_payload.append(rule)
        return data_payload, info_payload, sorted(set(rule_payload))

    def _emit_specification_events(self, construction, project, slot_id, sim_state, *, repair):
        """Measurement of the knowledge -> choice -> realization link (events only; no controller reads them)."""
        from modules.construction_spec import requirement_held

        record = (project.get("specification") or {}).get(slot_id)
        spec = next((sp for _st, sp in construction.project_slots(project) if sp.slot_id == slot_id), None)
        if record is None or spec is None:
            return
        data_ids, info_ids, knowledge_ids = self._held_dik_ids()
        held = set(data_ids) | set(info_ids) | set(knowledge_ids)
        informed = requirement_held(spec, held)
        justified = spec.requirement_justified(held, self.dik_belief_variants)
        base = {"project_id": project.get("id"), "structure_type": project.get("type"), "slot_id": slot_id, "intended": record["intended"], "realized": record["realized"],
                "slipped": record["slipped"], "fidelity": record["fidelity"], "episode": record["episode"], "repair": bool(repair), "actor_held_requirement": bool(informed),
                "actor_requirement_justified": bool(justified), "intended_compliant": spec.is_compliant(record["intended"]), "realized_compliant": spec.is_compliant(record["realized"])}
        wrong_held = sorted(e for e in spec.requirement_elements if e in held and self.dik_belief_variants.get(e))
        if wrong_held:  # only when a wrong version was held, so error-free runs log exactly as before
            base["actor_wrong_versions"] = wrong_held
        self._emit_event(sim_state, "construction_design_choice_made", {k: base[k] for k in ("project_id", "structure_type", "slot_id", "intended", "actor_held_requirement", "actor_requirement_justified", "intended_compliant", "repair", "episode", "actor_wrong_versions") if k in base})
        self._emit_event(sim_state, "construction_specification_realized", base)
        if record["slipped"]:
            self._emit_event(sim_state, "construction_execution_slip", {k: base[k] for k in ("project_id", "slot_id", "intended", "realized", "fidelity", "episode", "repair", "realized_compliant")})
        if not base["realized_compliant"]:
            self._emit_event(sim_state, "construction_build_error_introduced", {"project_id": project.get("id"), "cause": "specification_noncompliant", "slot_id": slot_id, "fidelity": record["fidelity"]})

    def _record_known_gaps_from_blockers(self, blockers, sim_state=None, project_id=None):
        gap_tokens = set()
        for blocker in blockers or []:
            text = str(blocker)
            if text.startswith("missing_expected_rule:"):
                rid = normalize_rule_token(text.split(":", 1)[1])
                if rid:
                    gap_tokens.add(f"missing_expected_rule:{rid}")
            elif text in {
                "missing_validation_rule_knowledge",
                "missing_task_prerequisite_rules",
                "insufficient_rule_knowledge",
                "insufficient_information_inspection",
            }:
                gap_tokens.add(text)
        if not gap_tokens:
            return
        self.known_gaps.update(gap_tokens)
        self._emit_event(
            sim_state,
            "dik_gap_identified",
            {"project_id": project_id, "gap_tokens": sorted(gap_tokens)},
        )

    def _closure_project_missing_expected_rules(self, project_id, environment):
        if not project_id or getattr(environment, "construction", None) is None:
            return []
        project = environment.construction.projects.get(project_id)
        if not isinstance(project, dict):
            return []
        provenance = project.get("provenance") or {}
        missing = [normalize_rule_token(r) for r in provenance.get("missing_expected_rules", []) if normalize_rule_token(r)]
        if missing:
            return sorted(set(missing))
        expected = [normalize_rule_token(r) for r in project.get("expected_rules", []) if normalize_rule_token(r)]
        held = {normalize_rule_token(r) for r in provenance.get("held_rule_ids_at_build", []) if normalize_rule_token(r)}
        return sorted(set(expected) - held)

    def _closure_live_missing_expected_rules(self, project_id, environment):
        if not project_id or getattr(environment, "construction", None) is None:
            return []
        project = environment.construction.projects.get(project_id)
        if not isinstance(project, dict):
            return []
        expected = {normalize_rule_token(r) for r in project.get("expected_rules", []) if normalize_rule_token(r)}
        if not expected:
            return []
        local_held = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        return sorted(expected - local_held)

    def _closure_missing_rules_from_blockers(self, blockers):
        missing = set()
        for token in list(blockers or []):
            text = str(token or "")
            if text.startswith("missing_expected_rule:"):
                rid = normalize_rule_token(text.split(":", 1)[1])
                if rid:
                    missing.add(rid)
        return sorted(missing)

    def _closure_repair_missing_rules(self, project_id, environment, blockers=None):
        blocker_rules = self._closure_missing_rules_from_blockers(blockers)
        live_rules = self._closure_live_missing_expected_rules(project_id, environment)
        if blocker_rules:
            if live_rules:
                return sorted(set(blocker_rules).intersection(set(live_rules)))
            return blocker_rules
        if live_rules:
            return live_rules
        return self._closure_project_missing_expected_rules(project_id, environment)

    def _closure_pointer_exhaustion_key(self, project_id, blocker_signature, source_id):
        return f"{str(project_id or '')}|{str(blocker_signature or '')}|{str(source_id or '')}"

    def _is_active_closure_owner(self, project_id, environment):
        if not project_id:
            return False
        project = (getattr(environment, "construction", None) or object()).projects.get(project_id) if getattr(environment, "construction", None) else None
        if not isinstance(project, dict):
            return False
        owner = str(project.get("closure_owner") or "")
        closure_status = str(project.get("closure_status") or "")
        return bool(owner == self.name and closure_status in {"assigned", "in_progress"})

    def _can_offer_blocker_specific_support(self, project_id, environment, sim_state=None):
        if not project_id:
            return False
        _match, missing_rules = self._construction_rule_match(project_id, environment=environment, sim_state=sim_state, include_team=True)
        missing_rules = {normalize_rule_token(r) for r in (missing_rules or []) if normalize_rule_token(r)}
        if not missing_rules:
            return False
        local_rules = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}
        return bool(local_rules.intersection(missing_rules))

    def _set_closure_source_pointer(
        self,
        *,
        project_id,
        blocker_signature,
        source_id,
        missing_rule_ids=None,
        sim_state=None,
        ttl_s=10.0,
    ):
        state = self.project_closure_state
        if not (state.get("active") and str(state.get("project_id") or "") == str(project_id or "")):
            return False
        source_id = self._normalize_packet_name(source_id)
        if not source_id:
            return False
        exhaustion_key = self._closure_pointer_exhaustion_key(project_id, blocker_signature, source_id)
        exhausted_state = (state.get("source_pointer_exhaustion", {}) or {}).get(exhaustion_key, {})
        if exhausted_state.get("exhausted"):
            self._emit_event(
                sim_state,
                "pointed_source_obligation_deferred",
                {
                    "project_id": project_id,
                    "blocker_signature": str(blocker_signature or ""),
                    "source_id": source_id,
                    "reason": exhausted_state.get("reason", "exhausted_for_signature"),
                },
            )
            return False
        now_ts = self._tracker_now(sim_state)
        state["source_pointer"] = {
            "project_id": str(project_id),
            "blocker_signature": str(blocker_signature or ""),
            "source_id": source_id,
            "missing_rule_ids": sorted({normalize_rule_token(r) for r in (missing_rule_ids or []) if normalize_rule_token(r)}),
            "pointed_source_project_id": str(project_id),
            "pointed_source_blocker_signature": str(blocker_signature or ""),
            "pointed_source_id": source_id,
            "attempt_count": 0,
            "pointed_source_attempt_count": 0,
            "pointed_source_exhausted": False,
            "last_attempt_tick": None,
            "last_attempt_reason": None,
            "expires_at": now_ts + max(4.0, float(ttl_s)),
            "active": True,
        }
        self._emit_event(
            sim_state,
            "closure_source_pointer_committed",
            {
                "project_id": project_id,
                "blocker_signature": str(blocker_signature or ""),
                "source_id": source_id,
                "missing_rule_ids": sorted({normalize_rule_token(r) for r in (missing_rule_ids or []) if normalize_rule_token(r)}),
            },
        )
        self._emit_event(
            sim_state,
            "pointed_source_obligation_activated",
            {
                "project_id": project_id,
                "blocker_signature": str(blocker_signature or ""),
                "source_id": source_id,
            },
        )
        return True

    def _active_closure_source_pointer(self, *, project_id=None, blocker_signature=None, sim_state=None):
        state = self.project_closure_state
        pointer = dict(state.get("source_pointer") or {})
        if not pointer or not pointer.get("active"):
            return None
        now_ts = self._tracker_now(sim_state)
        if float(pointer.get("expires_at", 0.0) or 0.0) < now_ts:
            state["source_pointer"] = {}
            return None
        active_project_id = str(project_id or state.get("project_id") or "")
        if active_project_id and str(pointer.get("project_id") or "") != active_project_id:
            return None
        expected_signature = str(blocker_signature or state.get("repair_blocker_signature") or "")
        if expected_signature and str(pointer.get("blocker_signature") or "") != expected_signature:
            state["source_pointer"] = {}
            return None
        exhaustion_key = self._closure_pointer_exhaustion_key(pointer.get("project_id"), pointer.get("blocker_signature"), pointer.get("source_id"))
        exhausted_state = (state.get("source_pointer_exhaustion", {}) or {}).get(exhaustion_key, {})
        if exhausted_state.get("exhausted"):
            state["source_pointer"] = {}
            return None
        if int(pointer.get("attempt_count", 0) or 0) >= 2:
            pointer["pointed_source_exhausted"] = True
            state["source_pointer"] = {}
            self._emit_event(
                sim_state,
                "closure_source_pointer_exhausted",
                {
                    "project_id": pointer.get("project_id"),
                    "source_id": pointer.get("source_id"),
                    "attempt_count": int(pointer.get("attempt_count", 0) or 0),
                },
            )
            self._emit_event(
                sim_state,
                "pointed_source_obligation_exhausted",
                {
                    "project_id": pointer.get("project_id"),
                    "source_id": pointer.get("source_id"),
                    "attempt_count": int(pointer.get("attempt_count", 0) or 0),
                },
            )
            return None
        return pointer

    def _is_closure_relevant_inspect_target(self, source_id, project_id, environment, *, blockers=None, sim_state=None):
        source_id = self._normalize_packet_name(source_id)
        if not source_id or not project_id:
            return False
        state = self.project_closure_state
        if not (state.get("active") and str(state.get("project_id")) == str(project_id)):
            return False
        allowed, _reason = self._agent_can_target_information_source(source_id, environment)
        if not allowed:
            return False

        missing_rules = self._closure_repair_missing_rules(project_id, environment, blockers=blockers)
        if not missing_rules:
            return False

        critical_targets = self._critical_unmet_source_targets(sim_state, environment)
        if critical_targets:
            if source_id not in critical_targets:
                return False
        elif source_id == "Team_Info":
            # During closure, do not treat Team_Info as broadly closure-relevant
            # without explicit local evidence.
            return False

        repair_unchanged = int(state.get("repair_unchanged_count", 0) or 0)
        signature = str(state.get("repair_blocker_signature") or "")
        memory = self.source_memory_state.get(source_id, {})
        exhaustion = self.source_exhaustion_state.get(source_id, {})
        stalled_inspects = int(self.inspect_stall_counts.get(source_id, 0) or 0)
        exhausted = bool(exhaustion.get("exhausted_for_acquisition", exhaustion.get("exhausted")))

        if source_id == "Team_Info":
            if exhausted:
                return False
            if stalled_inspects >= 2:
                return False
            if signature and repair_unchanged >= 1 and bool(memory.get("ever_inspected")):
                # Same closure blocker persisted after team refresh; suppress repeat.
                return False
        elif source_id == f"{self.role}_Info":
            if critical_targets and source_id not in critical_targets:
                return False
            if repair_unchanged >= 2 and (exhausted or stalled_inspects >= 2):
                return False
        else:
            if repair_unchanged >= 2 and (exhausted or stalled_inspects >= 2):
                return False
        return True

    def _closure_blocker_signature(self, project_id, blockers, environment):
        missing_rules = self._closure_repair_missing_rules(project_id, environment, blockers=blockers)
        return f"{project_id}|{','.join(sorted({str(b) for b in (blockers or [])}))}|{','.join(missing_rules)}"

    def _closure_repair_retry_bucket(self, project_id, signature):
        state = self.project_closure_state
        buckets = state.setdefault("repair_retry_state", {})
        key = f"{project_id}|{signature}"
        bucket = buckets.get(key)
        if not isinstance(bucket, dict):
            bucket = {
                "project_id": str(project_id or ""),
                "signature": str(signature or ""),
                "requests": {},
                "failed_categories": {},
                "unsatisfiable_exact": set(),
                "exhausted": False,
            }
            buckets[key] = bucket
        return bucket

    def _closure_repair_strategy_for(self, project_id, signature, recipient):
        recipient = str(recipient or "")
        bucket = self._closure_repair_retry_bucket(project_id, signature)
        failed = set(bucket.get("failed_categories", {}).get(recipient, []) or [])
        for category in ["exact_rule", "precursor_info", "source_pointer", "recheck_commitment", "teammate_redirect"]:
            if category not in failed:
                return category
        return "no_useful_response"

    def _should_send_closure_repair_request(self, request_message, recipient_name, *, sim_state=None):
        project_id = str(request_message.get("project_id") or "")
        signature = str(self.project_closure_state.get("repair_blocker_signature") or "")
        if not project_id or not signature:
            return True
        requested_ids = sorted({str(item) for item in (request_message.get("content", []) or []) if str(item)})
        key = f"{project_id}|{signature}|{recipient_name}|{','.join(requested_ids)}"
        now_ts = self._tracker_now(sim_state)
        cooldown_s = 3.0
        max_retries = 2
        bucket = self._closure_repair_retry_bucket(project_id, signature)
        strategy = self._closure_repair_strategy_for(project_id, signature, recipient_name)
        if strategy == "no_useful_response":
            bucket["exhausted"] = True
            self._emit_event(
                sim_state,
                "closure_repair_strategy_exhausted",
                {"project_id": project_id, "blocker_signature": signature, "recipient": recipient_name},
            )
            return False
        key_with_strategy = f"{key}|{strategy}"
        if strategy == "exact_rule":
            unsat = bucket.get("unsatisfiable_exact", set()) or set()
            if f"{recipient_name}|{','.join(requested_ids)}" in unsat:
                self._emit_event(
                    sim_state,
                    "closure_repair_request_suppressed",
                    {
                        "project_id": project_id,
                        "blocker_signature": signature,
                        "recipient": recipient_name,
                        "request_category": strategy,
                        "reason": "exact_rule_unsatisfiable_for_recipient",
                    },
                )
                return False
        record = dict(bucket.get("requests", {}).get(key_with_strategy) or {})
        if record:
            elapsed = now_ts - float(record.get("last_ts", 0.0) or 0.0)
            retries = int(record.get("retries", 0) or 0)
            if retries >= max_retries and elapsed < cooldown_s:
                self._emit_event(
                    sim_state,
                    "closure_repair_request_suppressed",
                    {
                        "project_id": project_id,
                        "blocker_signature": signature,
                        "recipient": recipient_name,
                        "request_category": strategy,
                        "reason": "deduplicated_retry_budget",
                        "retries": retries,
                    },
                )
                return False
            self._emit_event(
                sim_state,
                "closure_repair_retry_allowed_after_cooldown",
                {
                    "project_id": project_id,
                    "blocker_signature": signature,
                    "recipient": recipient_name,
                    "request_category": strategy,
                    "elapsed_s": elapsed,
                    "retries": retries + 1,
                },
            )
        bucket.setdefault("requests", {})[key_with_strategy] = {"last_ts": now_ts, "retries": int(record.get("retries", 0) or 0) + 1}
        request_message["request_modes"] = [strategy]
        request_message["closure_blocker_signature"] = signature
        self._emit_event(
            sim_state,
            "closure_repair_strategy_chosen",
            {"project_id": project_id, "blocker_signature": signature, "recipient": recipient_name, "request_category": strategy},
        )
        return True

    def _closure_support_focus_exhausted(self, signature):
        support = self.project_closure_state.setdefault("support_focus_state", {})
        last = str(support.get("last_signature") or "")
        if signature != last:
            support["last_signature"] = signature
            support["unchanged_count"] = 0
            support["exhausted"] = False
            return False
        support["unchanged_count"] = int(support.get("unchanged_count", 0) or 0) + 1
        if int(support.get("unchanged_count", 0) or 0) >= 2:
            support["exhausted"] = True
        return bool(support.get("exhausted"))

    def _update_closure_repair_state(self, project_id, blockers, environment, *, sim_state=None, origin="runtime"):
        state = self.project_closure_state
        if not (state.get("active") and project_id and state.get("project_id") == project_id):
            return {"changed": True, "stalled": False, "signature": None, "unchanged_count": 0}
        previous_missing_rules = [normalize_rule_token(r) for r in list(state.get("repair_missing_rule_ids") or []) if normalize_rule_token(r)]
        previous_signature = str(state.get("repair_blocker_signature") or "")
        if not previous_missing_rules and previous_signature and "|" in previous_signature:
            previous_missing_rules = [
                normalize_rule_token(r)
                for r in previous_signature.split("|")[-1].split(",")
                if normalize_rule_token(r)
            ]
        current_missing_rules = self._closure_repair_missing_rules(project_id, environment, blockers=blockers)
        signature = self._closure_blocker_signature(project_id, blockers, environment)
        last_signature = state.get("repair_blocker_signature")
        changed = bool(signature != last_signature)
        unchanged_count = 0 if changed else int(state.get("repair_unchanged_count", 0) or 0) + 1
        state["repair_mode"] = True
        state["repair_blocker_signature"] = signature
        state["repair_unchanged_count"] = unchanged_count
        state["repair_missing_rule_ids"] = list(current_missing_rules)
        pointer = dict(state.get("source_pointer") or {})
        if pointer:
            if (
                str(pointer.get("project_id") or "") != str(project_id)
                or str(pointer.get("blocker_signature") or "") != str(signature)
                or not current_missing_rules
            ):
                state["source_pointer"] = {}
        if sorted(set(current_missing_rules)) != sorted(set(previous_missing_rules)):
            self._emit_event(
                sim_state,
                "closure_missing_rules_updated",
                {
                    "project_id": project_id,
                    "origin": origin,
                    "before_missing_rule_ids": sorted(set(previous_missing_rules)),
                    "after_missing_rule_ids": sorted(set(current_missing_rules)),
                },
            )
        if changed:
            state["repair_retry_state"] = {
                key: value
                for key, value in (state.get("repair_retry_state", {}) or {}).items()
                if str(value.get("project_id", "")) == str(project_id)
                and str(value.get("signature", "")) == str(signature)
            }
            self._emit_event(
                sim_state,
                "closure_repair_episode_started",
                {"project_id": project_id, "origin": origin, "blockers": sorted({str(b) for b in (blockers or [])}), "blocker_signature": signature},
            )
        elif unchanged_count >= 1:
            self._emit_event(
                sim_state,
                "closure_repair_escalated",
                {"project_id": project_id, "origin": origin, "unchanged_count": unchanged_count},
            )
        stalled = bool(not changed and unchanged_count >= 3 and origin in {"local_refresh", "cached_plan", "translation"})
        if stalled:
            payload = {
                "project_id": project_id,
                "origin": origin,
                "blockers": sorted({str(b) for b in (blockers or [])}),
                "unchanged_count": unchanged_count,
            }
            self._emit_event(sim_state, "closure_episode_epistemic_repair_stalled", payload)
            self._register_no_progress(
                sim_state,
                kind="closure_epistemic_repair_stalled",
                detail={"project_id": project_id, "unchanged_count": unchanged_count},
            )
        return {"changed": changed, "stalled": stalled, "signature": signature, "unchanged_count": unchanged_count}

    def generate_message(self, recipient_name=None, *, include_requests=True, include_unsolicited=True):
        messages = []
        self._unsolicited_used = False
        self._provided_element_ids = []  # exact DIK ids transmitted in this exchange (logged on communication_exchange)
        self._provision_solicited = False  # True only when the provision answered an explicit prior request from the recipient
        role_source = f"{self.role}_Info"
        role_mem = self.source_memory_state.get(role_source, {})
        pending_role_share = set(role_mem.get("pending_role_share_ids", []))
        closure_project_id = self.project_closure_state.get("project_id") if self.project_closure_state.get("active") else None
        closure_missing_rule_ids = []
        closure_signature = str(self.project_closure_state.get("repair_blocker_signature") or "")
        if closure_project_id and closure_signature:
            signature_parts = closure_signature.split("|")
            if len(signature_parts) >= 3 and signature_parts[0] == str(closure_project_id):
                closure_missing_rule_ids = [normalize_rule_token(r) for r in signature_parts[2].split(",") if normalize_rule_token(r)]
        requested = set()
        self._response_request_id = None
        if recipient_name and self.request_ledger.open_record(recipient_name) is not None:
            requested.update(self.request_ledger.actionable(recipient_name, self._held_tokens())[0])  # only what this agent holds
        if requested:
            data_payload, info_payload, rule_payload = self._build_dik_payload_for_ids(requested)
            if data_payload:
                messages.append({"type": "TDP", "content": data_payload, "sender": self.name})
            if info_payload:
                messages.append({"type": "TIP", "content": info_payload, "sender": self.name})
            if rule_payload:
                messages.append({"type": "TKP", "content": rule_payload, "sender": self.name})
            shared_ids = {f"data:{d.id}" for d in data_payload} | {f"information:{i.id}" for i in info_payload} | {f"rule:{normalize_rule_token(r)}" for r in rule_payload}
            self._provided_element_ids = sorted(shared_ids)
            self._provision_solicited = bool(shared_ids)
            if shared_ids:
                self._response_request_id = (self.request_ledger.open_record(recipient_name) or {}).get("request_id")
            if pending_role_share and shared_ids:
                remaining = sorted(pending_role_share - shared_ids)
                self.source_memory_state.setdefault(role_source, {})["pending_role_share_ids"] = remaining
                if not remaining:
                    self.source_memory_state.setdefault(role_source, {})["role_contribution_shared"] = True
        elif pending_role_share and include_unsolicited:
            self._unsolicited_used = True
            data_payload, info_payload, rule_payload = self._build_dik_payload_for_ids(set(sorted(pending_role_share)[:3]))
            if data_payload:
                messages.append({"type": "TDP", "content": data_payload, "sender": self.name})
            if info_payload:
                messages.append({"type": "TIP", "content": info_payload, "sender": self.name})
            if rule_payload:
                messages.append({"type": "TKP", "content": rule_payload, "sender": self.name})
            shared_ids = {f"data:{d.id}" for d in data_payload} | {f"information:{i.id}" for i in info_payload} | {f"rule:{normalize_rule_token(r)}" for r in rule_payload}
            self._provided_element_ids = sorted(shared_ids)
            self._provision_solicited = False
            if shared_ids:
                remaining = sorted(pending_role_share - shared_ids)
                self.source_memory_state.setdefault(role_source, {})["pending_role_share_ids"] = remaining
                self.source_memory_state.setdefault(role_source, {})["role_contribution_shared"] = not bool(remaining)
        self._reconcile_known_gaps(None)  # never request what is already held
        missing_ids = self._extract_requested_dik_ids(self.known_gaps)
        if closure_project_id and self.project_closure_state.get("repair_mode") and closure_missing_rule_ids:
            anchored = {f"rule:{rid}" for rid in closure_missing_rule_ids}
            non_rule_ids = {mid for mid in set(missing_ids) if not str(mid).startswith("rule:")}
            missing_ids = sorted(set(anchored).union(non_rule_ids))
        if missing_ids and include_requests:
            req_message = {"type": "TKRQ", "content": sorted(missing_ids), "sender": self.name}
            if closure_project_id and closure_missing_rule_ids:
                req_message["project_id"] = closure_project_id
                req_message["missing_expected_rules"] = list(closure_missing_rule_ids)
                if int(self.project_closure_state.get("repair_unchanged_count", 0) or 0) >= 1:
                    req_message["request_modes"] = ["exact_rule", "precursor_info", "source_pointer", "recheck_commitment", "teammate_redirect"]
            messages.append(req_message)
        if self.current_goal():
            messages.append({"type": "TGTO", "content": self.current_goal()["goal"], "sender": self.name})
        return messages

    def communicate_with(self, other_agent, sim_state=None, mode="provide"):
        """One exchange. COMMUNICATE ("provide") carries provision/goal/plan content; REQUEST_ASSISTANCE ("request") carries
        the agent's recognized DIK gaps. Push and request are therefore distinct behaviours, not generic talk."""
        messages = self.generate_message(recipient_name=other_agent.name, include_requests=(mode == "request"), include_unsolicited=(mode != "request"))
        unsolicited_used = bool(getattr(self, "_unsolicited_used", False))
        if sim_state is not None:
            active_team_plan = self.known_plan_summary_for_sharing(sim_state)  # only a plan this agent has itself read, received or authored
            if isinstance(active_team_plan, dict) and active_team_plan:
                plan_id = str(active_team_plan.get("plan_id", "") or "")
                if plan_id:
                    messages.append(
                        {
                            "type": CommunicationIntent.TPP.value,
                            "sender": self.name,
                            "content": {
                                "plan_id": plan_id,
                                "status": active_team_plan.get("status"),
                                "goal_summary": active_team_plan.get("goal_summary"),
                                "project_targets": list(active_team_plan.get("project_targets", [])),
                                "assignments_by_role": dict(active_team_plan.get("assignments_by_role", {})),
                                "trigger_reason": active_team_plan.get("trigger_reason"),
                                "blocked_reasons": list(active_team_plan.get("blocked_reasons", [])),
                                "proposed_by": active_team_plan.get("proposed_by"),
                                "review_at": active_team_plan.get("review_at"),
                                "expires_at": active_team_plan.get("expires_at"),
                                "supersedes_plan_id": active_team_plan.get("supersedes_plan_id"),
                                "plan_event_time": active_team_plan.get("plan_event_time"),
                            },
                        }
                    )
            routed_pending = []
            carry_forward = []
            pending = list(self.team_plan_state.get("pending_outbound_plan_responses", []) or [])
            pending.extend(list(self.team_plan_state.get("pending_outbound_messages", []) or []))
            for msg in pending:
                intended = str(msg.get("recipient", "") or "")
                if intended and intended != other_agent.name:
                    carry_forward.append(msg)
                else:
                    routed_pending.append(msg)
            if routed_pending:
                messages.extend(routed_pending)
            self.team_plan_state["pending_outbound_plan_responses"] = []
            self.team_plan_state["pending_outbound_messages"] = carry_forward
        message_types = []
        receiver_dik_changed = False
        receiver_gap_reduced = False
        receiver_derivation_triggered = False
        response_categories = set()
        readiness_before = set(other_agent._build_readiness_blockers(sim_state.environment, sim_state=sim_state)) if sim_state is not None else set()
        closure_blockers_before = set()
        closure_project_id = other_agent.project_closure_state.get("project_id") if other_agent.project_closure_state.get("active") else None
        if sim_state is not None and closure_project_id:
            closure_decision = BrainDecision(
                selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                target_id=closure_project_id,
                confidence=0.7,
            )
            closure_blockers_before, _ = other_agent._construction_action_blockers(
                closure_decision,
                {"type": "idle", "decision_action": ExecutableActionType.VALIDATE_CONSTRUCTION.value, "project_id": closure_project_id},
                sim_state.environment,
                sim_state=sim_state,
            )
            closure_blockers_before = set(closure_blockers_before or [])
        response_request_id = getattr(self, "_response_request_id", None)
        responded_ids = sorted(self._provided_element_ids) if (self._provision_solicited and response_request_id) else []
        if sim_state is not None and self.request_ledger.open_record(other_agent.name) is not None:
            record = self.request_ledger.mark_attempt(other_agent.name)
            self._emit_event(sim_state, "dik_response_delivery_attempted", {"request_id": record["request_id"], "requester": other_agent.name, "will_provide": responded_ids})
        held_before_exchange = other_agent._held_tokens()
        for msg in messages:
            message_types.append(msg.get("type"))
            if sim_state is not None and msg.get("type") == "TKRQ" and msg.get("project_id"):
                if not self._should_send_closure_repair_request(msg, other_agent.name, sim_state=sim_state):
                    continue
                if hasattr(sim_state.environment, "construction"):
                    sim_state.environment.construction.record_validation_dialogue_event(
                        msg.get("project_id"),
                        event_type="validation_request_externalized",
                        actor=self.name,
                        payload={"to_agent": other_agent.name, "requested_ids": list(msg.get("content", []) or [])},
                        sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                    )
                self._emit_event(
                    sim_state,
                    "closure_repair_request_sent",
                    {
                        "project_id": msg.get("project_id"),
                        "blocker_signature": msg.get("closure_blocker_signature"),
                        "to_agent": other_agent.name,
                        "requested_ids": list(msg.get("content", []) or []),
                        "request_modes": list(msg.get("request_modes", []) or ["exact_rule"]),
                    },
                )
            if self._dik_errors_active():
                msg = self._stamp_transmitted_versions(msg, sim_state)
            outcome = other_agent.receive_message(msg, from_agent=self.name, sim_state=sim_state) or {}
            receiver_dik_changed = receiver_dik_changed or bool(outcome.get("dik_changed"))
            receiver_gap_reduced = receiver_gap_reduced or bool(outcome.get("known_gaps_reduced"))
            receiver_derivation_triggered = receiver_derivation_triggered or bool(outcome.get("derivation_triggered"))
            if outcome.get("response_category"):
                response_categories.add(str(outcome.get("response_category")))
        if sim_state is not None and responded_ids:
            now_resp = float(getattr(sim_state, "time", 0.0))
            record = self.request_ledger.mark_provided(other_agent.name, responded_ids, now_resp)
            acquired = sorted(set(responded_ids) & (other_agent._held_tokens() - held_before_exchange))
            self._emit_event(sim_state, "dik_response_provided", {"request_id": response_request_id, "requester": other_agent.name, "provided_ids": responded_ids,
                                                                   "unprovided_ids": sorted(self.request_ledger.outstanding_ids(record)) if record else [],
                                                                   "request_status": self.request_ledger.status(record) if record else None})
            self._emit_event(sim_state, "dik_request_uptake", {"request_id": response_request_id, "requester": other_agent.name, "provided_ids": responded_ids, "acquired_ids": acquired})
            if record is not None and record["closed_reason"]:
                self._emit_event(sim_state, "dik_request_closed", {"request_id": record["request_id"], "requester": record["requester"], "reason": record["closed_reason"], "provided_ids": sorted(record["delivered"]), "unprovided_ids": []})
        readiness_after = set(other_agent._build_readiness_blockers(sim_state.environment, sim_state=sim_state)) if sim_state is not None else set()
        readiness_unblocked = bool(readiness_before and len(readiness_after) < len(readiness_before))
        closure_blockers_after = set()
        if sim_state is not None and closure_project_id:
            closure_decision = BrainDecision(
                selected_action=ExecutableActionType.VALIDATE_CONSTRUCTION,
                target_id=closure_project_id,
                confidence=0.7,
            )
            closure_blockers_after, _ = other_agent._construction_action_blockers(
                closure_decision,
                {"type": "idle", "decision_action": ExecutableActionType.VALIDATE_CONSTRUCTION.value, "project_id": closure_project_id},
                sim_state.environment,
                sim_state=sim_state,
            )
            closure_blockers_after = set(closure_blockers_after or [])
        closure_blocker_reduced = bool(closure_blockers_before and len(closure_blockers_after) < len(closure_blockers_before))
        epistemic_types = {"TDP", "TIP", "TKP", "TKRQ", "TPS"}
        epistemic_exchange = any(t in epistemic_types for t in message_types)
        meaningful_exchange = bool(
            epistemic_exchange
            and (
                receiver_dik_changed
                or receiver_derivation_triggered
                or receiver_gap_reduced
                or readiness_unblocked
                or closure_blocker_reduced
                or bool(response_categories.difference({"no_useful_response", "unknown"}))
            )
        )

        metrics = self.experimental_metrics
        if any(t in {"TDP", "TIP", "TKP"} for t in message_types):
            metrics["provision_attempts"] += 1
            metrics["provision_successes"] += int(bool(receiver_dik_changed))
            metrics["unsolicited_provision_attempts"] += int(unsolicited_used)
        if "TKRQ" in message_types:
            metrics["request_attempts"] += 1
            now_req = float(getattr(sim_state, "time", 0.0))
            for msg in messages:
                if msg.get("type") == "TKRQ":
                    for token in msg.get("content", []) or []:
                        kind, _, eid = str(token).partition(":")
                        if kind in {"data", "information"} and eid:
                            self.outstanding_dik_requests.setdefault(eid, now_req)
        # Update Theory of Mind estimates
        if other_agent._should_apply_tom_update():
            # Evidence-grounded update: the receiver learns that the sender holds what the sender actually put in its messages
            # (and the sender knows the receiver now holds what it sent). Nothing is read from the other agent's mental model.
            now_tom = float(getattr(sim_state, "time", 0.0)) if sim_state is not None else 0.0
            provided_tokens, _ = self._message_dik_tokens(messages)
            entry = other_agent._tom_entry(self.name)
            entry["goals"] = [self.goal] if self.goal else []
            entry["requested_dik_ids"] = set()
            other_agent._tom_record(self.name, provided_tokens, "communicated_provision", now_tom, holds=True)
            asked = {t for msg in messages if msg.get("type") == "TKRQ" for t in self._extract_requested_dik_ids(msg.get("content") or [])}
            if asked:
                other_agent._tom_record(self.name, asked, "stated_request", now_tom, holds=False)
            if provided_tokens:
                self._tom_record(other_agent.name, provided_tokens, "provided_by_me", now_tom, holds=True)
            if sim_state is not None:
                other_agent._emit_event(sim_state, "teammate_model_updated", {"teammate": self.name, "source": "communication_exchange", "evidence_provided": len(provided_tokens), "evidence_stated_lack": len(asked)})
        elif sim_state is not None:
            other_agent._emit_event(sim_state, "teammate_model_update_degraded", {"teammate": self.name, "source": "communication_exchange"})

        # Physiological cost of talking
        self.update_physiology(exertion=0.1, speaking=True)
        other_agent.update_physiology(exertion=0.1, speaking=True)

        self.activity_log.append(f"Communicated with {other_agent.name}")
        if sim_state is not None:
            sim_state.logger.log_event(
                sim_state.time,
                "communication_exchange",
                {
                    "sender": self.name,
                    "receiver": other_agent.name,
                    "message_types": message_types,
                    "provided_element_ids": list(getattr(self, "_provided_element_ids", []) or []),
                    "solicited": bool(getattr(self, "_provision_solicited", False)),
                    "meaningful": meaningful_exchange,
                    "receiver_dik_changed": receiver_dik_changed,
                    "receiver_gap_reduced": receiver_gap_reduced,
                    "receiver_derivation_triggered": receiver_derivation_triggered,
                    "receiver_readiness_unblocked": readiness_unblocked,
                    "receiver_closure_blocker_reduced": closure_blocker_reduced,
                    "receiver_blockers_before": sorted(readiness_before),
                    "receiver_blockers_after": sorted(readiness_after),
                    "receiver_closure_blockers_before": sorted(closure_blockers_before),
                    "receiver_closure_blockers_after": sorted(closure_blockers_after),
                    "response_categories": sorted(response_categories),
                },
            )
        self.communication_state["last_exchange_effects"] = {
            "receiver": other_agent.name,
            "meaningful": meaningful_exchange,
            "receiver_dik_changed": receiver_dik_changed,
            "receiver_gap_reduced": receiver_gap_reduced,
            "receiver_derivation_triggered": receiver_derivation_triggered,
            "receiver_readiness_unblocked": readiness_unblocked,
            "receiver_closure_blocker_reduced": closure_blocker_reduced,
            "response_categories": sorted(response_categories),
        }
        other_agent.communication_state["last_exchange_effects"] = dict(self.communication_state["last_exchange_effects"])
        if meaningful_exchange and sim_state is not None:
            self.communication_state["last_meaningful_exchange_time"] = float(sim_state.time)
            self.communication_state["last_meaningful_exchange_with"] = other_agent.name
            other_agent.communication_state["last_meaningful_exchange_time"] = float(sim_state.time)
            other_agent.communication_state["last_meaningful_exchange_with"] = self.name
        if receiver_dik_changed:
            other_agent._trigger_epistemic_update_pipeline(sim_state=sim_state, trigger_source=f"communication:{self.name}")
        return self.communication_state["last_exchange_effects"]

    def receive_message(self, message, from_agent=None, sim_state=None):
        sender = message.get("sender")
        if not sender:
            sender = from_agent

        if sender not in self.theory_of_mind:
            self.theory_of_mind[sender] = {"goals": [], "knowledge_ids": set(), "last_seen": None}

        mtype = message.get("type")
        mtype = LEGACY_COMMUNICATION_TYPE_MAP.get(mtype, mtype)
        content = message.get("content", [])
        dik_changed = False
        self._last_received_dik_changed = False
        direct_rule_additions = 0
        response_category = None
        blocker_relevant_refresh = False
        relevant_project_ids = set()
        known_gaps_before = len(self.known_gaps)
        readiness_before = set(self._build_readiness_blockers(sim_state.environment, sim_state=sim_state)) if sim_state is not None else set()
        rules_before = len(self.mental_model["knowledge"].rules)
        if mtype in {"TKRQ", "TKP", "TIP", "TDP"} and sim_state is not None:
            self.communication_state["last_received_epistemic_time"] = float(sim_state.time)
            history = list(self.communication_state.get("last_received_epistemic_types", []) or [])
            history.append(str(mtype))
            self.communication_state["last_received_epistemic_types"] = history[-6:]

        if mtype in {"TDP", "TIP"} and sender:
            fresh = [x for x in content if x not in self.mental_model["data" if mtype == "TDP" else "information"]]
            if fresh:
                self.received_dik_from[sender] = int(self.received_dik_from.get(sender, 0)) + len(fresh)
        dik_on = mtype in {"TDP", "TIP", "TKP"} and (self._dik_errors_active() or bool(message.get("variants")))
        delivered_variants = dict(message.get("variants") or {})
        transmission_errors = set(message.get("transmission_errors") or [])
        sender_role = self._agent_role_by_name(sim_state, sender) if dik_on else ""

        def _encode(eid, newly):
            self._encode_dik_version(eid, delivered_variants.get(eid, 0), sim_state, via="communication", source=sender, source_role=sender_role,
                                     newly_acquired=newly, transmission_error=eid in transmission_errors)

        if mtype == "TDP":
            for d in content:
                if dik_on:
                    newly = d not in self.mental_model["data"]
                    self.mental_model["data"].add(d)
                    _encode(d.id, newly)
                    if not newly:
                        continue
                    self.mental_model["data"].discard(d)  # re-added below so the ordinary acquisition bookkeeping runs unchanged
                if d not in self.mental_model["data"]:
                    self.mental_model["data"].add(d)
                    dik_changed = True
                    self.known_gaps.discard(f"data:{d.id}")
                    if self.name not in d.acquired_by:
                        d.acquired_by[self.name] = {"mode": "shared", "from": sender}
                    DIK_LOG.append({
                        "time": getattr(self, "current_time", 0.0),
                        "agent": self.name,
                        "type": "Data",
                        "id": d.id,
                        "mode": "shared",
                        "from": sender
                    })

        elif mtype == "TIP":
            for info in content:
                if dik_on:
                    newly = info not in self.mental_model["information"]
                    self.mental_model["information"].add(info)
                    _encode(info.id, newly)
                    if not newly:
                        continue
                    self.mental_model["information"].discard(info)
                if info not in self.mental_model["information"]:
                    self.mental_model["information"].add(info)
                    dik_changed = True
                    self.known_gaps.discard(f"information:{info.id}")
                    if self.name not in info.acquired_by:
                        info.acquired_by[self.name] = {"mode": "shared", "from": sender}
                    DIK_LOG.append({
                        "time": getattr(self, "current_time", 0.0),
                        "agent": self.name,
                        "type": "Information",
                        "id": info.id,
                        "mode": "shared",
                        "from": sender
                    })

        elif mtype == "TKP":
            for rule in content:
                if dik_on and rule in self.mental_model["knowledge"].rules:
                    _encode(normalize_rule_token(rule), False)
                    continue
                if rule not in self.mental_model["knowledge"].rules:
                    inferred_from = self.theory_of_mind[sender].get("knowledge_ids", [])
                    self.mental_model["knowledge"].add_rule(rule, inferred_from)
                    if dik_on:
                        _encode(normalize_rule_token(rule), True)
                    dik_changed = True
                    rid = normalize_rule_token(rule)
                    self.known_gaps.discard(f"rule:{rid}")
                    self.known_gaps.discard(f"missing_expected_rule:{rid}")
                    direct_rule_additions += 1
                    DIK_LOG.append({
                        "time": getattr(self, "current_time", 0.0),
                        "agent": self.name,
                        "type": "Knowledge",
                        "id": rule,
                        "mode": "shared",
                        "from": sender
                    })

        elif mtype == "TGTO":
            self.theory_of_mind[sender]["goals"] = [content]

        elif mtype == "TKRQ":
            requested_ids = self._extract_requested_dik_ids(content if isinstance(content, list) else [content])
            # A received request is the SENDER's information need, not a gap in this agent's own knowledge: it is kept
            # apart from known_gaps (which holds only this agent's self-recognized gaps).
            request_record = None
            if sender:
                self.theory_of_mind[sender]["requested_dik_ids"] = set(requested_ids)
                request_record, _new = self.request_ledger.receive(
                    sender, requested_ids, float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)) or 0.0), project_id=message.get("project_id")
                )
            if requested_ids:
                data_payload, info_payload, rule_payload = self._build_dik_payload_for_ids(requested_ids)
                requested_modes = [str(mode) for mode in (message.get("request_modes", []) or ["exact_rule"]) if str(mode)]
                preferred_mode = requested_modes[0] if requested_modes else "exact_rule"
                prioritized_for_closure = False
                if sim_state is not None and sender and hasattr(sim_state.environment, "construction"):
                    for project in sim_state.environment.construction.projects.values():
                        if not isinstance(project, dict):
                            continue
                        if str(project.get("closure_owner") or "") != sender:
                            continue
                        missing_rules = {
                            f"rule:{normalize_rule_token(r)}"
                            for r in (project.get("provenance", {}) or {}).get("missing_expected_rules", [])
                            if normalize_rule_token(r)
                        }
                        if missing_rules.intersection(requested_ids):
                            prioritized_for_closure = True
                            self._emit_event(
                                sim_state,
                                "closure_epistemic_request_prioritized",
                                {"from_agent": sender, "project_id": project.get("id"), "requested_ids": sorted(requested_ids)},
                            )
                            break
                # The recipient's Pilot decides whether and when to answer (the request stays in request_ledger as a response
                # opportunity). The Mecha no longer queues DIK payloads on its behalf.
                queue = self.team_plan_state.setdefault("pending_outbound_messages", [])
                requested_rules = [
                    normalize_rule_token(item.split(":", 1)[1])
                    for item in requested_ids
                    if str(item).startswith("rule:")
                ]
                role_source = f"{self.role}_Info"
                response_category = "state_uncertainty"
                if rule_payload:
                    response_category = "state_support"
                elif preferred_mode == "teammate_redirect":
                    redirect = next(
                        (
                            teammate
                            for teammate, model in (self.theory_of_mind or {}).items()
                            if teammate != sender
                            and set(model.get("knowledge_ids", set()) or set()).intersection({r for r in requested_rules if r})
                        ),
                        None,
                    )
                    response_category = "propose_source_check" if redirect else "state_uncertainty"
                elif info_payload or data_payload:
                    response_category = "partial_support"
                elif requested_rules:
                    response_category = "propose_source_check"
                elif self._has_packet_access(role_source):
                    response_category = "propose_source_check"

                tps_payload = {
                    "project_id": message.get("project_id"),
                    "closure_blocker_signature": message.get("closure_blocker_signature"),
                    "response_category": response_category,
                    "requested_ids": sorted(requested_ids),
                    "requested_rule_ids": requested_rules,
                    "preferred_mode": preferred_mode,
                }
                if response_category == "source_pointer":
                    tps_payload["source_id"] = role_source
                    tps_payload["note"] = "No exact rule held locally; relevant packet/source identified."
                if response_category == "propose_source_check":
                    tps_payload["source_id"] = role_source
                    tps_payload["note"] = "Will re-check local role packet for requested epistemic support."
                    self.communication_state["closure_recheck_pending"] = {
                        "project_id": str(message.get("project_id") or ""),
                        "signature": str(message.get("closure_blocker_signature") or ""),
                        "requested_rule_ids": sorted({normalize_rule_token(r) for r in requested_rules if normalize_rule_token(r)}),
                        "recipient": sender,
                        "source_id": role_source,
                        "attempt_count": 0,
                        "expires_at": float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))) + 10.0,
                    }
                    self._force_recovery_pivot(
                        sim_state,
                        to_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE.value,
                        reason=f"closure_recheck_commitment:{message.get('project_id')}",
                        ttl_s=7.0,
                    )
                if response_category == "teammate_redirect":
                    redirect = next(
                        (
                            teammate
                            for teammate, model in (self.theory_of_mind or {}).items()
                            if teammate != sender
                            and set(model.get("knowledge_ids", set()) or set()).intersection({r for r in requested_rules if r})
                        ),
                        None,
                    )
                    tps_payload["redirect_teammate"] = redirect
                semantic_support_available = False
                project_id = str(message.get("project_id") or "")
                if preferred_mode == "exact_rule" and not rule_payload and requested_rules and sim_state is not None and project_id:
                    project = (getattr(sim_state.environment, "construction", None) or object()).projects.get(project_id) if getattr(sim_state.environment, "construction", None) is not None else None
                    semantic_support_ids = self._project_semantic_support_rule_ids(project, local_rules={normalize_rule_token(r) for r in self.mental_model["knowledge"].rules if normalize_rule_token(r)}, team_rules=set())
                    semantic_support_classes = {self._rule_dependency_support_class(r) for r in semantic_support_ids if self._rule_dependency_support_class(r)}
                    for rid in requested_rules:
                        support_class = self._rule_dependency_support_class(rid)
                        if support_class and support_class in semantic_support_classes:
                            semantic_support_available = True
                            break
                if semantic_support_available and response_category not in {"state_support", "partial_support"}:
                    response_category = "partial_support"
                    tps_payload["semantic_support_available"] = True
                if preferred_mode == "exact_rule" and not rule_payload and response_category != "state_support" and not semantic_support_available:
                    tps_payload["exact_rule_unavailable"] = True
                    self._emit_event(
                        sim_state,
                        "closure_repair_exact_rule_unsatisfiable",
                        {
                            "project_id": message.get("project_id"),
                            "from_agent": sender,
                            "requested_rule_ids": requested_rules,
                            "recipient": self.name,
                        },
                    )
                # The closure-dialogue status (TPS: a category such as "state_support" or "state_uncertainty") is still queued as before; it
                # carries no DIK content. Any DIK actually provided is a Pilot-selected response (request_ledger / response affordance).
                queue.append({"type": "TPS", "sender": self.name, "recipient": sender, "content": tps_payload})
                self._emit_event(
                    sim_state,
                    "dik_request_received",
                    {
                        "request_id": (request_record or {}).get("request_id"),
                        "from_agent": sender,
                        "requested_ids": sorted(requested_ids),
                        "respondable_count": len(data_payload) + len(info_payload) + len(rule_payload),
                        "project_id": message.get("project_id"),
                    },
                )
                self._emit_event(
                    sim_state,
                    "closure_repair_response_category",
                    {
                        "from_agent": sender,
                        "project_id": message.get("project_id"),
                        "response_category": response_category,
                        "closure_blocker_signature": message.get("closure_blocker_signature"),
                    },
                )
                if sim_state is not None and message.get("project_id") and hasattr(sim_state.environment, "construction"):
                    c_mgr = sim_state.environment.construction
                    evt_map = {
                        "state_support": "validation_support_externalized",
                        "partial_support": "validation_support_externalized",
                        "state_conflict": "validation_conflict_externalized",
                        "state_uncertainty": "validation_uncertainty_externalized",
                        "propose_source_check": "validation_source_check_proposed",
                    }
                    evt = evt_map.get(response_category, "validation_request_externalized")
                    c_mgr.record_validation_dialogue_event(
                        message.get("project_id"),
                        event_type=evt,
                        actor=self.name,
                        payload={"from_agent": sender, "requested_ids": sorted(requested_ids), "response_category": response_category},
                        sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                    )

        elif mtype == "TPS":
            payload = dict(content or {}) if isinstance(content, dict) else {}
            category = str(payload.get("response_category") or payload.get("state_event") or "no_useful_response")
            response_category = category
            project_id = str(payload.get("project_id") or "")
            signature = str(payload.get("closure_blocker_signature") or self.project_closure_state.get("repair_blocker_signature") or "")
            if (
                category in {"source_pointer", "propose_source_check"}
                and project_id
                and signature
                and self.project_closure_state.get("active")
                and str(self.project_closure_state.get("project_id") or "") == project_id
            ):
                self._set_closure_source_pointer(
                    project_id=project_id,
                    blocker_signature=signature,
                    source_id=payload.get("source_id"),
                    missing_rule_ids=payload.get("requested_rule_ids", []),
                    sim_state=sim_state,
                )
                self._force_recovery_pivot(
                    sim_state,
                    to_action=ExecutableActionType.INSPECT_INFORMATION_SOURCE.value,
                    reason=f"closure_source_pointer:{project_id}",
                    ttl_s=8.0,
                )
                relevant_project_ids.add(project_id)
            elif (
                category in {"exact_rule", "precursor_info", "state_support", "partial_support"}
                and project_id
                and signature
                and self.project_closure_state.get("active")
                and str(self.project_closure_state.get("project_id") or "") == project_id
            ):
                blocker_relevant_refresh = True
                relevant_project_ids.add(project_id)
            elif (
                category in {"teammate_redirect", "propose_source_check"}
                and project_id
                and signature
                and self.project_closure_state.get("active")
                and str(self.project_closure_state.get("project_id") or "") == project_id
            ):
                redirect = str(payload.get("redirect_teammate") or "").strip()
                if redirect:
                    self.communication_state["preferred_recipient"] = redirect
                    blocker_relevant_refresh = True
                    relevant_project_ids.add(project_id)
                    self._force_recovery_pivot(
                        sim_state,
                        to_action=ExecutableActionType.COMMUNICATE.value,
                        reason=f"closure_teammate_redirect:{project_id}:{redirect}",
                        ttl_s=6.0,
                    )
            elif (
                category in {"recheck_commitment", "state_uncertainty"}
                and project_id
                and signature
                and self.project_closure_state.get("active")
                and str(self.project_closure_state.get("project_id") or "") == project_id
            ):
                self.communication_state["closure_recheck_pending"] = {
                    "project_id": project_id,
                    "from_agent": sender,
                    "signature": signature,
                    "time": float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                }
                blocker_relevant_refresh = True
                relevant_project_ids.add(project_id)
                self._force_recovery_pivot(
                    sim_state,
                    to_action=ExecutableActionType.COMMUNICATE.value,
                    reason=f"closure_recheck_commitment_received:{project_id}",
                    ttl_s=5.0,
                )
            if (
                project_id
                and signature
                and self.project_closure_state.get("active")
                and str(self.project_closure_state.get("project_id") or "") == project_id
            ):
                bucket = self._closure_repair_retry_bucket(project_id, signature)
                failed = bucket.setdefault("failed_categories", {}).setdefault(str(sender or ""), [])
                if category not in {"exact_rule", "state_support"} and category not in failed:
                    failed.append(category)
                if category == "no_useful_response":
                    for exhausted_category in ["exact_rule", "precursor_info", "source_pointer", "recheck_commitment", "teammate_redirect"]:
                        if exhausted_category not in failed:
                            failed.append(exhausted_category)
                    bucket["exhausted"] = True
                if bool(payload.get("exact_rule_unavailable")):
                    requested_ids = sorted({str(item) for item in (payload.get("requested_ids", []) or []) if str(item)})
                    key = f"{sender}|{','.join(requested_ids)}"
                    unsat = bucket.setdefault("unsatisfiable_exact", set())
                    unsat.add(key)
                    if "exact_rule" not in failed:
                        failed.append("exact_rule")
                    self._emit_event(
                        sim_state,
                        "closure_repair_exact_rule_unsatisfiable_remembered",
                        {
                            "project_id": project_id,
                            "from_agent": sender,
                            "blocker_signature": signature,
                            "requested_ids": requested_ids,
                        },
                    )
            if payload.get("project_id"):
                self._emit_event(
                    sim_state,
                    "project_state_message_received",
                    {
                        "from_agent": sender,
                        "project_id": payload.get("project_id"),
                        "state_event": payload.get("state_event"),
                        "response_category": payload.get("response_category"),
                    },
                )
            self._emit_event(
                sim_state,
                "closure_repair_response_category",
                {"from_agent": sender, "project_id": payload.get("project_id"), "response_category": category, "closure_blocker_signature": signature},
            )
            if sim_state is not None and project_id and hasattr(sim_state.environment, "construction"):
                evt_map = {
                    "state_support": "validation_support_externalized",
                    "partial_support": "validation_support_externalized",
                    "state_conflict": "validation_conflict_externalized",
                    "state_uncertainty": "validation_uncertainty_externalized",
                    "propose_source_check": "validation_source_check_proposed",
                    "source_pointer": "validation_source_check_proposed",
                }
                sim_state.environment.construction.record_validation_dialogue_event(
                    project_id,
                    event_type=evt_map.get(category, "validation_question_updated"),
                    actor=sender,
                    payload={"closure_blocker_signature": signature, "response_category": category},
                    sim_time=float(getattr(sim_state, "time", getattr(self, "current_time", 0.0))),
                )

        elif mtype == "TCR":
            self.reevaluate_knowledge()
        elif mtype in {CommunicationIntent.TPP.value, CommunicationIntent.TPA.value}:
            payload = dict(content or {}) if isinstance(content, dict) else {}
            plan_id = str(payload.get("plan_id", "") or "")
            if mtype == CommunicationIntent.TPP.value and plan_id:
                self.theory_of_mind[sender]["goals"] = [f"team_plan:{plan_id}"]
                if sim_state is not None:
                    self._note_known_plan(sim_state, {**payload, "proposed_by": payload.get("proposed_by") or sender}, via="message")
                if sim_state is not None and hasattr(sim_state.team_knowledge_manager, "propose_team_plan"):
                    existing_plan = sim_state.team_knowledge_manager.get_artifact(f"team_plan:{plan_id}")
                    existing_status = ""
                    if existing_plan is not None and isinstance(getattr(existing_plan, "content", None), dict):
                        existing_status = str(existing_plan.content.get("status", "")).lower()
                    if existing_status != "committed":
                        sim_state.team_knowledge_manager.propose_team_plan(
                            plan_id=plan_id,
                            proposed_by=sender,
                            sim_time=sim_state.time,
                            goal_summary=str(payload.get("goal_summary", "")),
                            trigger_reason=str(payload.get("trigger_reason", "")),
                            project_targets=list(payload.get("project_targets", [])),
                            assignments_by_role=dict(payload.get("assignments_by_role", {})),
                            blocked_reasons=list(payload.get("blocked_reasons", [])),
                        )
                    response_type, response_reason = self._evaluate_team_plan_fit(sim_state, payload)
                    if self._should_emit_team_plan_response(sim_state, payload, response_type):
                        sim_state.team_knowledge_manager.record_team_plan_response(
                            plan_id=plan_id,
                            responder=self.name,
                            response_type=response_type,
                            sim_time=sim_state.time,
                            role=self.role,
                            reason=response_reason,
                        )
                        self._record_team_plan_response_immediately(
                            sim_state,
                            plan_summary=payload,
                            response_type=response_type,
                            response_reason=response_reason,
                        )
                        self.team_plan_state.setdefault("pending_outbound_plan_responses", []).append(
                            {
                                "type": CommunicationIntent.TPA.value,
                                "sender": self.name,
                                "content": {
                                    "plan_id": plan_id,
                                    "response_type": response_type,
                                    "reason": response_reason,
                                    "agent_role": self.role,
                                    "assignment": self._get_my_team_plan_assignment(sim_state, payload),
                                },
                            }
                        )
                        self._mark_team_plan_response_emitted(sim_state, payload, response_type)
            elif mtype == CommunicationIntent.TPA.value and plan_id and sim_state is not None and hasattr(sim_state.team_knowledge_manager, "record_team_plan_response"):
                response_type = str(payload.get("response_type", "") or "").strip().lower()
                response_reason = str(payload.get("reason", "") or "")
                sim_state.team_knowledge_manager.record_team_plan_response(
                    plan_id=plan_id,
                    responder=sender,
                    response_type=response_type,
                    sim_time=sim_state.time,
                    role=str(payload.get("agent_role", "") or None),
                    reason=response_reason,
                )
                if response_type == "assignment_decline" and hasattr(sim_state.team_knowledge_manager, "update_team_plan_assignments"):
                    active_plan = self._get_active_team_plan(sim_state)
                    if active_plan and str(active_plan.get("plan_id", "")) == plan_id:
                        revised = dict(active_plan.get("assignments_by_role", {}))
                        if payload.get("agent_role") in revised:
                            revised[payload.get("agent_role")] = "support_consultation"
                            sim_state.team_knowledge_manager.update_team_plan_assignments(
                                plan_id=plan_id,
                                assignments_by_role=revised,
                                updated_by=self.name,
                                sim_time=sim_state.time,
                                reason=f"assignment_declined_by_{sender}",
                            )
                event_map = {
                    "agree": "team_plan_agreed",
                    "disagree": "team_plan_disagreed",
                    "request_clarification": "team_plan_clarification_requested",
                    "assignment_accept": "team_plan_assignment_accepted",
                    "assignment_decline": "team_plan_assignment_declined",
                }
                self._emit_event(
                    sim_state,
                    event_map.get(response_type, "team_plan_updated"),
                    {
                        "plan_id": plan_id,
                        "agent": sender,
                        "agent_role": payload.get("agent_role"),
                        "assignment": payload.get("assignment"),
                        "project_targets": payload.get("project_targets"),
                        "reason": response_reason,
                    },
                )
                self.theory_of_mind[sender]["goals"] = [f"team_plan_response:{response_type}:{plan_id}"]

        self.activity_log.append(f"Received {mtype} from {sender}")
        if dik_changed:
            self._last_received_dik_changed = True
            self._trigger_epistemic_update_pipeline(
                sim_state=sim_state,
                trigger_source=f"message:{sender}",
                relevant_project_ids=relevant_project_ids,
                blocker_relevant=blocker_relevant_refresh,
            )
        elif blocker_relevant_refresh and sim_state is not None:
            self._refresh_relevant_project_state_after_dik_change(
                sim_state=sim_state,
                trigger_source=f"message:{sender}:closure_signal",
                relevant_project_ids=relevant_project_ids,
                blocker_relevant=True,
            )
        known_gaps_after = len(self.known_gaps)
        readiness_after = set(self._build_readiness_blockers(sim_state.environment, sim_state=sim_state)) if sim_state is not None else set()
        rules_after = len(self.mental_model["knowledge"].rules)
        derivation_triggered = bool((rules_after - rules_before) > direct_rule_additions)
        effects = {
            "dik_changed": bool(dik_changed),
            "known_gaps_reduced": known_gaps_after < known_gaps_before,
            "readiness_unblocked": bool(readiness_before and len(readiness_after) < len(readiness_before)),
            "derivation_triggered": derivation_triggered,
            "response_category": response_category,
        }
        self._last_received_comm_effects = effects
        return effects

    def reevaluate_knowledge(self):
        # Recombine info to try and re-infer
        candidate_tags = {}
        for info in self.mental_model["information"]:
            for tag in info.tags:
                candidate_tags.setdefault(tag, []).append(info)

        for tag, group in candidate_tags.items():
            if len(group) >= 2:
                if self._rng.random() < 0.95:  # Retry with high confidence
                    self.mental_model["knowledge"].try_infer_rules(group)
                    self.activity_log.append(f"Reinferred rule from tag [{tag}]")

    def compare_and_repair_construction(self, construction, sim_state=None):
        if not isinstance(self.construction_validation_state.get("mismatch_skip_emit_state"), dict):
            self.construction_validation_state["mismatch_skip_emit_state"] = {}
        closure_project_id = self.project_closure_state.get("project_id") if bool(self.project_closure_state.get("active")) else None
        for project in construction.projects.values():
            if not isinstance(project, dict):
                continue
            if not project.get("in_progress", False):
                continue
            project_id = project.get("id", "unknown")
            required = int(project.get("required_resources", {}).get("bricks", 0) or 0)
            delivered = int(project.get("delivered_resources", {}).get("bricks", 0) or 0)
            if required <= 0 or delivered <= 0:
                self._emit_mismatch_skip_once(sim_state, project_id, "insufficient_build_state", {"required": required, "delivered": delivered})
                continue
            if not self._project_has_physical_build_progress(project):
                self._emit_mismatch_skip_once(sim_state, project_id, "physical_build_not_started", {})
                continue
            if closure_project_id and project_id == closure_project_id and str(project.get("status")) == "ready_for_validation":
                self._emit_event(sim_state, "mismatch_detection_deferred_for_closure", {"project_id": project_id, "reason": "closure_commitment_active"})
                continue
            if (
                str(project.get("status")) == "ready_for_validation"
                and project.get("closure_owner")
                and str(project.get("closure_status")) in {"assigned", "in_progress"}
                and not bool(construction.observed_validation_failure(project))
            ):
                discussion = dict(project.get("validation_discussion") or {})
                discussion_open = str(discussion.get("status") or "") in {"open", "active_discussion", "provisionally_supported", "blocked"}
                if discussion_open and str(project.get("closure_owner") or "") != self.name:
                    self._emit_event(
                        sim_state,
                        "mismatch_detection_allowed_during_validation_discussion",
                        {"project_id": project_id, "closure_owner": project.get("closure_owner")},
                    )
                else:
                    self._emit_event(
                        sim_state,
                        "mismatch_detection_deferred_for_closure",
                        {"project_id": project_id, "reason": "project_closure_owner_active", "closure_owner": project.get("closure_owner")},
                    )
                    continue
            readiness_ratio = delivered / max(1, required)
            if readiness_ratio < 0.5:
                self._emit_mismatch_skip_once(sim_state, project_id, "build_state_below_validation_threshold", {"readiness_ratio": round(readiness_ratio, 3)})
                continue
            known_rules = {normalize_rule_token(r) for r in self.mental_model["knowledge"].rules}
            if not known_rules:
                self._emit_mismatch_skip_once(sim_state, project_id, "no_rules_to_validate_against", {})
                continue
            now_ts = float(getattr(sim_state, "time", getattr(self, "current_time", 0.0)))
            last_mismatch = float(self.construction_validation_state["mismatch_last_ts"].get(project_id, -999.0))
            if now_ts - last_mismatch < 5.0:
                self._emit_mismatch_skip_once(sim_state, project_id, "cooldown_active", {"cooldown_remaining": round(5.0 - (now_ts - last_mismatch), 3)})
                continue
            expected_rules = {normalize_rule_token(r) for r in project.get("expected_rules", [])}
            rule_matches = bool(known_rules.intersection(expected_rules))
            if not rule_matches:
                mismatch_sensitivity = (self._hook_value("validation_check", "detect_mismatch", "sensitivity", default=0.5) + self._trait_value("rule_accuracy")) / 2.0
                mismatch_detect_prob = min(1.0, 0.25 + 0.7 * mismatch_sensitivity)
                if self._rng.random() <= mismatch_detect_prob:
                    self.construction_validation_state["mismatch_last_ts"][project_id] = now_ts
                    self.activity_log.append(f"Disagrees with approach for {project.get('name', 'Unknown')}")
                    if sim_state is not None:
                        sim_state.logger.log_event(
                            sim_state.time,
                            "construction_mismatch_detected",
                            {"agent": self.name, "project_id": project.get("id", "unknown")},
                        )
                    self._queue_project_state_communication_obligation(
                        project_id=project_id,
                        state_event="mismatch_detected",
                        sim_state=sim_state,
                        include_rules=sorted(expected_rules),
                        detail={"readiness_ratio": round(readiness_ratio, 3)},
                        priority="high",
                    )
                    self._refresh_construction_provenance(
                        getattr(sim_state, "environment", None),
                        project_id,
                        sim_state=sim_state,
                        event="construction_mismatch_detected",
                    )
                    if readiness_ratio < 0.8:
                        self._emit_event(sim_state, "repair_trigger_suppressed_not_ready", {"project_id": project_id, "reason": "build_not_ready_for_repair", "readiness_ratio": round(readiness_ratio, 3)})
                        continue
                    last_repair = float(self.construction_validation_state["repair_last_ts"].get(project_id, -999.0))
                    if now_ts - last_repair < 5.0:
                        self._emit_event(sim_state, "repair_trigger_suppressed_not_ready", {"project_id": project_id, "reason": "repair_cooldown_active", "cooldown_remaining": round(5.0 - (now_ts - last_repair), 3)})
                        continue
                    # The agent perceives a rule mismatch and tells the team. It does NOT change the
                    # project: correcting construction is a REPAIR action executed through Construction.
                    self.construction_validation_state["repair_last_ts"][project_id] = now_ts
                    self._queue_project_state_communication_obligation(
                        project_id=project_id,
                        state_event="repair_needed",
                        sim_state=sim_state,
                        include_rules=sorted(expected_rules),
                        detail={"trigger": "mismatch_noted"},
                        priority="high",
                    )
                    self._refresh_construction_provenance(
                        getattr(sim_state, "environment", None),
                        project_id,
                        sim_state=sim_state,
                        event="construction_mismatch_noted",
                    )
                    self.activity_log.append("Noted a possible construction mismatch; raised it with the team")

    def _emit_mismatch_skip_once(self, sim_state, project_id, reason, extra):
        state = self.construction_validation_state.setdefault("mismatch_skip_emit_state", {})
        key = str(project_id or "unknown")
        current = {"reason": str(reason), "extra": dict(extra or {})}
        if state.get(key) == current:
            return
        state[key] = current
        payload = {"project_id": project_id, "reason": reason}
        payload.update(dict(extra or {}))
        self._emit_event(sim_state, "mismatch_detection_skipped_not_ready", payload)


    def draw(self, ax):
        if patches is None:
            return

        x, y = self.position
        angle = self.orientation
        color = ROLE_COLORS.get(self.role, "gray")
        body = patches.Circle((x, y), radius=0.2, facecolor=color, edgecolor='black')
        ax.add_patch(body)
        dx = 0.3 * math.cos(angle)
        dy = 0.3 * math.sin(angle)
        ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, fc=color, ec='black')
        ax.text(x, y + 0.35, self.role, ha='center', fontsize=9)

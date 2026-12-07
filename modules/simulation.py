# File: modules/simulation.py

"""Top-level runtime coordinator and authoritative simulator clock.

SimulationState orders subsystem updates each tick, wires planner backends,
manages event logging, and finalizes metrics exports. It coordinates components
but should not embed task truth that belongs in the task package configuration.

For readers: inspect initialization, backend selection, and the per-tick update
path to understand lifecycle sequencing and degraded planner handling.
"""


import math
import random
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_CODE_PROVENANCE_CACHE = None  # see SimulationState._code_provenance
from modules.agent import Agent
from modules.inference_governor import resolve_resource_settings
from modules.team_plan_lifecycle import PlanProcessTracker, load_team_plan_policy
from modules.action_gate import AgentActionGate
from modules.brain_context import BrainContextBuilder
from modules.brain_provider import BrainBackendConfig, create_brain_provider, resolve_pilot_display_name, resolve_pilot_id
from modules.pilot_adapter import GenericBrainProviderPilotAdapter
from modules.procedural_baseline_pilot import ProceduralBaselinePilotAdapter
from modules.environment import Environment
from modules.logging_tools import SimulationLogger
from modules.interaction_graph import InteractionTelemetryBridge
from modules.metrics import MetricsCollector
from modules.runtime_witness_audit import RuntimeWitnessAudit
from modules.team_knowledge import TeamKnowledgeManager
from modules.experimental_config import load_experimental_mapper, normalize_mechanism_override_inputs
from modules.experimental_profile import resolve_experimental_profile
from modules.task_model import load_task_model

LOCAL_BACKEND_ALIASES = {"local_http", "openai_compatible_local", "ollama_local", "ollama"}
UNRESTRICTED_QWEN_DEFAULTS = {
    "planner_interval_steps": 24,
    "planner_interval_time": 20.0,
    "planner_timeout_seconds": 900.0,
    "planner_completion_max_tokens": 24576,
    "warmup_timeout_seconds": 600.0,
    "degraded_consecutive_failures_threshold": 24,
    "degraded_cooldown_seconds": 300.0,
    "degraded_step_interval_multiplier": 8.0,
    "high_latency_stale_result_grace_s": 1800.0,
    "permissive_timeout_ceiling_s": 1800.0,
    "permissive_completion_ceiling_tokens": 32768,
    "sticky_backend_demotion_enabled": False,
}


def _planner_defaults_with_high_latency_mode(planner_defaults, configured_backend):
    defaults = dict(planner_defaults or {})
    high_latency_enabled = bool(defaults.get("high_latency_local_llm_mode", configured_backend in LOCAL_BACKEND_ALIASES))
    unrestricted_local_qwen_mode = bool(defaults.get("unrestricted_local_qwen_mode", high_latency_enabled and configured_backend in LOCAL_BACKEND_ALIASES))
    defaults["high_latency_local_llm_mode"] = high_latency_enabled
    defaults["unrestricted_local_qwen_mode"] = unrestricted_local_qwen_mode
    if high_latency_enabled:
        defaults.setdefault("planner_interval_steps", 8)
        defaults.setdefault("planner_interval_time", 6.0)
        defaults.setdefault("planner_timeout_seconds", 90.0)
        defaults.setdefault("degraded_consecutive_failures_threshold", 6)
        defaults.setdefault("degraded_cooldown_seconds", 45.0)
        defaults.setdefault("degraded_step_interval_multiplier", 3.0)
        defaults.setdefault("high_latency_stale_result_grace_s", 60.0)
    if unrestricted_local_qwen_mode:
        defaults["high_latency_local_llm_mode"] = True
        for key, value in UNRESTRICTED_QWEN_DEFAULTS.items():
            existing = defaults.get(key)
            if isinstance(value, bool):
                defaults[key] = bool(existing) if isinstance(existing, bool) else value
            elif isinstance(value, int):
                if isinstance(existing, (int, float)):
                    defaults[key] = max(int(existing), int(value))
                else:
                    defaults[key] = int(value)
            elif isinstance(value, float):
                if isinstance(existing, (int, float)):
                    defaults[key] = max(float(existing), float(value))
                else:
                    defaults[key] = float(value)
            else:
                defaults.setdefault(key, value)
    return defaults


def _load_task_construction_defaults(task_id):
    path = Path(__file__).resolve().parents[1] / "config" / "tasks" / task_id / "construction_parameters.json"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


class SimulationState:
    """Runtime coordinator that advances one global tick at a time.

    Owns subsystem ordering, planner backend integration, event logging, and
    metrics finalization. It orchestrates, rather than redefining, task truth.
    """

    SPEED_MULTIPLIERS = {
        "Slow": 0.5,
        "Normal": 1.0,
        "Fast": 2.0
    }
    READINESS_RECONCILIATION_TRIGGER_EVENTS = {
        "source_access_succeeded",
        "shared_source_access_success",
        "shared_source_verification_completed",
        "source_verification_succeeded",
        "packet_absorption_attempted",
        "derivation_succeeded",
        "inspect_success_rule_adopted",
        "project_state_recomputed_after_dik_change",
        "construction_progress_updated",
        "construction_ready_for_validation",
        "construction_status_updated",
        "project_materials_staged",
        "project_build_step_completed",
        "project_epistemic_externalization_updated",
        "project_connection_added",
        "project_progress_recomputed",
        "phase_transition",
    }

    def _normalize_mechanism_overrides(self, config, mechanism_defaults=None):
        return normalize_mechanism_override_inputs(config, mechanism_defaults=mechanism_defaults)

    def __init__(
        self,
        agent_configs=None,
        num_runs=1,
        speed="Normal",
        experiment_name=None,
        phases=None,
        flash_mode=False,
        project_root=None,
        brain_backend="rule_brain",
        brain_backend_options=None,
        planner_config=None,
        construction_parameters=None,
        task_id="mars_colony",
        startup_progress_callback=None,
        execution_metadata=None,
        seed=None,
        experimental_settings=None,
        controller_assignments=None,
        outputs_root=None,
    ):
        # Legacy Ollama backend aliases are not a controller-selection path: remember them so each agent is ROUTED through a local_ollama
        # ControllerSpec (see _resolve_agent_controller_spec), and keep the run-level provider container procedural.
        from modules.controller_spec import LEGACY_OLLAMA_BACKENDS

        self._legacy_global_ollama = None
        if str(brain_backend or "").lower() in LEGACY_OLLAMA_BACKENDS:
            self._legacy_global_ollama = {"alias": str(brain_backend).lower(), "options": dict(brain_backend_options or {})}
            brain_backend = "rule_brain"
        self.controller_error = None  # set when a controller fails with failure_policy=stop_run; the run then stops advancing
        self.ollama_preflight_results = {}
        self.ollama_warmup_results = {}
        # Non-blocking inference (opt-in; the Tk GUI sets it): model calls run on a worker thread and the simulation is HELD (not advanced) while any
        # is pending, so simulated time never includes inference wall time. Off (default) = the original synchronous call.
        self.async_inference = False
        self.inference_closed = False
        self._resource_guard = None  # shared RAM/GPU guard, created lazily on the first Ollama inference (GUI governor and headless sync path)
        self.token_estimators = {}  # model tag -> TokenEstimator (session-adaptive prompt token estimate)
        self._inference_governor = None  # created lazily on the first Ollama submission: Procedural-only runs never instantiate it
        self.resource_monitor = None
        self.inference_paused = False
        self.resource_settings = resolve_resource_settings("conservative")
        # Deterministic run seed: seeds the global RNG and gives every agent its own RNG stream.
        self.terminal_state = None  # set once by _check_terminal_state()
        self.terminal_time = None
        self.resources_exhausted_time = None  # world condition, recorded once; not terminal unless the task policy says so
        self.seed = None if seed is None else int(seed)
        self.experimental_settings = dict(experimental_settings or {})  # run-level gestalt constructs / constituent overrides (headless or GUI)
        # Per-agent controller assignment {role-or-agent-name: controller_type | {controller_type, settings}}. Independent of the experimental
        # profile and of the world seed. Agents without an entry keep the run's configured brain backend (Procedural Baseline by default).
        self.controller_assignments_input = dict(controller_assignments or self.experimental_settings.get("controller_assignments") or {})
        if self.seed is not None:
            random.seed(self.seed)
        self.task_model = load_task_model(task_id=task_id)
        self.construction_parameters = _load_task_construction_defaults(task_id)
        if isinstance(construction_parameters, dict):
            self.construction_parameters.update(construction_parameters)
        self._resolve_task_condition(task_id)
        from modules.dik_error import resolve_dik_error_condition

        self.dik_error_condition = resolve_dik_error_condition(self.experimental_settings.get("dik_error"))  # all rates 0 unless the run sets them
        if phases is None and self.task_model.phases:
            phases = [
                {
                    "id": p.phase_id,
                    "name": p.name,
                    "duration_minutes": p.duration_minutes,
                    "colonist_manifest": dict(p.colonist_manifest),
                    "unlocks": list(p.unlocks),
                    "required_structures": dict(p.required_structures),
                    "description": p.description,
                }
                for p in self.task_model.phases
            ]
        if phases is not None and self.task_condition and self.task_condition.get("overridden"):
            from modules.task_condition import apply_to_phases

            phases = apply_to_phases(phases, self.task_condition)
        self.environment = Environment(
            phases=phases,
            task_model=self.task_model,
            construction_parameters=self.construction_parameters,
        )
        if self.support_model is not None:
            # Every support evaluator of this run reads the condition-adjusted model (see ConstructionManager.support_model_for_run).
            self.environment.construction.run_support_model = self.support_model
        self.agents = []
        self.num_runs = num_runs
        self.flash_mode = flash_mode
        self.time = 0.0
        self.logger = SimulationLogger(experiment_name=experiment_name or "experiment", project_root=project_root, outputs_root=outputs_root)
        self.team_knowledge_manager = TeamKnowledgeManager(commit_policy=load_team_plan_policy(self.task_model.manifest))
        self.team_plan_policy = self.team_knowledge_manager.commit_policy
        self.plan_process = PlanProcessTracker()
        self.logger.register_event_listener(self.plan_process.on_event)
        self.brain_context_builder = BrainContextBuilder()
        self.planner_defaults = dict(self.task_model.manifest.get("planner_defaults", {}))
        if planner_config:
            self.planner_defaults.update(dict(planner_config))
        self.planner_defaults = _planner_defaults_with_high_latency_mode(self.planner_defaults, brain_backend)
        self.bootstrap_summary_max_chars = max(80, int(self.planner_defaults.get("bootstrap_summary_max_chars", 280) or 280))
        self.startup_progress_callback = startup_progress_callback
        self.execution_metadata = dict(execution_metadata or {})
        planner_trace_enabled = bool(self.planner_defaults.get("enable_planner_trace", True))
        planner_trace_mode = str(self.planner_defaults.get("planner_trace_mode", "full") or "full").lower()
        planner_trace_max_chars = int(self.planner_defaults.get("planner_trace_max_chars", 12000) or 12000)
        self.logger.configure_planner_trace(
            enabled=planner_trace_enabled,
            mode=planner_trace_mode,
            max_chars=planner_trace_max_chars,
        )
        backend_options = dict(brain_backend_options or {})
        if "timeout_s" not in backend_options and "planner_timeout_seconds" in self.planner_defaults:
            backend_options["timeout_s"] = self.planner_defaults.get("planner_timeout_seconds")
        if "max_retries" not in backend_options and "planner_max_retries" in self.planner_defaults:
            backend_options["max_retries"] = self.planner_defaults.get("planner_max_retries")
        if "warmup_timeout_s" not in backend_options:
            backend_options["warmup_timeout_s"] = self.planner_defaults.get("warmup_timeout_seconds", self.planner_defaults.get("planner_timeout_seconds"))
        if "fallback_backend" not in backend_options and "planner_fallback_backend" in self.planner_defaults:
            backend_options["fallback_backend"] = self.planner_defaults.get("planner_fallback_backend")
        if "completion_max_tokens" not in backend_options:
            backend_options["completion_max_tokens"] = self.planner_defaults.get("planner_completion_max_tokens", 2048)
        if "startup_completion_max_tokens" not in backend_options:
            backend_options["startup_completion_max_tokens"] = self.planner_defaults.get("planner_completion_max_tokens", 2048)
        if "permissive_timeout_ceiling_s" not in backend_options:
            backend_options["permissive_timeout_ceiling_s"] = self.planner_defaults.get("permissive_timeout_ceiling_s", 1200.0)
        if "permissive_completion_ceiling_tokens" not in backend_options:
            backend_options["permissive_completion_ceiling_tokens"] = self.planner_defaults.get("permissive_completion_ceiling_tokens", 16384)
        backend_options.setdefault("unrestricted_local_qwen_mode", self.planner_defaults.get("unrestricted_local_qwen_mode", False))
        self.brain_backend_config = BrainBackendConfig(backend=brain_backend, **backend_options)
        if self.brain_backend_config.unrestricted_local_qwen_mode:
            effective_timeout_ceiling = max(60.0, float(self.brain_backend_config.permissive_timeout_ceiling_s))
            effective_completion_ceiling = max(512, int(self.brain_backend_config.permissive_completion_ceiling_tokens))
            planner_tokens_floor = int(self.planner_defaults.get("planner_completion_max_tokens", self.brain_backend_config.completion_max_tokens) or self.brain_backend_config.completion_max_tokens)
            requested_planner_timeout = max(
                float(self.brain_backend_config.timeout_s),
                float(self.planner_defaults.get("planner_timeout_seconds", self.brain_backend_config.timeout_s) or self.brain_backend_config.timeout_s),
            )
            requested_warmup_timeout = max(
                float(self.brain_backend_config.warmup_timeout_s),
                float(self.planner_defaults.get("warmup_timeout_seconds", self.brain_backend_config.warmup_timeout_s) or self.brain_backend_config.warmup_timeout_s),
            )
            effective_planner_timeout = min(requested_planner_timeout, effective_timeout_ceiling)
            effective_warmup_timeout = min(requested_warmup_timeout, effective_timeout_ceiling)
            effective_planner_tokens = min(max(int(self.brain_backend_config.completion_max_tokens), planner_tokens_floor), effective_completion_ceiling)
            self.brain_backend_config = BrainBackendConfig(
                backend=self.brain_backend_config.backend,
                local_base_url=self.brain_backend_config.local_base_url,
                local_endpoint=self.brain_backend_config.local_endpoint,
                local_model=self.brain_backend_config.local_model,
                timeout_s=effective_planner_timeout,
                warmup_timeout_s=effective_warmup_timeout,
                completion_max_tokens=effective_planner_tokens,
                startup_completion_max_tokens=effective_planner_tokens,
                permissive_timeout_ceiling_s=effective_timeout_ceiling,
                permissive_completion_ceiling_tokens=effective_completion_ceiling,
                unrestricted_local_qwen_mode=True,
                max_retries=self.brain_backend_config.max_retries,
                fallback_backend=self.brain_backend_config.fallback_backend,
                debug=self.brain_backend_config.debug,
                planner_trace_enabled=self.brain_backend_config.planner_trace_enabled,
                planner_trace_mode=self.brain_backend_config.planner_trace_mode,
                planner_trace_max_chars=self.brain_backend_config.planner_trace_max_chars,
            )
            self.planner_defaults["planner_timeout_seconds"] = effective_planner_timeout
            self.planner_defaults["warmup_timeout_seconds"] = effective_warmup_timeout
            self.planner_defaults["planner_completion_max_tokens"] = effective_planner_tokens
        self.configured_brain_backend = self.brain_backend_config.backend
        self.pilot_id = resolve_pilot_id(self.configured_brain_backend)
        self.pilot_display_name = resolve_pilot_display_name(self.configured_brain_backend)
        self.brain_provider = create_brain_provider(self.brain_backend_config)
        self.action_gate = AgentActionGate()
        if self.pilot_id == "procedural_baseline":
            self.pilot_adapter = ProceduralBaselinePilotAdapter(provider=self.brain_provider)
        else:
            self.pilot_adapter = GenericBrainProviderPilotAdapter(provider=self.brain_provider, pilot_id=self.pilot_id, display_name=self.pilot_display_name)
        self.provider_warmup_status = None
        if hasattr(self.brain_provider, "warmup_probe") and callable(getattr(self.brain_provider, "warmup_probe")):
            self.provider_warmup_status = self.brain_provider.warmup_probe()
        self.agent_brain_runtime = {}
        worker_count = int(self.planner_defaults.get("planner_async_workers", max(2, len(self.task_model.agent_defaults) if self.task_model.agent_defaults else 3)))
        self.planner_executor = ThreadPoolExecutor(max_workers=max(1, worker_count), thread_name_prefix="planner")
        self.planner_barrier_policy = str(self.planner_defaults.get("planner_barrier_policy", "global") or "global").lower()
        self.planner_barrier_state = {
            "active": False,
            "reason": None,
            "blocking_agent_ids": [],
            "blocking_request_ids": [],
            "pause_started_wallclock_at": None,
            "pause_started_sim_time": None,
            "pause_started_tick": None,
            "pause_count": 0,
            "total_wallclock_wait_s": 0.0,
            "last_wallclock_wait_s": 0.0,
            "last_active_emit_at": 0.0,
        }
        self.run_started_wallclock_at = time.perf_counter()
        self.run_stopped_wallclock_at = None
        self.effective_brain_backend = self.configured_brain_backend
        self.fallback_occurred = False
        self.backend_fallback_count = 0
        self._last_backend_outcome_signature = None
        self.logger.log_event(
            self.time,
            "task_model_loaded",
            {
                "task_id": self.task_model.task_id,
                "source_count": len(self.task_model.sources),
                "dik_element_count": len(self.task_model.dik_elements),
                "derivation_count": len(self.task_model.derivations),
                "rule_count": len(self.task_model.rules),
                "goal_count": len(self.task_model.goals),
                "plan_method_count": len(self.task_model.plan_methods),
                "artifact_count": len(self.task_model.artifacts),
            },
        )
        self.logger.log_event(
            self.time,
            "brain_backend_selected",
            {
                "configured_brain_backend": self.configured_brain_backend,
                "effective_brain_backend": self.effective_brain_backend,
                "provider_class": self.brain_provider.__class__.__name__,
                "fallback_backend": self.brain_backend_config.fallback_backend,
                "brain_backend": self.configured_brain_backend,
                "pilot_id": self.pilot_id,
                "pilot_display_name": self.pilot_display_name,
                "legacy_backend_alias": "rule_brain" if self.pilot_id == "procedural_baseline" else None,
                "local_backend_alias": "ollama_openai_compatible" if self.configured_brain_backend in {"local_http", "openai_compatible_local", "ollama_local", "ollama"} else None,
                "local_model_name": self.brain_backend_config.local_model if self.configured_brain_backend != "rule_brain" else None,
                "local_base_url": self.brain_backend_config.local_base_url if self.configured_brain_backend != "rule_brain" else None,
                "local_endpoint": self.brain_backend_config.local_endpoint if self.configured_brain_backend != "rule_brain" else None,
                "timeout_s": self.brain_backend_config.timeout_s if self.configured_brain_backend != "rule_brain" else None,
                "backend_warmup": self.provider_warmup_status,
            },
        )
        self.logger.log_event(
            self.time,
            "planner_cadence_configured",
            {"planner_defaults": self.planner_defaults},
        )
        self.logger.log_event(
            self.time,
            "planner_barrier_configured",
            {
                "planner_barrier_policy": self.planner_barrier_policy,
                "planner_blocks_sim_time_default": self.planner_defaults.get("planner_blocks_sim_time"),
                "high_latency_local_llm_mode": bool(self.planner_defaults.get("high_latency_local_llm_mode", False)),
                "unrestricted_local_qwen_mode": bool(self.planner_defaults.get("unrestricted_local_qwen_mode", False)),
            },
        )
        self.logger.log_event(
            self.time,
            "brain_backend_runtime_status",
            {
                "configured_brain_backend": self.configured_brain_backend,
                "effective_brain_backend": self.effective_brain_backend,
                "fallback_backend": self.brain_backend_config.fallback_backend,
                "local_backend_alias": "ollama_openai_compatible" if self.configured_brain_backend in {"local_http", "openai_compatible_local", "ollama_local", "ollama"} else None,
                "local_model_name": self.brain_backend_config.local_model if self.configured_brain_backend != "rule_brain" else None,
                "local_base_url": self.brain_backend_config.local_base_url if self.configured_brain_backend != "rule_brain" else None,
                "local_endpoint": self.brain_backend_config.local_endpoint if self.configured_brain_backend != "rule_brain" else None,
                "timeout_s": self.brain_backend_config.timeout_s if self.configured_brain_backend != "rule_brain" else None,
                "backend_warmup": self.provider_warmup_status,
            },
        )
        self.save_interval = 10.0
        self._last_save_time = 0.0
        self._last_phase_index = self.environment.current_phase_index
        self.construct_mapper = load_experimental_mapper()
        if self.construct_mapper.validation_issues:
            self.logger.log_event(self.time, "construct_mapping_validation_issues", {"issues": self.construct_mapper.validation_issues})
        self.logger.log_event(
            self.time,
            "construct_mapping_loaded",
            {
                "construct_count": len(self.construct_mapper.constructs),
                "construct_to_mechanism_rows": len(self.construct_mapper.construct_to_mechanism),
                "mechanism_to_hook_rows": len(self.construct_mapper.mechanism_to_hook),
            },
        )
        self.logger.log_event(
            self.time,
            "construct_mapping_hook_families",
            {"active_hook_families": self.construct_mapper.active_hook_families()},
        )

        # Determine speed multiplier
        if isinstance(speed, (float, int)):
            self.speed_multiplier = float(speed)
        else:
            self.speed_multiplier = self.SPEED_MULTIPLIERS.get(speed, 1.0)

        configs_from_task_defaults = agent_configs is None
        if agent_configs is None:
            if self.task_model.agent_defaults:
                agent_configs = []
                for d in self.task_model.agent_defaults:
                    agent_configs.append(
                        {
                            "name": d.agent_name,
                            "display_name": d.display_name or d.agent_name,
                            "agent_id": d.agent_id or d.agent_name,
                            "label": d.agent_label or d.role_id,
                            "role": d.role_id,
                            "template_id": d.template_id or None,
                            "constructs": {
                                "teamwork_potential": d.teamwork_potential,
                                "taskwork_potential": d.taskwork_potential,
                            },
                            "mechanism_overrides": dict(d.mechanism_overrides),
                            "packet_access": list(d.source_access_override),
                            "accessible_packet_ids": list(d.source_access_override),
                            "initial_goal_seeds": list(d.initial_goal_seeds or []),
                            "communication_params": dict(d.communication_params or {}),
                            "brain_config": dict(d.brain_config or {}),
                            "task_overrides": dict(d.task_overrides or {}),
                            "planner_config": dict(d.planner_config),
                        }
                    )
            else:
                agent_configs = [
                    {"name": "Architect", "role": "Architect", "mechanism_overrides": {}},
                    {"name": "Engineer", "role": "Engineer", "mechanism_overrides": {}},
                    {"name": "Botanist", "role": "Botanist", "mechanism_overrides": {}},
                ]


        for config in agent_configs:
            config = self._resolve_agent_config_with_template(config)
            role_id = config.get("role", config.get("label", "Agent"))
            position = self.environment.get_spawn_point(role_id)
            merged_planner_config = dict(self.planner_defaults)
            merged_planner_config.update(dict(config.get("planner_config", {})))
            merged_brain_config = dict(config.get("brain_config", {}))
            controller_spec = self._resolve_agent_controller_spec(config, role_id)
            if controller_spec is not None:
                controller_spec.require_ready()  # unimplemented controllers / a missing Ollama model never run
                self._preflight_controller(config.get("name", role_id), controller_spec)  # Ollama unreachable / model not installed -> fail before the simulation starts
                legacy_backend = merged_brain_config.get("backend")
                merged_brain_config["backend"] = controller_spec.backend()
                if legacy_backend and resolve_pilot_id(legacy_backend) != resolve_pilot_id(merged_brain_config["backend"]):
                    self.logger.log_event(self.time, "controller_spec_superseded_legacy_backend", {"agent": config.get("name", role_id), "legacy_backend": legacy_backend, "controller_type": controller_spec.controller_type})
            merged_brain_config.setdefault("backend", self.configured_brain_backend)
            merged_brain_config.setdefault("local_model", self.brain_backend_config.local_model)
            merged_brain_config.setdefault("fallback_backend", self.brain_backend_config.fallback_backend)
            merged_brain_config.setdefault("timeout_s", self.brain_backend_config.timeout_s)
            merged_brain_config.setdefault("local_base_url", self.brain_backend_config.local_base_url)
            merged_brain_config.setdefault("local_endpoint", self.brain_backend_config.local_endpoint)
            agent = Agent(
                name=config.get("name", config.get("display_name", role_id)),
                role=role_id,
                position=position,
                planner_config=merged_planner_config,
                agent_id=config.get("agent_id"),
                display_name=config.get("display_name", config.get("name", role_id)),
                agent_label=config.get("label") or config.get("alias"),
                template_id=config.get("template_id"),
                brain_config=merged_brain_config,
                communication_params=config.get("communication_params"),
                initial_goal_seeds=config.get("initial_goal_seeds"),
            )
            agent.controller_spec = controller_spec
            if self.seed is not None:
                agent.run_seed = self.seed
                agent._rng = random.Random(f"{self.seed}:{agent.agent_id}")
            agent.dik_error_condition = dict(self.dik_error_condition)
            construct_values = dict(config.get("constructs", {}))
            run_settings = self.experimental_settings
            agent_settings = dict((run_settings.get("per_agent") or {}).get(config.get("name", role_id), {}) or {})
            # Run-level gestalts replace the task defaults but only fill gaps in explicitly supplied agent configs;
            # per-agent run settings always win.
            for key, value in dict(run_settings.get("constructs") or {}).items():
                if configs_from_task_defaults or key not in construct_values:
                    construct_values[key] = value
            construct_values.update(dict(agent_settings.get("constructs") or {}))
            constituent_overrides = {
                **dict(run_settings.get("constituent_overrides") or {}),
                **dict(agent_settings.get("constituent_overrides") or {}),
                **dict(config.get("constituent_overrides") or {}),
            }
            experimental_profile = resolve_experimental_profile(construct_values, constituent_overrides, profile_mode=run_settings.get("profile_mode"))
            mechanism_defaults = {
                "communication_propensity": float(getattr(agent, "communication_propensity", 0.5)),
                "goal_alignment": float(getattr(agent, "goal_alignment", 0.5)),
                "help_tendency": float(getattr(agent, "help_tendency", 0.5)),
                "build_speed": float(getattr(agent, "build_speed", 0.5)),
                "rule_accuracy": float(getattr(agent, "rule_accuracy", 0.5)),
            }
            mechanism_overrides, legacy_traits_alias, explicit_overrides = self._normalize_mechanism_overrides(
                config,
                mechanism_defaults=mechanism_defaults,
            )
            if legacy_traits_alias:
                self.logger.log_event(
                    self.time,
                    "legacy_traits_alias_normalized",
                    {
                        "agent": config.get("name", role_id),
                        "alias_size": len(legacy_traits_alias),
                        "explicit_override_size": len(explicit_overrides),
                    },
                )
            # Precedence: constituent-owned mechanism values (default -> gestalt-generated -> explicit constituent override)
            # replace what the legacy construct rules would produce; legacy low-level overrides (compat/debug) come last.
            legacy_collisions = {
                k: {"constituent_value": experimental_profile["constituent_mechanisms"][k], "legacy_override": float(v)}
                for k, v in mechanism_overrides.items()
                if k in experimental_profile["constituent_mechanisms"] and abs(float(v) - experimental_profile["constituent_mechanisms"][k]) > 1e-9
            }
            # Profile mode: residual mechanisms (not owned by a constituent) are either left to the legacy construct rules
            # (broad_legacy) or frozen at the compact-panel reference (compact_panel). Constituent values and, last, explicit
            # legacy low-level overrides still win over the frozen residuals.
            residual_references = dict(experimental_profile.get("residual_mechanism_references") or {})
            legacy_overrides_of_residuals = {
                k: {"frozen_value": residual_references[k], "legacy_override": float(v)}
                for k, v in mechanism_overrides.items()
                if k in residual_references and abs(float(v) - residual_references[k]) > 1e-9
            }
            combined_overrides = {**residual_references, **experimental_profile["constituent_mechanisms"], **mechanism_overrides}
            resolved_constructs, resolved_mechanisms, resolved_hooks = self.construct_mapper.resolve_agent_profile(
                construct_values=construct_values,
                mechanism_overrides=combined_overrides,
                mechanism_defaults=mechanism_defaults,
            )
            experimental_profile["legacy_mechanism_overrides_supplied"] = dict(mechanism_overrides)
            experimental_profile["legacy_overrides_of_constituent_mechanisms"] = legacy_collisions
            experimental_profile["legacy_overrides_of_residual_mechanisms"] = legacy_overrides_of_residuals
            experimental_profile["final_mechanism_profile"] = {k: float(v) for k, v in resolved_mechanisms.items()}
            agent.experimental_profile = experimental_profile
            self.logger.log_event(self.time, "agent_experimental_profile", {"agent": config.get("name", role_id), **experimental_profile})
            agent.construct_values = resolved_constructs
            agent.mechanism_overrides = mechanism_overrides
            agent.mechanism_profile = resolved_mechanisms
            agent.hook_effects = resolved_hooks
            for mechanism, value in resolved_mechanisms.items():
                setattr(agent, mechanism, value)
            self.logger.log_event(
                self.time,
                "agent_construct_profile",
                {"agent": agent.name, "constructs": resolved_constructs},
            )
            self.logger.log_event(
                self.time,
                "agent_mechanism_profile",
                {"agent": agent.name, "mechanisms": resolved_mechanisms},
            )
            self.logger.log_event(
                self.time,
                "agent_mechanism_overrides",
                {
                    "agent": agent.name,
                    "mechanism_overrides": mechanism_overrides,
                    "legacy_traits_alias_supplied": bool(legacy_traits_alias),
                },
            )
            self.logger.log_event(
                self.time,
                "agent_active_hook_effects",
                {
                    "agent": agent.name,
                    "hook_keys": [f"{k[0]}::{k[1]}::{k[2]}" for k in sorted(resolved_hooks.keys())],
                    "hook_effects": {f"{k[0]}::{k[1]}::{k[2]}": float(v) for k, v in sorted(resolved_hooks.items())},
                },
            )
            role_sources = self.task_model.source_ids_for_role(role_id)
            mapped_packets = [
                self.environment.source_packet_name_map.get(source_id, source_id)
                for source_id in role_sources
                if self.environment.source_packet_name_map.get(source_id, source_id) in self.environment.knowledge_packets
            ]
            fallback = config.get("accessible_packet_ids") or config.get("packet_access")
            agent.allowed_packet = mapped_packets or fallback
            agent.task_model = self.task_model
            agent._env_ref = self.environment
            agent.initial_goal_seeds = list(config.get("initial_goal_seeds", []) or [])
            agent._seed_task_defined_goals(sim_state=self)
            for seed in agent.initial_goal_seeds[:3]:
                if isinstance(seed, str) and seed.strip() and seed not in agent.goal_registry:
                    agent.push_goal(seed.strip(), target=None)
            agent.update_current_goal()
            self._register_agent_brain_runtime(agent)
            self.agents.append(agent)

        self.environment.agents = self.agents
        self._validate_controller_assignment_keys()
        self.runtime_witness_audit = RuntimeWitnessAudit(self)
        self.metrics = MetricsCollector(self)
        self.logger.register_event_listener(self.runtime_witness_audit.on_event)
        self.logger.register_event_listener(self.metrics.on_event)
        self.interaction_telemetry = InteractionTelemetryBridge(self.logger)
        self.logger.register_event_listener(self.interaction_telemetry.on_event)
        self._reconciliation_in_progress = False
        self._readiness_last_executable_actions = {}
        self._closure_deadlock_state = {}
        self._validation_discussion_state = {}
        self._closure_deadlock_cycle_limit = int(self.planner_defaults.get("closure_deadlock_cycle_limit", 3) or 3)
        self.logger.register_event_listener(self._on_readiness_reconciliation_event)
        self.logger.initialize_session_outputs(
            speed=speed,
            flash_mode=self.flash_mode,
            active_agents=[self._agent_manifest_row(agent) for agent in self.agents],
            extra_metadata={
                **self._backend_settings_for_manifest(),
                **self.execution_metadata,
            },
        )
        self.logger.log_event(
            self.time,
            "session_initialized",
            {
                "session_folder": str(self.logger.output_session.session_folder),
                "speed": speed,
                "flash_mode": self.flash_mode,
                "agents": [agent.name for agent in self.agents],
                "execution_metadata": self.execution_metadata,
            },
        )

    def _agent_executable_action_snapshot(self):
        action_map = {}
        for agent in self.agents:
            context = self.brain_context_builder.build(self, agent)
            action_map[agent.name] = sorted(
                {
                    str(a.get("action_type"))
                    for a in list(getattr(context, "action_affordances", []) or [])
                    if a.get("action_type")
                }
            )
        return action_map

    def _project_executable_agent_candidates(self, project_id):
        project_actions = {
            "transport_resources",
            "start_construction",
            "continue_construction",
            "validate_construction",
            "repair_or_correct_construction",
        }
        candidates = []
        for agent in self.agents:
            context = self.brain_context_builder.build(self, agent)
            affordances = list(getattr(context, "action_affordances", []) or [])
            project_affordances = [
                a
                for a in affordances
                if str(a.get("action_type")) in project_actions
                and str(a.get("target_id") or "") == str(project_id)
            ]
            if project_affordances:
                score = max(float(a.get("utility", 0.0) or 0.0) for a in project_affordances)
                candidates.append((score, agent, project_affordances))
        candidates.sort(key=lambda row: row[0], reverse=True)
        return candidates

    CLOSURE_UNCOMMITTED_GRACE_TICKS = 3

    def _reconcile_uncommitted_closure_owners(self):
        """A closure owner must be an agent actually committed to that project's closure.

        Construction names a tentative owner ('assigned') when a project becomes ready for validation. If that agent has not
        started a closure commitment within a few ticks, the hint is cleared instead of reserving the project indefinitely
        (which otherwise suppressed teammates' work while the named owner never acted)."""
        ticks = self.__dict__.setdefault("_closure_uncommitted_ticks", {})
        by_name = {a.name: a for a in self.agents}
        for project_id, project in self.environment.construction.projects.items():
            if not isinstance(project, dict):
                continue
            owner_name = str(project.get("closure_owner") or "")
            if str(project.get("status")) != "ready_for_validation" or str(project.get("closure_status")) != "assigned" or not owner_name:
                ticks.pop(project_id, None)
                continue
            owner = by_name.get(owner_name)
            state = getattr(owner, "project_closure_state", None) or {}
            if state.get("active") and str(state.get("project_id") or "") == str(project_id):
                ticks.pop(project_id, None)
                continue
            ticks[project_id] = ticks.get(project_id, 0) + 1
            if ticks[project_id] >= self.CLOSURE_UNCOMMITTED_GRACE_TICKS:
                if self.environment.construction.decline_uncommitted_closure(project_id, agent_name=owner_name):
                    self.logger.log_event(self.time, "closure_uncommitted_reservation_cleared", {"project_id": str(project_id), "owner": owner_name, "ticks_uncommitted": ticks[project_id]})
                ticks.pop(project_id, None)

    def _recover_closure_deadlock(self, *, trigger_event=None):
        recovered = 0
        reassigned = 0
        projects = getattr(self.environment.construction, "projects", {})
        for project_id, project in projects.items():
            if not isinstance(project, dict):
                continue
            if str(project.get("status")) != "ready_for_validation":
                self._closure_deadlock_state.pop(str(project_id), None)
                continue
            owner_name = str(project.get("closure_owner") or "")
            closure_status = str(project.get("closure_status") or "")
            if not owner_name or closure_status not in {"assigned", "in_progress"}:
                self._closure_deadlock_state.pop(str(project_id), None)
                continue
            owner = next((a for a in self.agents if a.name == owner_name), None)
            if owner is None:
                self._closure_deadlock_state.pop(str(project_id), None)
                continue

            candidates = self._project_executable_agent_candidates(project_id)
            owner_can_act = any(row[1] is owner for row in candidates)
            repair_mode = bool(getattr(owner, "project_closure_state", {}).get("repair_mode"))
            state = self._closure_deadlock_state.setdefault(str(project_id), {"stagnant_cycles": 0, "last_owner": owner_name})
            if owner_can_act and not repair_mode:
                state["stagnant_cycles"] = 0
                state["last_owner"] = owner_name
                continue
            state["stagnant_cycles"] = int(state.get("stagnant_cycles", 0) or 0) + 1
            state["last_owner"] = owner_name
            if int(state["stagnant_cycles"]) < max(1, self._closure_deadlock_cycle_limit):
                continue

            recovered += 1
            best_candidate = next((row for row in candidates if row[1] is not owner), None)
            if best_candidate is not None:
                _, best_agent, affordances = best_candidate
                self.environment.construction.release_project_closure(project_id, agent_name=owner_name)
                self.environment.construction.claim_project_closure(project_id, best_agent.name, now_ts=self.time)
                reassigned += 1
                self.logger.log_event(
                    self.time,
                    "closure_reassignment_performed",
                    {
                        "project_id": str(project_id),
                        "from_owner": owner_name,
                        "to_owner": best_agent.name,
                        "trigger_event": trigger_event,
                        "stagnant_cycles": int(state["stagnant_cycles"]),
                        "reason": "owner_no_executable_project_action",
                        "candidate_actions": [str(a.get("action_type")) for a in affordances],
                    },
                )
            else:
                self.environment.construction.release_project_closure(project_id, agent_name=owner_name)
                self.logger.log_event(
                    self.time,
                    "closure_reopened_for_support",
                    {
                        "project_id": str(project_id),
                        "from_owner": owner_name,
                        "trigger_event": trigger_event,
                        "stagnant_cycles": int(state["stagnant_cycles"]),
                        "reason": "owner_no_executable_project_action_and_no_alternate_ready_owner",
                    },
                )
            state["stagnant_cycles"] = 0
        return recovered, reassigned

    def _run_readiness_reconciliation(self, trigger_event):
        before = dict(self._readiness_last_executable_actions or self._agent_executable_action_snapshot())
        witness_progress = {}
        for agent in self.agents:
            if hasattr(agent, "_refresh_goal_stack_view"):
                agent._refresh_goal_stack_view()
            if hasattr(agent, "_refresh_relevant_project_state_after_dik_change"):
                agent._refresh_relevant_project_state_after_dik_change(
                    sim_state=self,
                    trigger_source=f"reconciliation:{trigger_event}",
                    changed_rule_ids=set(),
                    changed_information_ids=set(),
                    changed_data_ids=set(),
                    relevant_project_ids=None,
                    blocker_relevant=False,
                )
            source_state = getattr(agent, "source_inspection_state", {}) or {}
            witness_progress[agent.name] = int(sum(1 for _, status in source_state.items() if str(status) == "inspected"))
        after = self._agent_executable_action_snapshot()
        self._readiness_last_executable_actions = after
        changed_agents = sorted([name for name in after.keys() if before.get(name) != after.get(name)])
        recovered, reassigned = self._recover_closure_deadlock(trigger_event=trigger_event)
        discussion_updates, unlocked = self._sync_validation_discussions(trigger_event=trigger_event)
        self.logger.log_event(
            self.time,
            "readiness_reconciled",
            {
                "trigger_event": trigger_event,
                "changed_agent_count": len(changed_agents),
                "changed_agents": changed_agents,
                "unchanged_agent_count": max(0, len(after) - len(changed_agents)),
                "witness_source_steps_by_agent": witness_progress,
                "closure_deadlock_recoveries": int(recovered),
                "closure_reassignments": int(reassigned),
                "validation_discussion_updates": int(discussion_updates),
                "validation_readiness_unlocked_by_externalized_support": int(unlocked),
                "had_change": bool(changed_agents),
            },
        )

    def _sync_validation_discussions(self, *, trigger_event=None):
        updates = 0
        unlocked = 0
        construction = getattr(self.environment, "construction", None)
        if construction is None:
            return updates, unlocked
        for project_id, project in (construction.projects or {}).items():
            if not isinstance(project, dict):
                continue
            if not bool(project.get("started")) and str(project.get("status") or "") not in {"ready_for_validation", "needs_repair"}:
                self._validation_discussion_state.pop(str(project_id), None)
                continue
            discussion = construction.ensure_validation_discussion(project_id, sim_time=self.time, trigger_reason=trigger_event)
            if not isinstance(discussion, dict):
                continue
            signature = (
                str(discussion.get("status") or ""),
                len(discussion.get("support_items") or []),
                len(discussion.get("conflict_items") or []),
                len(discussion.get("open_requests") or []),
                int(discussion.get("stagnation_count", 0) or 0),
                str(discussion.get("coordinator") or ""),
            )
            previous = self._validation_discussion_state.get(str(project_id))
            if previous != signature:
                updates += 1
                event_name = "validation_question_opened" if previous is None else "validation_question_updated"
                self.logger.log_event(
                    self.time,
                    event_name,
                    {
                        "project_id": str(project_id),
                        "status": discussion.get("status"),
                        "coordinator": discussion.get("coordinator"),
                        "support_count": len(discussion.get("support_items") or []),
                        "conflict_count": len(discussion.get("conflict_items") or []),
                        "open_request_count": len(discussion.get("open_requests") or []),
                        "trigger_event": trigger_event,
                    },
                )
            if (
                str(project.get("status")) == "ready_for_validation"
                and str(discussion.get("status")) in {"provisionally_supported", "resolved"}
                and len(discussion.get("conflict_items") or []) == 0
            ):
                unlocked += 1
                self.logger.log_event(
                    self.time,
                    "validation_readiness_unlocked_by_externalized_support",
                    {
                        "project_id": str(project_id),
                        "support_count": len(discussion.get("support_items") or []),
                        "trigger_event": trigger_event,
                    },
                )
            if int(discussion.get("stagnation_count", 0) or 0) >= max(3, self._closure_deadlock_cycle_limit):
                self.logger.log_event(
                    self.time,
                    "validation_question_stagnation_detected",
                    {
                        "project_id": str(project_id),
                        "stagnation_count": int(discussion.get("stagnation_count", 0) or 0),
                        "coordinator": discussion.get("coordinator"),
                    },
                )
            self._validation_discussion_state[str(project_id)] = signature
        return updates, unlocked

    def _on_readiness_reconciliation_event(self, event):
        if self._reconciliation_in_progress:
            return
        event_type = str(event.get("event_type") or "")
        if event_type not in self.READINESS_RECONCILIATION_TRIGGER_EVENTS:
            return
        self._reconciliation_in_progress = True
        try:
            self._run_readiness_reconciliation(event_type)
        finally:
            self._reconciliation_in_progress = False


    def _agent_manifest_row(self, agent):
        runtime = self.get_agent_brain_runtime(agent)
        return {
            "name": agent.name,
            "display_name": agent.display_name,
            "label": agent.agent_label,
            "role": agent.role,
            "controller_type": agent.controller_type_id(),
            "configured_backend": runtime["configured_backend"],
            "effective_backend": runtime.get("effective_backend"),
            "hard_demoted": bool(runtime.get("hard_demoted")),
            "hard_demoted_reason": runtime.get("hard_demoted_reason"),
            "fallback_count": runtime.get("fallback_count", 0),
            "fallback_backend": runtime["config"].fallback_backend,
            "local_model": runtime["config"].local_model if runtime["configured_backend"] != "rule_brain" else None,
            "planner_interval_steps": agent.planner_cadence.planner_interval_steps,
            "planner_timeout_seconds": agent.planner_cadence.planner_timeout_seconds,
            "planner_request_policy": getattr(agent.planner_cadence, "planner_request_policy", "legacy"),
            "split_mode_planning_interval_steps": getattr(agent.planner_cadence, "split_mode_planning_interval_steps", None),
            "split_mode_dik_integration_cooldown_steps": getattr(agent.planner_cadence, "split_mode_dik_integration_cooldown_steps", None),
            "split_mode_dik_batch_threshold": getattr(agent.planner_cadence, "split_mode_dik_batch_threshold", None),
            "planner_max_retries": agent.planner_cadence.planner_max_retries,
            "degraded_consecutive_failures_threshold": agent.planner_cadence.degraded_consecutive_failures_threshold,
            "degraded_cooldown_seconds": agent.planner_cadence.degraded_cooldown_seconds,
            "degraded_step_interval_multiplier": agent.planner_cadence.degraded_step_interval_multiplier,
            "high_latency_local_llm_mode": bool(agent.planner_cadence.high_latency_local_llm_mode),
            "unrestricted_local_qwen_mode": bool(agent.planner_cadence.unrestricted_local_qwen_mode),
            "high_latency_stale_result_grace_s": float(agent.planner_cadence.high_latency_stale_result_grace_s),
            "sticky_backend_demotion_enabled": bool(agent.planner_cadence.sticky_backend_demotion_enabled),
            "planner_blocks_sim_time": agent.planner_cadence.planner_blocks_sim_time,
            "construct_values": dict(getattr(agent, "construct_values", {})),
            "mechanism_overrides": dict(getattr(agent, "mechanism_overrides", {})),
            "mechanism_profile": dict(getattr(agent, "mechanism_profile", {})),
            "experimental_profile": dict(getattr(agent, "experimental_profile", {})),
            "hook_effects": {f"{k[0]}::{k[1]}::{k[2]}": float(v) for k, v in sorted(getattr(agent, "hook_effects", {}).items())},
            "mechanism_hook_keys": [f"{k[0]}::{k[1]}::{k[2]}" for k in sorted(getattr(agent, "hook_effects", {}).keys())],
        }

    def _resolve_task_condition(self, task_id):
        """Resolve the run's task condition (defaults + experimental_settings['task_condition']) and apply it before the world is built."""
        from modules.support_accounting import load_support_model
        from modules.task_condition import apply_to_support_model, apply_to_task_model, load_condition_config, resolve_task_condition

        self.task_condition = None
        self.support_model = None
        try:
            base_model = load_support_model(task_id)
        except FileNotFoundError:
            base_model = None
        config = load_condition_config(task_id)
        overrides = self.experimental_settings.get("task_condition")
        if not config and not overrides:
            self.support_model = base_model
            return
        self.task_condition = resolve_task_condition(self.task_model, base_model or {}, self.construction_parameters, overrides)
        apply_to_task_model(self.task_model, self.task_condition, config)
        for key, value in self.task_condition["resources"].items():
            self.construction_parameters[key] = value
        materials = self.task_condition.get("materials") or {}
        for pile_id, stock in (materials.get("stock") or {}).items():
            self.construction_parameters[f"{pile_id}_materials"] = dict(stock)
        if materials.get("option_units"):
            self.construction_parameters["option_material_units"] = materials["option_units"]
        self.support_model = apply_to_support_model(base_model, self.task_condition) if base_model else None

    def _resolve_agent_controller_spec(self, config, role_id):
        """This agent's own ControllerSpec: run-level assignment by agent name or role, else the agent config's `controller`.

        A legacy Ollama brain_backend alias (global or per agent) is ROUTED to an equivalent local_ollama spec (logged), never instantiated
        independently. None = the Procedural Baseline resolved from the run's configured backend."""
        from modules.controller_spec import LEGACY_OLLAMA_BACKENDS, LOCAL_OLLAMA, ControllerSpec

        name = config.get("name", config.get("display_name", role_id))
        assigned = self.controller_assignments_input
        for key in (name, role_id):
            if key in assigned:
                return ControllerSpec.from_value(assigned[key])
        if config.get("controller") is not None:
            return ControllerSpec.from_value(config.get("controller"))
        brain = dict(config.get("brain_config") or {})
        alias = str(brain.get("backend") or "").lower()
        options = brain
        if alias not in LEGACY_OLLAMA_BACKENDS and not alias and self._legacy_global_ollama:
            alias, options = self._legacy_global_ollama["alias"], {**self._legacy_global_ollama["options"], **brain}
        if alias in LEGACY_OLLAMA_BACKENDS:
            settings = {k: v for k, v in {"model": options.get("local_model"), "base_url": options.get("local_base_url"), "timeout_s": options.get("timeout_s")}.items() if v}
            spec = ControllerSpec(LOCAL_OLLAMA, settings).validated()
            self.logger.log_event(self.time, "legacy_ollama_backend_routed_to_controller_spec", {"agent": name, "legacy_backend": alias, "controller_type": LOCAL_OLLAMA, "settings": dict(settings)})
            return spec
        return None

    def _preflight_controller(self, agent_name, spec):
        from modules.controller_spec import LOCAL_OLLAMA

        if spec.controller_type != LOCAL_OLLAMA:
            return
        from modules import ollama_pilot

        settings = spec.full_settings()
        key = (settings["base_url"], settings["model"])
        if key not in self.ollama_preflight_results:
            self.ollama_preflight_results[key] = ollama_pilot.preflight(settings)  # raises ControllerUnavailableError with a clear reason
        if settings.get("warmup", True) and key not in self.ollama_warmup_results:
            cb = getattr(self, "startup_progress_callback", None)
            if callable(cb):
                cb("warming_model", 0, 0, agent_name, f"Warming model {settings['model']} (local load; the first load can take a minute)")
            warm = ollama_pilot.warm_up(settings)
            self.ollama_warmup_results[key] = warm
            self.logger.log_event(self.time, "ollama_warmup" if warm.get("warmed") else "ollama_warmup_failed", {"agent": agent_name, "model": settings["model"], **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in warm.items()}})
        self.logger.log_event(self.time, "ollama_preflight_ok", {"agent": agent_name, "model": settings["model"], "base_url": settings["base_url"], **{k: v for k, v in self.ollama_preflight_results[key].items() if k != "installed_models"}})

    def halt_for_controller_error(self, agent, failure):
        """failure_policy=stop_run: record an explicit controller-error terminal state; no fallback controller is ever consulted."""
        if self.controller_error is not None:
            return
        trace = getattr(failure, "trace", None) or {}
        self.controller_error = {"agent": agent.name, "agent_id": agent.agent_id, "role": agent.role, "controller_type": agent.controller_type_id(), "sim_time": float(self.time), "message": str(failure),
                                 "failure_class": trace.get("failure_class")}
        self.terminal_state = "controller_error"
        self.terminal_time = float(self.time)
        self.logger.log_event(self.time, "controller_error_run_halted", dict(self.controller_error))
        self.logger.log_event(self.time, "terminal_state_reached", {"terminal_state": "controller_error", "sim_time": float(self.time), "mission_success_evaluated": False})

    def record_controller_trace(self, record):
        """Durable per-decision controller record (exact prompt, raw response, validation, latency...) in logs/controller_decisions.jsonl."""
        import json as _json
        from pathlib import Path as pathlib_Path

        try:
            folder = pathlib_Path(self.logger.output_session.session_folder) / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "controller_decisions.jsonl", "a", encoding="utf-8") as fh:
                fh.write(_json.dumps(record, default=str, ensure_ascii=True) + "\n")
        except Exception as exc:  # observability must not break the run
            self.logger.log_event(self.time, "controller_trace_write_failed", {"error": repr(exc)})

    def _validate_controller_assignment_keys(self):
        from modules.controller_spec import ControllerConfigError

        known = {a.name for a in self.agents} | {a.role for a in self.agents}
        unknown = sorted(set(self.controller_assignments_input) - known)
        if unknown:
            raise ControllerConfigError(f"controller assignment names unknown agents {unknown}; agents are {sorted(a.name for a in self.agents)}")

    def controller_manifest(self):
        """Per-agent controller configuration (separate from the experimental profile), plus the seeds, for the session manifest."""
        from modules.controller_spec import CONTROLLER_TYPES, PROCEDURAL_BASELINE, condition_identity

        per_agent, specs = {}, {}
        for a in self.agents:
            spec = getattr(a, "controller_spec", None)
            backend = str((getattr(a, "brain_config", {}) or {}).get("backend", self.configured_brain_backend))
            if spec is None:
                legacy_procedural = resolve_pilot_id(backend) == "procedural_baseline"
                from modules.controller_spec import ControllerSpec
                spec_for_id = ControllerSpec(PROCEDURAL_BASELINE) if legacy_procedural else None
            else:
                spec_for_id = spec
            record = spec_for_id.to_dict() if spec_for_id is not None else {"controller_type": f"legacy_backend:{backend}", "settings": {}, "enabled": True, "implementation": "legacy generic provider", "implementation_version": None}
            profile = getattr(a, "experimental_profile", {}) or {}
            settings = dict(record.get("settings") or {})
            per_agent[a.name] = {
                "agent_id": a.agent_id,
                "role": a.role,
                "controller": record,
                "explicit_assignment": spec is not None,
                "brain_backend": backend,
                "experimental_profile": {
                    "gestalt_constructs": dict(profile.get("gestalt_constructs", {})),
                    "resolved_constituents": dict(profile.get("resolved_constituents", {})),
                },
                "seeds": {"world_seed": self.seed, "controller_generation_seed": settings.get("controller_generation_seed")},
            }
            if spec_for_id is not None and spec_for_id.controller_type == "local_ollama":
                pre = self.ollama_preflight_results.get((settings.get("base_url"), settings.get("model"))) or {}
                per_agent[a.name]["ollama"] = {"local_inference_only": True, "model": settings.get("model"), "base_url": settings.get("base_url"), "service_version": pre.get("version"),
                                              "resolved_model": pre.get("resolved_model"), "installed_models_at_start": pre.get("installed_models"),
                                              "temperature": settings.get("temperature"), "controller_generation_seed": settings.get("controller_generation_seed"),
                                              "max_output_tokens": settings.get("max_output_tokens"), "max_context_tokens": settings.get("max_context_tokens"),
                                              "prompt_budget_tokens": settings.get("prompt_budget_tokens"), "prompt_version": settings.get("prompt_version"),
                                              "inference_parameters": dict(settings.get("inference_parameters") or {}), "failure_policy": settings.get("failure_policy"),
                                              "max_retries": settings.get("max_retries"), "implementation_version": spec_for_id.type_info.implementation_version}
            if spec_for_id is not None:
                specs[a.name] = spec_for_id
        return {
            "schema": "controller_assignment/1",
            "composition_id": condition_identity(specs) if len(specs) == len(self.agents) else None,
            "per_agent": per_agent,
            "controller_error": self.controller_error,
            "known_controller_types": {k: {"enabled": v.enabled, "implementation": v.implementation} for k, v in CONTROLLER_TYPES.items()},
            "seed_policy": "world_seed drives the simulation and Procedural Baseline streams; controller_generation_seed is a separate per-agent field reserved for generative controllers",
        }

    @staticmethod
    def _build_pilot_adapter(provider, backend):
        """Wrap ``provider`` in the PilotAdapter matching ``backend``.

        Returns ``(pilot_id, pilot_display_name, adapter)``. Used for per-agent
        runtimes so each agent owns a coherent provider/adapter pair.
        """
        pilot_id = resolve_pilot_id(backend)
        pilot_display_name = resolve_pilot_display_name(backend)
        if pilot_id == "procedural_baseline":
            adapter = ProceduralBaselinePilotAdapter(provider=provider)
        else:
            adapter = GenericBrainProviderPilotAdapter(provider=provider, pilot_id=pilot_id, display_name=pilot_display_name)
        return pilot_id, pilot_display_name, adapter

    def _register_ollama_runtime(self, agent, spec):
        """Runtime for a local_ollama controller: its own adapter + a shape-compatible provider shim. No fallback backend exists."""
        from modules.ollama_pilot import OllamaControllerProvider, OllamaPilotAdapter

        settings = spec.full_settings()
        from modules.token_estimator import TokenEstimator

        estimator = self.token_estimators.setdefault(str(settings["model"]), TokenEstimator(str(settings["model"])))  # one learner per model tag per session
        adapter = OllamaPilotAdapter(settings, agent_id=agent.agent_id, role=agent.role, estimator=estimator, guard_provider=self._guard_for_adapter)
        provider = OllamaControllerProvider(adapter)
        cfg = BrainBackendConfig(backend="local_ollama_controller", local_base_url=settings["base_url"], local_model=str(settings["model"]), timeout_s=float(settings["timeout_s"]),
                                 max_retries=int(settings["max_retries"]), fallback_backend="none")
        self.agent_brain_runtime[agent.agent_id] = {
            "config": cfg, "provider": provider, "adapter": adapter, "pilot_id": adapter.pilot_id, "configured_pilot_id": adapter.pilot_id,
            "pilot_display_name": adapter.display_name, "configured_backend": cfg.backend, "effective_backend": cfg.backend, "hard_demoted": False,
            "hard_demoted_reason": None, "fallback_count": 0, "last_outcome_signature": None,
            "bootstrap": {"status": "not_run", "latency_ms": None, "validated_response": None, "summary_text": None, "summary_structured": None, "included_count": 0},
        }

    def _register_agent_brain_runtime(self, agent):
        spec = getattr(agent, "controller_spec", None)
        if spec is not None and spec.controller_type == "local_ollama":
            return self._register_ollama_runtime(agent, spec)
        cfg = BrainBackendConfig(
            backend=str(agent.brain_config.get("backend", self.configured_brain_backend) or self.configured_brain_backend),
            local_base_url=str(agent.brain_config.get("local_base_url", self.brain_backend_config.local_base_url) or self.brain_backend_config.local_base_url),
            local_endpoint=str(agent.brain_config.get("local_endpoint", self.brain_backend_config.local_endpoint) or self.brain_backend_config.local_endpoint),
            local_model=str(agent.brain_config.get("local_model", self.brain_backend_config.local_model) or self.brain_backend_config.local_model),
            timeout_s=float(agent.brain_config.get("timeout_s", self.brain_backend_config.timeout_s)),
            warmup_timeout_s=float(agent.brain_config.get("warmup_timeout_s", self.brain_backend_config.warmup_timeout_s)),
            completion_max_tokens=int(agent.brain_config.get("completion_max_tokens", self.brain_backend_config.completion_max_tokens)),
            startup_completion_max_tokens=int(agent.brain_config.get("startup_completion_max_tokens", self.brain_backend_config.startup_completion_max_tokens)),
            permissive_timeout_ceiling_s=float(agent.brain_config.get("permissive_timeout_ceiling_s", self.brain_backend_config.permissive_timeout_ceiling_s)),
            permissive_completion_ceiling_tokens=int(agent.brain_config.get("permissive_completion_ceiling_tokens", self.brain_backend_config.permissive_completion_ceiling_tokens)),
            unrestricted_local_qwen_mode=bool(agent.brain_config.get("unrestricted_local_qwen_mode", self.brain_backend_config.unrestricted_local_qwen_mode)),
            max_retries=int(agent.brain_config.get("max_retries", self.brain_backend_config.max_retries)),
            fallback_backend=str(agent.brain_config.get("fallback_backend", self.brain_backend_config.fallback_backend) or self.brain_backend_config.fallback_backend),
            debug=bool(agent.brain_config.get("debug", self.brain_backend_config.debug)),
        )
        provider = create_brain_provider(cfg)
        pilot_id, pilot_display_name, adapter = self._build_pilot_adapter(provider, cfg.backend)
        self.agent_brain_runtime[agent.agent_id] = {
            "config": cfg,
            "provider": provider,
            "adapter": adapter,
            "pilot_id": pilot_id,
            "configured_pilot_id": pilot_id,
            "pilot_display_name": pilot_display_name,
            "configured_backend": cfg.backend,
            "effective_backend": cfg.backend,
            "hard_demoted": False,
            "hard_demoted_reason": None,
            "fallback_count": 0,
            "last_outcome_signature": None,
            "bootstrap": {
                "status": "not_run",
                "latency_ms": None,
                "validated_response": None,
                "summary_text": None,
                "summary_structured": None,
                "included_count": 0,
            },
        }

    def get_agent_brain_runtime(self, agent):
        return self.agent_brain_runtime.get(agent.agent_id) or {
            "config": self.brain_backend_config,
            "provider": self.brain_provider,
            "adapter": self.pilot_adapter,
            "pilot_id": self.pilot_id,
            "pilot_display_name": self.pilot_display_name,
            "configured_backend": self.configured_brain_backend,
            "effective_backend": self.effective_brain_backend,
            "fallback_count": self.backend_fallback_count,
            "last_outcome_signature": None,
            "bootstrap": {
                "status": "not_run",
                "latency_ms": None,
                "validated_response": None,
                "summary_text": None,
                "summary_structured": None,
                "included_count": 0,
            },
        }

    def refresh_agent_backend_effective_state(self, agent, reason="runtime_update"):
        runtime = self.get_agent_brain_runtime(agent)
        if runtime.get("hard_demoted"):
            runtime["effective_backend"] = runtime["config"].fallback_backend or "rule_brain"
            agent.planner_state["fallback_only_ticks"] = int(agent.planner_state.get("fallback_only_ticks", 0)) + 1
            any_fallback = any(
                (rt.get("effective_backend") != rt.get("configured_backend")) or bool(rt.get("hard_demoted"))
                for rt in self.agent_brain_runtime.values()
            )
            self.effective_brain_backend = self.brain_backend_config.fallback_backend if any_fallback else self.configured_brain_backend
            self.backend_fallback_count = sum(int(rt.get("fallback_count", 0)) for rt in self.agent_brain_runtime.values())
            self.fallback_occurred = self.backend_fallback_count > 0
            return
        provider = runtime["provider"]
        configured = runtime["configured_backend"]
        effective = configured
        if hasattr(provider, "last_outcome") and isinstance(provider.last_outcome, dict):
            outcome = provider.last_outcome
            if outcome.get("fallback"):
                signature = (outcome.get("reason"), outcome.get("latency_ms"))
                if signature != runtime.get("last_outcome_signature"):
                    runtime["fallback_count"] += 1
                    runtime["last_outcome_signature"] = signature
                effective = runtime["config"].fallback_backend or "rule_brain"
            elif outcome.get("fallback") is False:
                runtime["last_outcome_signature"] = None
        runtime["effective_backend"] = effective
        if effective != configured:
            agent.planner_state["fallback_only_ticks"] = int(agent.planner_state.get("fallback_only_ticks", 0)) + 1

        any_fallback = any(
            (rt.get("effective_backend") != rt.get("configured_backend")) or bool(rt.get("hard_demoted"))
            for rt in self.agent_brain_runtime.values()
        )
        self.effective_brain_backend = self.brain_backend_config.fallback_backend if any_fallback else self.configured_brain_backend
        self.backend_fallback_count = sum(int(rt.get("fallback_count", 0)) for rt in self.agent_brain_runtime.values())
        self.fallback_occurred = self.backend_fallback_count > 0

    def is_agent_backend_hard_demoted(self, agent):
        runtime = self.get_agent_brain_runtime(agent)
        return bool(runtime.get("hard_demoted"))

    def sticky_backend_demotion_enabled(self, agent=None):
        if agent is not None and hasattr(agent, "planner_cadence"):
            return bool(getattr(agent.planner_cadence, "sticky_backend_demotion_enabled", False))
        return bool(
            self.planner_defaults.get(
                "sticky_backend_demotion_enabled",
                self.planner_defaults.get("allow_persistent_backend_demotion", False),
            )
        )

    def hard_demote_agent_backend(self, agent, reason, activate_bootstrap=True):
        runtime = self.get_agent_brain_runtime(agent)
        if runtime.get("hard_demoted"):
            return False
        fallback_backend = runtime["config"].fallback_backend or "rule_brain"
        runtime["provider"] = create_brain_provider(BrainBackendConfig(backend=fallback_backend))
        # Rebuild this agent's adapter around the replacement provider so the
        # runtime never holds an adapter wrapping the demoted provider.
        runtime["pilot_id"], runtime["pilot_display_name"], runtime["adapter"] = self._build_pilot_adapter(runtime["provider"], fallback_backend)
        runtime["effective_backend"] = fallback_backend
        runtime["hard_demoted"] = True
        runtime["hard_demoted_reason"] = str(reason)
        runtime["fallback_count"] = int(runtime.get("fallback_count", 0)) + 1
        self.backend_fallback_count = sum(int(rt.get("fallback_count", 0)) for rt in self.agent_brain_runtime.values())
        self.fallback_occurred = True
        if hasattr(agent, "planner_state") and isinstance(agent.planner_state, dict):
            agent.planner_state["fallback_only_ticks"] = int(agent.planner_state.get("fallback_only_ticks", 0)) + 1
        if hasattr(agent, "clear_planner_inflight_state"):
            agent.clear_planner_inflight_state(sim_state=self, reason=f"hard_demote:{reason}")
        if activate_bootstrap and hasattr(agent, "activate_fallback_bootstrap"):
            agent.activate_fallback_bootstrap(sim_state=self, reason=f"hard_demote:{reason}")
        self.logger.log_event(
            self.time,
            "agent_backend_hard_demoted",
            {
                "agent": agent.name,
                "agent_id": agent.agent_id,
                "configured_backend": runtime.get("configured_backend"),
                "effective_backend": runtime.get("effective_backend"),
                "reason": str(reason),
                "fallback_backend": fallback_backend,
            },
        )
        self.logger.update_session_manifest(extra_metadata=self._backend_settings_for_manifest())
        return True


    def _code_provenance(self):
        """Which simulator code produced this run: git commit, branch, uncommitted changes, and a hash of modules/.

        Computed once per run. The modules hash still identifies the code when git is unavailable
        (for example a copied checkout). Never raises.
        """
        global _CODE_PROVENANCE_CACHE
        if _CODE_PROVENANCE_CACHE is not None:  # the code does not change within a process
            return dict(_CODE_PROVENANCE_CACHE)
        import hashlib
        import subprocess

        root = Path(__file__).resolve().parents[1]

        def git(*args):
            try:
                out = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=10)
                return out.stdout.strip() if out.returncode == 0 else None
            except Exception:
                return None

        status = git("status", "--porcelain", "--untracked-files=no")
        digest = hashlib.sha1()
        for path in sorted((root / "modules").glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        prov = {
            "git_sha": git("rev-parse", "HEAD"),
            "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_dirty": None if status is None else bool(status),
            "modules_sha1": digest.hexdigest()[:12],
        }
        _CODE_PROVENANCE_CACHE = dict(prov)
        return prov

    def _condition_provenance(self):
        """Hashes of the task package and experimental config files, so a condition can be reconstructed exactly."""
        import hashlib

        root = Path(__file__).resolve().parents[1]
        task_dir = root / "config" / "tasks" / str(getattr(self.task_model, "task_id", "mars_colony"))
        out = {}
        for label, directory in (("task", task_dir), ("experimental", root / "config" / "experimental")):
            for path in sorted(directory.glob("*")):
                if path.is_file() and path.suffix in {".csv", ".json"}:
                    out[f"{label}/{path.name}"] = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        return out

    def _experimental_manifest(self):
        from modules.experimental_profile import load_experimental_profile_config

        cfg = load_experimental_profile_config()
        return {
            "panel": "first_pass_compact_experimental_panel",
            "schema": cfg.get("schema"),
            "status": cfg.get("status"),
            "precedence": list(cfg.get("precedence", [])),
            "run_level_settings": dict(self.experimental_settings),
            **self._profile_mode_manifest(cfg),
            "memory_config": dict(cfg.get("memory", {})),
            "per_agent": {
                a.name: {
                    "gestalt_constructs": dict((getattr(a, "experimental_profile", {}) or {}).get("gestalt_constructs", {})),
                    "generated_constituents": dict((getattr(a, "experimental_profile", {}) or {}).get("generated_constituents", {})),
                    "explicit_constituent_overrides": dict((getattr(a, "experimental_profile", {}) or {}).get("explicit_constituent_overrides", {})),
                    "resolved_constituents": dict((getattr(a, "experimental_profile", {}) or {}).get("resolved_constituents", {})),
                    "legacy_overrides_of_constituent_mechanisms": dict((getattr(a, "experimental_profile", {}) or {}).get("legacy_overrides_of_constituent_mechanisms", {})),
                    "legacy_overrides_of_residual_mechanisms": dict((getattr(a, "experimental_profile", {}) or {}).get("legacy_overrides_of_residual_mechanisms", {})),
                    "constituent_mechanisms": dict((getattr(a, "experimental_profile", {}) or {}).get("constituent_mechanisms", {})),
                    "residual_mechanism_values": {k: float(getattr(a, "mechanism_profile", {}).get(k)) for k in ((getattr(a, "experimental_profile", {}) or {}).get("residual_mechanism_references") or {}) if k in getattr(a, "mechanism_profile", {})},
                    "resolved_mechanisms": dict(getattr(a, "mechanism_profile", {})),
                    "hook_effects": {f"{k[0]}::{k[1]}::{k[2]}": float(v) for k, v in sorted(getattr(a, "hook_effects", {}).items())},
                }
                for a in self.agents
            },
            "provenance_hashes": self._condition_provenance(),
            "code_provenance": self._code_provenance(),
        }

    def _profile_mode_manifest(self, cfg):
        from modules.experimental_profile import resolve_profile_mode

        record = resolve_profile_mode(self.experimental_settings.get("profile_mode"), config=cfg)
        return {
            "profile_mode": record["profile_mode"],
            "profile_mode_label": record["profile_mode_label"],
            "residual_policy": record["residual_policy"],
            "residual_mechanism_references": record["residual_mechanism_references"],
            "residual_reference_label": record["residual_reference_label"],
        }

    def _backend_settings_for_manifest(self):
        cfg = self.brain_backend_config
        return {
            "experimental_panel": self._experimental_manifest() if getattr(self, "agents", None) else {"run_level_settings": dict(self.experimental_settings)},
            "task_condition": getattr(self, "task_condition", None),
            "code_provenance": self._code_provenance(),
            "dik_error": getattr(self, "dik_error_condition", None),
            "controller_assignments": self.controller_manifest() if getattr(self, "agents", None) else {},
            "configured_brain_backend": self.configured_brain_backend,
            "effective_brain_backend": self.effective_brain_backend,
            "brain_backend": self.configured_brain_backend,
            "pilot_id": self.pilot_id,
            "pilot_display_name": self.pilot_display_name,
            "seed": self.seed,
            "terminal_state": getattr(self, "terminal_state", None),
            "terminal_time": getattr(self, "terminal_time", None),
            "legacy_backend_alias": "rule_brain" if self.pilot_id == "procedural_baseline" else None,
            "fallback_backend": cfg.fallback_backend,
            "local_model_name": cfg.local_model if self.configured_brain_backend != "rule_brain" else None,
            "local_base_url": cfg.local_base_url if self.configured_brain_backend != "rule_brain" else None,
            "local_endpoint": cfg.local_endpoint if self.configured_brain_backend != "rule_brain" else None,
            "timeout_s": cfg.timeout_s if self.configured_brain_backend != "rule_brain" else None,
            "warmup_timeout_s": cfg.warmup_timeout_s if self.configured_brain_backend != "rule_brain" else None,
            "high_latency_local_llm_mode": bool(self.planner_defaults.get("high_latency_local_llm_mode", False)),
            "unrestricted_local_qwen_mode": bool(self.planner_defaults.get("unrestricted_local_qwen_mode", False)),
            "planner_blocks_sim_time_default": self.planner_defaults.get("planner_blocks_sim_time"),
            "effective_planner_timeout_seconds": float(self.planner_defaults.get("planner_timeout_seconds", 0.0) or 0.0),
            "effective_warmup_timeout_seconds": float(self.brain_backend_config.warmup_timeout_s or 0.0),
            "effective_planner_completion_max_tokens": int(self.brain_backend_config.completion_max_tokens),
            "stale_result_relaxation_enabled": bool(self.planner_defaults.get("high_latency_local_llm_mode", False)) and float(self.planner_defaults.get("high_latency_stale_result_grace_s", 0.0) or 0.0) > 0.0,
            "high_latency_stale_result_grace_s": float(self.planner_defaults.get("high_latency_stale_result_grace_s", 0.0) or 0.0),
            "sticky_backend_demotion_enabled": bool(self.sticky_backend_demotion_enabled()),
            "permissive_timeout_ceiling_s": float(self.brain_backend_config.permissive_timeout_ceiling_s or 0.0),
            "permissive_completion_ceiling_tokens": int(self.brain_backend_config.permissive_completion_ceiling_tokens or 0),
            "provider_class": self.brain_provider.__class__.__name__,
            "local_backend_alias": "ollama_openai_compatible" if self.configured_brain_backend in {"local_http", "openai_compatible_local", "ollama_local", "ollama"} else None,
            "fallback_occurred": self.backend_fallback_count > 0,
            "fallback_count": self.backend_fallback_count,
            "planner_trace_enabled": bool(self.planner_defaults.get("enable_planner_trace", True)),
            "planner_trace_mode": str(self.planner_defaults.get("planner_trace_mode", "full") or "full"),
            "planner_trace_max_chars": int(self.planner_defaults.get("planner_trace_max_chars", 12000) or 12000),
            "planner_trace_artifact": "logs/planner_trace.jsonl" if bool(self.planner_defaults.get("enable_planner_trace", True)) else None,
            "backend_warmup": self.provider_warmup_status,
            "bootstrap_summary_max_chars": self.bootstrap_summary_max_chars,
            "planner_barrier_policy": self.planner_barrier_policy,
            "planner_barrier_active": bool(self.planner_barrier_state.get("active")),
            "planner_barrier_pause_count": int(self.planner_barrier_state.get("pause_count", 0)),
            "planner_barrier_total_wallclock_wait_s": float(self.planner_barrier_state.get("total_wallclock_wait_s", 0.0)),
            "planner_blocking_backends_detected": sorted(
                {
                    str(self.get_agent_brain_runtime(agent).get("effective_backend", self.configured_brain_backend))
                    for agent in self.agents
                    if hasattr(agent, "planner_request_blocks_sim_time")
                    and bool(agent.planner_request_blocks_sim_time(sim_state=self, runtime=self.get_agent_brain_runtime(agent)))
                }
            ),
        }

    def _collect_blocking_planner_requests(self):
        active = []
        for agent in self.agents:
            planner_state = getattr(agent, "planner_state", {}) or {}
            if planner_state.get("status") != "in_flight":
                continue
            runtime = self.get_agent_brain_runtime(agent)
            if not hasattr(agent, "planner_request_blocks_sim_time"):
                continue
            if not bool(agent.planner_request_blocks_sim_time(sim_state=self, runtime=runtime)):
                continue
            active.append(
                {
                    "agent_id": agent.agent_id,
                    "agent_name": agent.name,
                    "request_id": planner_state.get("request_id"),
                    "reason": planner_state.get("barrier_reason") or "planner_request_in_flight",
                    "effective_backend": runtime.get("effective_backend", self.configured_brain_backend),
                    "configured_backend": runtime.get("configured_backend", self.configured_brain_backend),
                }
            )
        return active

    def _refresh_planner_barrier_state(self):
        now_wallclock = time.perf_counter()
        blocking_requests = self._collect_blocking_planner_requests()
        barrier_active = bool(blocking_requests) and self.planner_barrier_policy == "global"
        state = self.planner_barrier_state
        state["blocking_agent_ids"] = [row["agent_id"] for row in blocking_requests]
        state["blocking_request_ids"] = [row["request_id"] for row in blocking_requests if row.get("request_id")]
        state["reason"] = blocking_requests[0]["reason"] if blocking_requests else None
        if barrier_active and not state.get("active"):
            state["active"] = True
            state["pause_started_wallclock_at"] = now_wallclock
            state["pause_started_sim_time"] = float(self.time)
            state["pause_started_tick"] = int(round(self.time * 1000.0))
            state["pause_count"] = int(state.get("pause_count", 0)) + 1
            self.logger.log_event(
                self.time,
                "planner_barrier_started",
                {
                    "cognition_pause_reason": state.get("reason"),
                    "blocking_request_ids": list(state.get("blocking_request_ids", [])),
                    "blocking_agent_ids": list(state.get("blocking_agent_ids", [])),
                    "planner_barrier_policy": self.planner_barrier_policy,
                },
            )
        elif barrier_active and state.get("active"):
            if now_wallclock - float(state.get("last_active_emit_at", 0.0) or 0.0) >= 0.2:
                wait_s = max(0.0, now_wallclock - float(state.get("pause_started_wallclock_at") or now_wallclock))
                state["last_active_emit_at"] = now_wallclock
                self.logger.log_event(
                    self.time,
                    "planner_barrier_active",
                    {
                        "cognition_pause_reason": state.get("reason"),
                        "blocking_request_ids": list(state.get("blocking_request_ids", [])),
                        "blocking_agent_ids": list(state.get("blocking_agent_ids", [])),
                        "wallclock_wait_s": wait_s,
                    },
                )
        elif (not barrier_active) and state.get("active"):
            wait_s = max(0.0, now_wallclock - float(state.get("pause_started_wallclock_at") or now_wallclock))
            state["total_wallclock_wait_s"] = float(state.get("total_wallclock_wait_s", 0.0)) + wait_s
            state["last_wallclock_wait_s"] = wait_s
            self.logger.log_event(
                self.time,
                "planner_barrier_resolved",
                {
                    "cognition_pause_reason": state.get("reason"),
                    "blocking_request_ids": list(state.get("blocking_request_ids", [])),
                    "blocking_agent_ids": list(state.get("blocking_agent_ids", [])),
                    "wallclock_wait_s": wait_s,
                },
            )
            self.logger.log_event(
                self.time,
                "planner_barrier_released",
                {
                    "wallclock_wait_s": wait_s,
                    "planner_barrier_pause_count": int(state.get("pause_count", 0)),
                    "planner_barrier_total_wallclock_wait_s": float(state.get("total_wallclock_wait_s", 0.0)),
                },
            )
            state["active"] = False
            state["reason"] = None
            state["blocking_agent_ids"] = []
            state["blocking_request_ids"] = []
            state["pause_started_wallclock_at"] = None
            state["pause_started_sim_time"] = None
            state["pause_started_tick"] = None
            state["last_active_emit_at"] = 0.0

    def _observability_now_wallclock(self, now_wallclock=None):
        now = time.perf_counter() if now_wallclock is None else float(now_wallclock)
        if self.run_stopped_wallclock_at is not None:
            return min(now, float(self.run_stopped_wallclock_at))
        return now

    def _current_planner_barrier_wait_s(self, now_wallclock=None):
        state = self.planner_barrier_state
        if not state.get("active"):
            return 0.0
        now = self._observability_now_wallclock(now_wallclock)
        start = float(state.get("pause_started_wallclock_at") or now)
        return max(0.0, now - start)

    def get_observability_status(self, now_wallclock=None):
        now = self._observability_now_wallclock(now_wallclock)
        run_elapsed_s = max(0.0, now - float(self.run_started_wallclock_at))
        current_pause_wait_s = self._current_planner_barrier_wait_s(now)
        completed_pause_wait_s = float(self.planner_barrier_state.get("total_wallclock_wait_s", 0.0) or 0.0)
        cumulative_pause_wait_s = completed_pause_wait_s + current_pause_wait_s
        blocking_request_ids = list(self.planner_barrier_state.get("blocking_request_ids", []))
        blocking_agent_ids = list(self.planner_barrier_state.get("blocking_agent_ids", []))
        return {
            "run_wallclock_elapsed_s": run_elapsed_s,
            "sim_time_elapsed_s": float(self.time),
            "barrier_active": bool(self.planner_barrier_state.get("active")),
            "current_cognition_pause_elapsed_s": current_pause_wait_s,
            "cumulative_cognition_wait_s": cumulative_pause_wait_s,
            "completed_cognition_wait_s": completed_pause_wait_s,
            "barrier_pause_count": int(self.planner_barrier_state.get("pause_count", 0) or 0),
            "last_barrier_duration_s": float(self.planner_barrier_state.get("last_wallclock_wait_s", 0.0) or 0.0),
            "blocking_request_ids": blocking_request_ids,
            "blocking_agent_ids": blocking_agent_ids,
        }

    def _refresh_backend_effective_state(self, reason="runtime_update"):
        configured = self.configured_brain_backend
        provider = self.brain_provider
        effective = configured
        fallback_happened = False
        fallback_reason = None
        if hasattr(provider, "last_outcome") and isinstance(provider.last_outcome, dict):
            outcome = provider.last_outcome
            if outcome.get("fallback"):
                signature = (outcome.get("reason"), outcome.get("latency_ms"))
                if signature != self._last_backend_outcome_signature:
                    fallback_happened = True
                    self._last_backend_outcome_signature = signature
                fallback_reason = outcome.get("reason")
                effective = self.brain_backend_config.fallback_backend or "rule_brain"
            elif outcome.get("fallback") is False:
                self._last_backend_outcome_signature = None
        if fallback_happened:
            self.backend_fallback_count += 1
            self.fallback_occurred = True
            self.logger.log_event(
                self.time,
                "brain_provider_fallback",
                {
                    "configured_brain_backend": configured,
                    "effective_brain_backend": effective,
                    "provider": provider.__class__.__name__,
                    "fallback_provider": "RuleBrain",
                    "reason": fallback_reason,
                    "fallback_hint": getattr(provider, "last_outcome", {}).get("hint"),
                    "local_model_name": self.brain_backend_config.local_model if configured != "rule_brain" else None,
                    "local_base_url": self.brain_backend_config.local_base_url if configured != "rule_brain" else None,
                    "local_endpoint": self.brain_backend_config.local_endpoint if configured != "rule_brain" else None,
                    "timeout_s": self.brain_backend_config.timeout_s if configured != "rule_brain" else None,
                    "fallback_count": self.backend_fallback_count,
                },
            )
            if self.backend_fallback_count >= 3:
                self.logger.log_event(
                    self.time,
                    "repeated_backend_fallback_detected",
                    {
                        "configured_brain_backend": configured,
                        "effective_brain_backend": effective,
                        "reason": fallback_reason,
                        "repetition_count": self.backend_fallback_count,
                        "window_size": 3,
                    },
                )
        previous_effective = self.effective_brain_backend
        self.effective_brain_backend = effective
        if previous_effective != self.effective_brain_backend:
            self.logger.log_event(
                self.time,
                "effective_brain_backend_updated",
                {
                    "configured_brain_backend": configured,
                    "effective_brain_backend": self.effective_brain_backend,
                    "reason": reason,
                },
            )



    def _agent_templates(self):
        return dict(self.task_model.manifest.get("agent_templates", {}))

    def _resolve_agent_config_with_template(self, config):
        cfg = dict(config)
        template_id = cfg.get("template_id")
        templates = self._agent_templates()
        if template_id and template_id in templates:
            merged = dict(templates.get(template_id, {}))
            for k, v in cfg.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    base = dict(merged.get(k, {}))
                    base.update(v)
                    merged[k] = base
                else:
                    merged[k] = v
            return merged
        return cfg

    def update(self, base_dt):
        if self.controller_error is not None:
            return  # explicit controller-error terminal state: nothing advances and no other controller takes over
        if self.inference_closed:
            return  # stopped run: nothing advances
        layout = getattr(self.environment.construction, "layout", None)
        if layout is not None:
            layout.now = float(self.time)  # sim time stamped on brick place/remove events
        if self._inference_governor is not None:
            self._inference_governor.pump()  # start queued model calls (FIFO) as capacity / pause / memory floor allow; never blocks
        if self.async_inference and self.inference_pending():
            return  # inference barrier: no simulated time passes while a model call is queued or running
        dt = base_dt * self.speed_multiplier
        rule_brain_runtime = str(self.effective_brain_backend or self.configured_brain_backend).lower() == "rule_brain"
        for agent in self.agents:
            agent.current_time = self.time
            if not rule_brain_runtime:
                agent._check_inflight_timeout(self)
                agent._poll_planner_request(self, self.environment)
            if hasattr(agent, "_poll_dik_integration_request"):
                agent._poll_dik_integration_request(self)
        self._refresh_planner_barrier_state()
        if self.planner_barrier_state.get("active"):
            for agent in self.agents:
                self.logger.log_agent_state(self.time, agent)
            return

        previous_phase_index = self.environment.current_phase_index
        previous_phase = self.environment.get_current_phase() or {"name": "default"}
        self.environment.update(self.time)
        if self.environment.current_phase_index != previous_phase_index:
            current_phase = self.environment.get_current_phase() or {"name": "default"}
            self.logger.log_event(
                self.time,
                "phase_transition",
                {
                    "from_phase": previous_phase.get("name", "default"),
                    "to_phase": current_phase.get("name", "default"),
                    "from_index": previous_phase_index,
                    "to_index": self.environment.current_phase_index,
                },
            )
            self._snapshot_rubric(previous_phase, "phase_end")
        for project in self.environment.construction.projects.values():
            if isinstance(project, dict):
                self.team_knowledge_manager.upsert_construction_artifact(project, self.time)

        for agent in self.agents:
            agent.current_time = self.time
            if self.environment.construction.is_agent_transporting(agent.name):
                self.logger.log_event(
                    self.time,
                    "agent_occupied_transport",
                    {"agent": agent.name},
                )
                self.logger.log_agent_state(self.time, agent)
                continue
            agent.update(dt, self.environment, sim_state=self, planner_lifecycle_already_polled=True)
            agent.compare_and_repair_construction(self.environment.construction, sim_state=self)
            self.refresh_agent_backend_effective_state(agent, reason="planner_call")
            self.logger.log_agent_state(self.time, agent)

        self._reconcile_uncommitted_closure_owners()
        self._flush_team_plan_lifecycle()
        self.metrics.on_step(dt)

        self.time += dt
        if self.terminal_state is None and int(self.time) % 5 == 0:
            self._check_terminal_state()

        if self.flash_mode or (self.time - self._last_save_time >= self.save_interval):
            self.logger.save_csv()
            self._last_save_time = self.time

    def _end_on_resources_exhausted(self):
        """Task-package policy (task_manifest.json terminal_policy); engine default keeps early termination."""
        policy = (getattr(self.task_model, "manifest", None) or {}).get("terminal_policy") or {}
        return bool(policy.get("end_on_resources_exhausted", True))

    def _check_terminal_state(self):
        """Terminal conditions derivable from authoritative simulator state (no success semantics).

        - time_expired: the task package's phase schedule (sum of phase durations) has run out.
        - resources_exhausted: no brick remains anywhere or in transit, and no unfinished project or bridge
          can still advance without bricks, so no agent action can change the construction outcome.
        """
        reason = None
        phases = list(self.environment.phases or [])
        total_s = sum(float(p.get("duration_minutes", 0.0) or 0.0) * 60.0 for p in phases)
        if total_s > 0.0 and self.time >= total_s:
            reason = "time_expired"
        else:
            construction = self.environment.construction
            bricks_left = sum(int(getattr(p, "quantity", 0) or 0) for p in construction.resource_nodes.values())
            carried = sum(int(((getattr(a, "transport_state", {}) or {}).get("carrying") or {}).get("quantity", 0) or 0) for a in self.agents)
            if bricks_left <= 0 and carried <= 0:
                can_still_advance = any(
                    p.get("status") != "complete" and (bool(p.get("resource_complete")) or bool(p.get("started")) and bool(p.get("structurally_complete")))
                    for p in construction.projects.values()
                )
                bridge = construction.bridges.get("bridge_bc")
                bridge_can_finish = bridge is not None and bridge.status != "complete" and int(bridge.delivered_resources) >= int(bridge.required_resources)
                if not can_still_advance and not bridge_can_finish:
                    # A world condition: recorded once. It ends the mission only if the task package says so.
                    if self.resources_exhausted_time is None:
                        self.resources_exhausted_time = float(self.time)
                        self.logger.log_event(self.time, "resources_exhausted", {"sim_time": float(self.time), "ends_mission": self._end_on_resources_exhausted()})
                    if self._end_on_resources_exhausted():
                        reason = "resources_exhausted"
        if reason is not None:
            self.terminal_state = reason
            self.terminal_time = float(self.time)
            self.logger.log_event(self.time, "terminal_state_reached", {"terminal_state": reason, "sim_time": float(self.time), "mission_success_evaluated": False})
        return reason

    def _dik_error_measures(self):
        """The run's DIK error condition, team accuracy kept apart from team agreement, and per-agent error/conflict/repair counts."""
        from modules.dik_error import team_accuracy_and_agreement

        return {
            "condition": dict(getattr(self, "dik_error_condition", None) or {}),
            "team": team_accuracy_and_agreement(self.agents),
            "per_agent": {a.name: a.dik_error_snapshot() for a in self.agents if hasattr(a, "dik_error_snapshot")},
        }

    def _experimental_process_measures(self):
        """Smallest set of process measures needed to verify the seven manipulations; per agent and summed per team."""
        per_agent = {a.name: {"resolved_constituents": dict((getattr(a, "experimental_profile", {}) or {}).get("resolved_constituents", {})), **a.experimental_metrics_snapshot()} for a in self.agents}
        team = {}
        for row in per_agent.values():
            for key, value in row.items():
                if isinstance(value, dict):
                    if key == "resolved_constituents":
                        continue
                    target = team.setdefault(key, {})
                    for k, v in value.items():
                        if isinstance(v, (int, float)):
                            target[k] = target.get(k, 0) + v
                elif isinstance(value, (int, float)):
                    team[key] = team.get(key, 0) + value
        team.pop("resolved_constituents", None)
        links = [dict(l) for l in self.environment.construction.connectors]
        return {
            "per_agent": per_agent,
            "team": team,
            "connections": {"total": len(links), "cross_site": sum(1 for l in links if l.get("cross_site_connection"))},
        }

    def _flush_team_plan_lifecycle(self):
        """Time-driven plan lifecycle (expiry) plus logging of store-level lifecycle events (commit, supersede, expire, revise)."""
        manager = self.team_knowledge_manager
        manager.expire_due_plans(self.time)
        for event in manager.drain_lifecycle_events():
            self.logger.log_event(self.time, event["event_type"], dict(event["payload"]))

    def _outcome_breakdown(self):
        """Core structures vs connectors vs support (modules.support_accounting); never raises into the final-measures path."""
        try:
            from modules.support_accounting import validated_structure_breakdown

            return validated_structure_breakdown(self.environment.construction, self.metrics._structural_support_report())
        except Exception as exc:  # reporting must not break shutdown
            return {"schema": "outcome_breakdown/1", "error": repr(exc)}

    def _rubric_needs_for(self, phase):
        needs = (getattr(self, "task_condition", None) or {}).get("needs_by_phase") or {}
        values = needs.get((phase or {}).get("id"))
        if not values:
            return None
        return {k: v for k, v in values.items() if not k.startswith("cumulative_")}

    def _evaluate_rubric(self, phase):
        """Experimenter-rubric outcome against the cumulative needs of ``phase`` (read-only; None without a support model)."""
        from modules.rubric_outcome import evaluate_rubric

        model = getattr(self, "support_model", None)
        if not model:
            return None
        result = evaluate_rubric(self.environment.construction, model, needs=self._rubric_needs_for(phase))
        result["phase"] = (phase or {}).get("id")
        return result

    def _snapshot_rubric(self, phase, reason):
        result = self._evaluate_rubric(phase)
        if result is None:
            return
        result.update({"time": round(float(self.time), 2), "reason": reason})
        snapshots = self.__dict__.setdefault("rubric_snapshots", {})
        snapshots[str(result.get("phase") or (phase or {}).get("name") or len(snapshots))] = result
        self.logger.log_event(self.time, "rubric_snapshot", {"phase": result.get("phase"), "reason": reason, "counts": result["counts"]})

    def _final_measures(self):
        """Authoritative end-of-run state read from the simulator (construction / environment)."""
        construction = self.environment.construction
        projects = [
            {
                "project_id": pid,
                "type": p.get("type"),
                "site_id": p.get("site_id"),
                "status": p.get("status"),
                "started": bool(p.get("started")),
                "validated_complete": bool(p.get("validated_complete")),
                "correct": p.get("correct", True),
                "delivered_bricks": int((p.get("delivered_resources") or {}).get("bricks", 0) or 0),
                "required_bricks": int((p.get("required_resources") or {}).get("bricks", 0) or 0),
            }
            for pid, p in sorted(construction.projects.items())
        ]
        by_status = {}
        for row in projects:
            by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        piles = {pid: {"remaining": int(getattr(pile, "quantity", 0) or 0), "initial": int(getattr(pile, "max_quantity", 0) or 0)} for pid, pile in construction.resource_nodes.items()}
        bridges = {bid: {"status": b.status, "delivered": int(b.delivered_resources), "required": int(b.required_resources)} for bid, b in construction.bridges.items()}
        phase = self.environment.get_current_phase() or {}
        events_by_type = getattr(self.metrics, "events_by_type", {})
        return {
            "run": {
                "experiment_name": getattr(self.logger.output_session, "experiment_name", None),
                "task_id": getattr(self.task_model, "task_id", None),
                "seed": self.seed,
                "sim_time_end": round(float(self.time), 2),
                "terminal_state": self.terminal_state or "stopped_before_terminal",
                "terminal_time": self.terminal_time,
                "resources_exhausted_time": self.resources_exhausted_time,
                "phase_at_end": phase.get("name"),
                "pilots": {a.agent_id: self.get_agent_brain_runtime(a).get("pilot_id") for a in self.agents},
                "code_provenance": self._code_provenance(),
            },
            "mission": {
                # The Mars task package defines phase targets (colonists to support) but not the capacity
                # each structure provides, so mission success is not evaluated here (see README/engineering log).
                "mission_success": None,
                "success_evaluation": "not_defined_in_task_package",
                "phase_targets": {p.get("name"): dict(p.get("colonist_manifest") or {}) for p in (self.environment.phases or [])},
            },
            "construction": {
                "projects": projects,
                "projects_by_status": by_status,
                "structures_validated": sum(1 for r in projects if r["validated_complete"]),  # legacy all-types count: NOT a performance readout (see outcome_breakdown)
                "outcome_breakdown": self._outcome_breakdown(),
                "bricks_delivered_to_projects": sum(r["delivered_bricks"] for r in projects),
                "bricks_delivered_to_bridges": sum(b["delivered"] for b in bridges.values()),
                "resource_piles": piles,
                "bridges": bridges,
                "site_capacity": construction.get_site_capacity_summary(),
                "materials": construction.materials_summary() if hasattr(construction, "materials_summary") else None,
                "pending_material_needs": {pid: p.get("material_need") for pid, p in sorted(construction.projects.items()) if isinstance(p, dict) and p.get("material_need")},
                "build_space": self._build_space_measures(),
            },
            "task_condition": getattr(self, "task_condition", None),
            "experimenter_rubric": {
                "end_of_run": self._evaluate_rubric(phase),
                "phase_end_snapshots": dict(getattr(self, "rubric_snapshots", {}) or {}),
            },
            "team_plan_process": self.plan_process.summary(self.time, len(self.agents)),
            "experimental": self._experimental_process_measures(),
            "dik_error": self._dik_error_measures(),
            "action_feedback": {
                "repeated_action_failure_events": int(events_by_type.get("repeated_action_failure", 0)),
                "agents_final_action_outcomes": {a.agent_id: list(getattr(a, "recent_action_outcomes", [])[-3:]) for a in self.agents},
            },
        }

    def _build_space_measures(self):
        layout = getattr(self.environment.construction, "layout", None)
        if layout is None:
            return None
        links = layout.links
        snap = layout.snapshot()
        return {"sites": layout.space_summary(), "bricks_in_place": len(layout.bricks), "bricks_by_material": snap["brick_count_by_material"],
                "links": len(links), "link_run_studs": sum(int(l["run_studs"]) for l in links), "link_run_units": sum(int(l["run_units"]) for l in links),
                "size_clamped_by_space": {pid: p.get("size_clamped_by_space_from") for pid, p in self.environment.construction.projects.items()
                                          if isinstance(p, dict) and p.get("size_clamped_by_space_from")}}

    def _write_colony_layout(self):
        """Per run: logs/brick_placements.jsonl (every place/remove with sim time and grid box), measures/colony_layout.json (final
        footprints, links, bricks) and colony_view.html (a self-contained 3-D viewer with a time slider). See modules/build_space.py."""
        construction = self.environment.construction
        layout = getattr(construction, "layout", None)
        if layout is None:
            return
        from modules.colony_viewer import write_viewer

        session = self.logger.output_session
        with session.build_log_path("brick_placements.jsonl").open("w", encoding="utf-8") as handle:
            for event in layout.events:
                handle.write(json.dumps(event) + "\n")
        snapshot = {**layout.snapshot(construction.projects), "run": {"session_folder": str(session.session_folder), "sim_time": float(self.time), "seed": getattr(self, "seed", None)}}
        with session.build_measure_path("colony_layout.json").open("w", encoding="utf-8") as handle:
            json.dump(snapshot, handle, indent=1, default=str)
        write_viewer(snapshot, layout.events, session.session_folder / "colony_view.html", title=str(session.session_folder.name))

    def configure_resources(self, mode="conservative", max_concurrent=None, memory_floor_mb=None):
        """Resource mode for local-model runs (set before Start). Only 'custom' honours explicit values; no hardware capacity is inferred."""
        self.resource_settings = resolve_resource_settings(mode, max_concurrent, memory_floor_mb)
        if self._inference_governor is not None:
            self._inference_governor.max_concurrent = self.resource_settings["max_concurrent_inference"]
            self._inference_governor.memory_floor_mb = self.resource_settings["memory_floor_mb"]
        if self._resource_guard is not None:
            self._resource_guard.memory_floor_mb = self.resource_settings["memory_floor_mb"]
            self._resource_guard.mode = self.resource_settings["resource_mode"]
        return dict(self.resource_settings)

    def _ollama_loaded_models_probe(self):
        """Names of models currently loaded in the local Ollama (/api/ps), or None if unreachable. Runs on the monitor thread only."""
        from modules import ollama_pilot

        for agent in self.agents:
            spec = getattr(agent, "controller_spec", None)
            if spec is not None and getattr(spec, "controller_type", None) == "local_ollama":
                base = spec.full_settings().get("base_url") or "http://127.0.0.1:11434"
                return [m["name"] for m in ollama_pilot.client_factory(base, 3.0).loaded_models()]
        return None

    def _ollama_loaded_detail_probe(self):
        """[{name, size_bytes, size_vram_bytes}] for models loaded in the local Ollama (/api/ps), or None if unreachable (read-only)."""
        from modules import ollama_pilot

        for agent in self.agents:
            spec = getattr(agent, "controller_spec", None)
            if spec is not None and getattr(spec, "controller_type", None) == "local_ollama":
                base = spec.full_settings().get("base_url") or "http://127.0.0.1:11434"
                return ollama_pilot.client_factory(base, 3.0).loaded_models()
        return None

    def resource_guard(self):
        """The ONE protective core (RAM floor + optional NVIDIA GPU checks) used by the GUI governor and by headless synchronous inference."""
        if self._resource_guard is None:
            from modules.host_resources import HostResourceMonitor
            from modules.resource_guard import ResourceGuard

            if self.resource_monitor is None:  # the GUI may share its own monitor; otherwise this run owns one
                self.resource_monitor = HostResourceMonitor(interval_s=3.0, ollama_ps=self._ollama_loaded_models_probe, ollama_detail=self._ollama_loaded_detail_probe)
                self._owns_resource_monitor = True
            self._resource_guard = ResourceGuard(self.resource_monitor, self.resource_settings["memory_floor_mb"], mode=self.resource_settings["resource_mode"],
                                                 on_event=lambda name, payload: self.logger.log_event(self.time, name, dict(payload)))
        return self._resource_guard

    def _guard_for_adapter(self):
        """Headless/synchronous inference is guarded inside the adapter; the async (GUI) path is guarded by the governor, so no double wait."""
        return None if self.async_inference else self.resource_guard()

    def inference_governor(self):
        if self._inference_governor is None:
            from modules.inference_governor import InferenceGovernor

            guard = self.resource_guard()
            if getattr(self, "_owns_resource_monitor", False) and getattr(self.resource_monitor, "_thread", None) is None:
                self.resource_monitor.start()
            rs = self.resource_settings
            self._inference_governor = InferenceGovernor(rs["max_concurrent_inference"], rs["memory_floor_mb"], monitor=self.resource_monitor, guard=guard,
                                                         on_event=lambda name, payload: self.logger.log_event(self.time, name, dict(payload)))
            self._inference_governor.paused = bool(self.inference_paused)
        return self._inference_governor

    def set_inference_paused(self, paused):
        """GUI Pause: no NEW model call is started while paused (calls already running finish; their results are consumed on resume)."""
        self.inference_paused = bool(paused)
        if self._inference_governor is not None:
            self._inference_governor.paused = self.inference_paused

    def resource_status(self):
        """Read-only text fields for the GUI resource panel (cached telemetry; never probes)."""
        from modules.host_resources import format_snapshot

        gov = self._inference_governor
        snap = self.resource_monitor.snapshot() if self.resource_monitor is not None else {}
        return format_snapshot(snap, queued=gov.queue_depth if gov else 0, active=gov.active_count if gov else 0, mode=self.resource_settings["resource_mode"],
                               throttled_reason=gov.throttled_reason if gov else None)

    def inference_governor_stats(self):
        return None if self._inference_governor is None else self._inference_governor.stats()

    def inference_pending(self):
        """True while any agent has a model call that has not returned."""
        return any((getattr(a, "_llm_job", None) is not None and not a._llm_job["future"].done()) for a in self.agents)

    def _close_inference(self):
        """Run is stopping: no further attempts are started, late results are discarded, nothing waits for the model."""
        self.inference_closed = True
        for a in self.agents:
            adapter = (self.get_agent_brain_runtime(a) or {}).get("adapter") if hasattr(self, "get_agent_brain_runtime") else None
            if hasattr(adapter, "cancel"):
                adapter.cancel()
            a._llm_job = None
        if self._inference_governor is not None:
            discarded = self._inference_governor.close()  # queued (never-started) jobs are dropped; running ones finish unconsumed
            if discarded:
                self.logger.log_event(self.time, "inference_queue_discarded", {"discarded_jobs": discarded})
        if self.resource_monitor is not None and getattr(self, "_owns_resource_monitor", False):
            self.resource_monitor.stop()

    def stop(self):
        self._close_inference()
        if self.run_stopped_wallclock_at is None:
            self.run_stopped_wallclock_at = time.perf_counter()
        self.runtime_witness_audit_result = self.runtime_witness_audit.finalize()
        self.metrics.finalize()
        try:
            self.logger.output_session.write_final_measures(self._final_measures())
        except Exception as exc:  # never let artifact writing break shutdown
            self.logger.log_event(self.time, "final_measures_write_failed", {"error": repr(exc)})
        try:
            self._write_colony_layout()
        except Exception as exc:
            self.logger.log_event(self.time, "colony_layout_write_failed", {"error": repr(exc)})
        self.logger.update_session_manifest(
            extra_metadata={
                **self._backend_settings_for_manifest(),
                **self.execution_metadata,
                "resource_settings": dict(self.resource_settings),
                "inference_governor": self.inference_governor_stats(),
                "resource_guard": self._resource_guard.manifest_state() if self._resource_guard is not None else None,
                "resource_protection": {"inference_path": ("async_gui_governor" if self.async_inference else "synchronous_headless"), "guard_active": self._resource_guard is not None,
                                        "max_concurrent_inference": self.resource_settings["max_concurrent_inference"], "resource_mode": self.resource_settings["resource_mode"]},
                "token_estimators": {m: e.state() for m, e in self.token_estimators.items()},
            }
        )
        self.logger.save_csv()
        self.planner_executor.shutdown(wait=False, cancel_futures=True)


    def _distance(self, p1, p2):
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return math.hypot(dx, dy)

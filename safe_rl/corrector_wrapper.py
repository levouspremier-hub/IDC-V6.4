"""M4.5 / M4.4a 训练/评估同语义 wrapper。

同一版正确器同时用于训练与评估。raw action **逐元素原样**记录；exec action 是
正确器（H 步 MIP 原始动作投影）的**第 0 步**输出；reward、next observation 与
环境 info 均由 exec action 产生。

红线：不修改 raw log-prob 或任何 PPO 记录；exec action 绝不覆盖 raw action。
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from contracts.models import DispatchProposal, SystemSnapshot
from planning.corrector import Correction, correct, validate_corrector_budget
from planning.snapshot_adapter import build_snapshot

INVENTORY_OBSERVATION_VERSION = "terminal-state-observation-v1"
INVENTORY_OBSERVATION_FIELDS = ("current_soc", "target_soc", "episode_remaining_fraction")
ORIGINAL_REWARD_VERSION = "original-env-reward-v1"
COMMON_SGD_REWARD_VERSION = "common-sgd-degradation-v1"
POTENTIAL_REWARD_VERSION = "common-sgd-potential-smooth-v1"


class UnexecutableCorrectionError(RuntimeError):
    """A rejected proposal is retained, not executed as a synthetic zero action."""
    def __init__(self, snapshot, proposal, correction, *, cause=None):
        if correction is None:
            super().__init__(f"solver raised: {cause}")
            self.evidence = {"snapshot": snapshot.model_dump(mode="json"),
                             "proposal": proposal.model_dump(mode="json"),
                             "failure": "solver_exception", "detail": str(cause),
                             "environment_step_executed": False}
            return
        missing_dispatch = correction.executable and correction.task_dispatch is None
        detail = ('missing original task dispatch' if missing_dispatch else correction.reason)
        super().__init__(f"no executable correction: {detail}")
        self.evidence = {"snapshot": snapshot.model_dump(mode="json"),
                         "proposal": proposal.model_dump(mode="json"),
                         "failure": ('task_dispatch_missing' if missing_dispatch
                                     else str(correction.failure)),
                         "detail": detail,
                         "stage_a_status": correction.stage_a_status,
                         "stage_b_status": correction.stage_b_status,
                         "audit": correction.audit,
                         "inventory_audit": correction.inventory_audit,
                         "candidate_check": correction.candidate_check,
                         "environment_step_executed": False}


class EnvironmentExecutionError(RuntimeError):
    """Retain an executable proposal rejected during the real environment call."""
    def __init__(self, snapshot: SystemSnapshot, proposal: DispatchProposal,
                 correction: Correction, raw_action: np.ndarray, exec_action: np.ndarray, *,
                 cursor_after: int | None, cause: Exception):
        super().__init__(f"environment execution raised: {cause}")
        assert correction.task_dispatch is not None
        self.evidence = {
            "snapshot": snapshot.model_dump(mode="json"),
            "proposal": proposal.model_dump(mode="json"),
            "raw_action": raw_action.tolist(), "exec_action": exec_action.tolist(),
            "task_dispatch": correction.task_dispatch.model_dump(mode="json"),
            "failure": "environment_execution_exception",
            "cause_type": type(cause).__name__, "detail": str(cause),
            "stage_a_status": correction.stage_a_status,
            "stage_b_status": correction.stage_b_status,
            "audit": copy.deepcopy(correction.audit),
            "inventory_audit": copy.deepcopy(correction.inventory_audit),
            "candidate_check": copy.deepcopy(correction.candidate_check),
            "environment_cursor_before": snapshot.step,
            "environment_cursor_after": cursor_after,
            # An unchanged cursor does not exclude partial state mutation.
            "environment_step_executed": (
                True if cursor_after is not None and cursor_after > snapshot.step else None),
            "rollback_performed": False,
        }


class CorrectorWrapper(gym.Wrapper):
    def __init__(self, env, *, corrector_time_limit_s: float,
                 execution_observer: Callable[[dict], None] | None = None):
        """`corrector_time_limit_s` 必须显式给出（单次投影调用的全局预算，秒）。

        不提供隐式默认值：运行时预算决策必须由调用方显式作出。
        """
        if execution_observer is not None and not callable(execution_observer):
            raise ValueError('execution_observer must be callable or None')
        super().__init__(env)
        self.execution_observer = execution_observer
        n_group = int(env.unwrapped.model.N)
        expected_low = np.array([0.] * n_group + [-1.], dtype=np.float32)
        if (not isinstance(env.action_space, gym.spaces.Box)
                or env.action_space.shape != (n_group + 1,)
                or not np.array_equal(env.action_space.low, expected_low)
                or not np.array_equal(env.action_space.high, np.ones(n_group + 1))):
            raise ValueError(
                f"current action contract requires {n_group + 1} values with "
                "compute in [0,1] and signed storage in [-1,1]; "
                "historical environments are unsupported")
        budget = validate_corrector_budget(corrector_time_limit_s, name='corrector_time_limit_s')
        self.stop_on_unexecutable = False
        self.corrector_time_limit_s = budget
        self._inventory_previous_context: dict | None = None
        self._inventory_audits: list[dict] = []
        self.reward_version = getattr(
            env.unwrapped, "terminal_inventory_reward_version", ORIGINAL_REWARD_VERSION)
        if self.reward_version not in (ORIGINAL_REWARD_VERSION, COMMON_SGD_REWARD_VERSION,
                                       POTENTIAL_REWARD_VERSION):
            raise ValueError("unknown inventory reward semantics")
        if self.reward_version in (COMMON_SGD_REWARD_VERSION, POTENTIAL_REWARD_VERSION):
            if not bool(getattr(env.unwrapped, "terminal_inventory_enabled", False)):
                raise ValueError("inventory reward semantics require terminal inventory contract")
            if env.unwrapped.cost_ref <= 0 or env.unwrapped.bess_degradation_cost_ref <= 0:
                raise ValueError("inventory reward semantics require positive frozen scales")
        self.reward_gamma = 0.
        if self.reward_version == POTENTIAL_REWARD_VERSION:
            gamma = getattr(env.unwrapped, "terminal_inventory_reward_gamma", None)
            if gamma is None or not np.isfinite(gamma) or not 0 < gamma <= 1:
                raise ValueError("potential reward requires explicit valid PPO discount")
            self.reward_gamma = float(gamma)
        self.inventory_observation_version = getattr(
            env.unwrapped, "terminal_inventory_observation_version", None)
        if self.inventory_observation_version is not None:
            if self.inventory_observation_version != INVENTORY_OBSERVATION_VERSION:
                raise ValueError("unknown terminal inventory observation version")
            if not bool(getattr(env.unwrapped, "terminal_inventory_enabled", False)):
                raise ValueError(
                    "inventory observation version requires terminal inventory contract")
            self.observation_space = gym.spaces.Box(
                low=np.concatenate((env.observation_space.low, np.zeros(3, dtype=np.float32))),
                high=np.concatenate((env.observation_space.high, np.ones(3, dtype=np.float32))),
                dtype=np.float32)

    def _stability_potential(self):
        base = self.env.unwrapped
        return (-float(base.reward_load_smooth_weight) * float(np.mean(np.abs(
            base.prev_loads - base.base_load)))
                - float(base.reward_action_smooth_weight) * float(
                    np.mean(np.abs(base.prev_action))))

    def _inventory_observation(self, observation):
        if self.inventory_observation_version is None:
            return observation
        base = self.env.unwrapped
        remaining = (int(base.horizon) - int(base.current_step)) / int(base.horizon)
        state = np.asarray([base.bess_soc, base.bess_soc_target, remaining], dtype=np.float32)
        if not np.all(np.isfinite(state)) or np.any(state < 0) or np.any(state > 1):
            raise ValueError("terminal policy observation state is invalid")
        return np.concatenate((np.asarray(observation, dtype=np.float32), state))

    def policy_observation(self):
        """Read current state with the same transformation used by reset/step."""
        base = self.env.unwrapped
        observation = (np.zeros(self.env.observation_space.shape, dtype=np.float32)
                       if int(base.current_step) >= int(base.horizon)
                       else base._get_obs())
        return self._inventory_observation(observation)

    def reset(self, *, seed=None, options=None):
        self._inventory_previous_context = None
        self._inventory_audits = []
        observation, info = self.env.reset(seed=seed, options=options)
        if self.inventory_observation_version is not None:
            info["policy_observation_version"] = self.inventory_observation_version
            info["inventory_observation_fields"] = INVENTORY_OBSERVATION_FIELDS
        return self._inventory_observation(observation), info

    def step(self, action):
        raw_action = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        n_group = self.env.model.N
        if raw_action.size != n_group + 1:
            raise ValueError(
                f"raw action requires {n_group + 1} values, got {raw_action.size}; "
                "legacy action dimensions are unsupported")
        proposal = DispatchProposal(
            compute_actions=[float(x) for x in raw_action[:n_group]],
            storage_action=float(raw_action[n_group]),
        )

        correction_started = time.perf_counter()
        snapshot = build_snapshot(self.env)
        snapshot_wall_s = time.perf_counter() - correction_started
        if (getattr(self.env.unwrapped, 'formal', False)
                and snapshot.current_execution_power is None):
            raise ValueError('formal execution requires current observation power context')
        observer = self.execution_observer
        captured_input = None
        if observer is not None:
            # Copy the actual inputs before either solver or environment can consume them.
            # The default path does not serialize full planning state or grow PPO info.
            captured_input = {'schema': 'idc-executed-projection-input-v1',
                              'snapshot': snapshot.model_dump(mode='json'),
                              'proposal': proposal.model_dump(mode='json'),
                              'raw_action': raw_action.tolist()}
        try:
            correction = correct(
                snapshot, proposal, time_limit_s=self.corrector_time_limit_s)
        except Exception as exc:
            raise UnexecutableCorrectionError(snapshot, proposal, None, cause=exc) from exc

        if not correction.executable or correction.task_dispatch is None:
            raise UnexecutableCorrectionError(snapshot, proposal, correction)
        if captured_input is not None:
            captured_input['task_dispatch'] = correction.task_dispatch.model_dump(mode='json')

        correction_wall_s = time.perf_counter() - correction_started
        exec_action = np.concatenate(
            [
                np.asarray(correction.exec_compute_actions, dtype=np.float64),
                np.array(
                    [correction.exec_storage_action], dtype=np.float64
                ),
            ]
        )

        previous_potential = (self._stability_potential()
                              if self.reward_version == POTENTIAL_REWARD_VERSION else 0.)
        try:
            obs, reward, terminated, truncated, info = self.env.step(
                exec_action, task_dispatch=correction.task_dispatch)
        except Exception as exc:
            cursor_after = getattr(self.env.unwrapped, 'current_step', None)
            if type(cursor_after) is not int:
                cursor_after = None
            raise EnvironmentExecutionError(
                snapshot, proposal, correction, raw_action, exec_action,
                cursor_after=cursor_after, cause=exc) from exc
        info['task_dispatch_audit'].update(
            task_model_version=correction.task_dispatch.task_model_version,
            cohorts=[m.model_dump(mode='json') if m is not None else None
                     for m in correction.task_dispatch.cohorts],
            profile_keys=list(correction.task_dispatch.profile_keys))
        original_reward = float(reward)
        original_degradation_reward = float(info["r_bess_degradation"])
        purchase_slope = float(self.env.reward_cost_weight / self.env.cost_ref)
        degradation_slope = float(
            self.env.reward_bess_degradation_weight / self.env.bess_degradation_cost_ref)
        original_load_smooth = float(info["r_load_smooth"])
        original_action_smooth = float(info["r_action_smooth"])
        next_potential = 0.
        if self.reward_version in (COMMON_SGD_REWARD_VERSION, POTENTIAL_REWARD_VERSION):
            degradation_slope = purchase_slope
            info["r_bess_degradation"] = -degradation_slope * float(info["bess_degradation_cost"])
            reward = original_reward - original_degradation_reward + info["r_bess_degradation"]
        if self.reward_version == POTENTIAL_REWARD_VERSION:
            next_potential = (0. if terminated or truncated else self._stability_potential())
            info["r_potential_smooth"] = self.reward_gamma * next_potential - previous_potential
            info["r_load_smooth"] = info["r_action_smooth"] = 0.
            reward = (reward - original_load_smooth - original_action_smooth
                      + info["r_potential_smooth"])
        info["reward_total"] = float(reward)
        info["reward_semantics_audit"] = {
            "version": self.reward_version, "original_env_reward": original_reward,
            "original_degradation_reward": original_degradation_reward,
            "original_load_smooth": original_load_smooth,
            "original_action_smooth": original_action_smooth,
            "potential_before": previous_potential, "potential_after": next_potential,
            "potential_discount": self.reward_gamma if self.reward_version
            == POTENTIAL_REWARD_VERSION else None,
            "purchase_reward_per_sgd": purchase_slope,
            "degradation_reward_per_sgd": degradation_slope,
            "equivalent_degradation_weight": degradation_slope
            * float(self.env.bess_degradation_cost_ref),
        }

        # raw 原样保留（逐元素）；exec 为正确器第 0 步投影输出
        info["raw_action"] = raw_action
        info["exec_action"] = exec_action
        info["correction_reason"] = str(correction.failure)
        info["correction_detail"] = correction.reason
        info["correction_executable"] = correction.executable
        info["correction_execution_source"] = correction.execution_source
        info["correction_candidate_check"] = correction.candidate_check
        info["correction_solver_timeout"] = str(correction.failure) in (
            "timeout", "stage_b_timeout_feasible", "stage_a_timeout_bounded_feasible")
        info["correction_total_wall_s"] = correction_wall_s
        info["correction_snapshot_wall_s"] = snapshot_wall_s
        info["correction_solve_time_s"] = float(correction.solve_time_s)
        info["business_gap"] = float(correction.business_gap)
        info["deadline_shortfall_work"] = float(correction.deadline_shortfall_work)
        # 审计字段（两阶段与后端）
        info["planner_backend"] = correction.planner_backend
        info["stage_a_status"] = correction.stage_a_status
        info["stage_b_status"] = correction.stage_b_status
        info["stage_a_solve_time_s"] = float(correction.stage_a_solve_time_s)
        info["stage_b_solve_time_s"] = float(correction.stage_b_solve_time_s)
        info["stage_a_objective"] = float(correction.stage_a_objective)
        info["stage_b_objective"] = float(correction.stage_b_objective)
        info["projection_offset"] = float(correction.projection_offset)
        if bool(getattr(snapshot, "terminal_inventory_enabled", False)):
            info["inventory_audit"] = {
                **correction.inventory_audit,
                "actual_energy_kwh": float(self.env.bess_energy_kWh),
                "actual_soc": float(self.env.bess_soc),
                "episode_complete": bool(terminated),
                "actual_terminal_band_gap_kwh": (max(
                    (float(self.env.bess_soc_target)
                     - float(self.env.bess_soc_final_tolerance))
                    * float(self.env.bess_capacity_kWh) - float(self.env.bess_energy_kWh),
                    float(self.env.bess_energy_kWh) - (float(self.env.bess_soc_target)
                        + float(self.env.bess_soc_final_tolerance))
                    * float(self.env.bess_capacity_kWh), 0.0) if terminated else None),
                "actual_terminal_target_gap_kwh": (
                    abs(float(self.env.bess_energy_kWh) - float(self.env.bess_soc_target
                        * self.env.bess_capacity_kWh)) if terminated else None),
                "terminal_execution_residual_kwh": (
                    float(self.env.bess_energy_kWh)
                    - correction.inventory_audit["predicted_terminal_kwh"]
                    if terminated and correction.inventory_audit.get("predicted_terminal_kwh")
                    is not None
                    else None),
            }
            self._record_inventory_progress(snapshot, correction.inventory_audit, info, terminated)
            info["inventory_training_diagnostics"] = {
                key: float(value) for key, value in info.items() if key.startswith("r_")
            }
            info["inventory_training_diagnostics"].update(
                charge_kw=float(info["bess_charge_power_kW"]),
                discharge_kw=float(info["bess_discharge_power_kW"]),
                actual_storage_action=(
                    float(info["bess_discharge_power_kW"])
                    / float(self.env.bess_discharge_power_max_kW)
                    - float(info["bess_charge_power_kW"])
                    / float(self.env.bess_charge_power_max_kW)),
            )
        if self.inventory_observation_version is not None:
            info["policy_observation_version"] = self.inventory_observation_version
        observation = self._inventory_observation(obs)
        if observer is not None:
            assert captured_input is not None
            captured_input['exec_action'] = exec_action.tolist()
            captured_input['outcome'] = {
                'observation': np.asarray(observation).tolist(), 'reward': float(reward),
                'terminated': bool(terminated), 'truncated': bool(truncated),
                'task_dispatch_audit': copy.deepcopy(info['task_dispatch_audit'])}
            # Observer errors propagate after the real step. Never retry, roll back or
            # report a synthetic success; the source producer must preserve the failure.
            observer(captured_input)
        return observation, reward, terminated, truncated, info

    def _record_inventory_progress(self, snapshot, planned, info, terminated):
        from contracts.inventory import summarize_inventory_audits

        def forecast_signature(start):
            forecast = snapshot.planning_forecast
            vectors = {key: list(getattr(forecast, key))[start:] for key in (
                "temperature", "base_idc_power", "pv", "wind", "arrival")}
            if vectors["arrival"]:
                vectors["arrival"][0] = 0.  # Current arrived work is represented by real tasks.
            return hashlib.sha256(json.dumps(vectors, sort_keys=True).encode()).hexdigest()

        current_known = {str(t.task_id): t.remaining_work for t in snapshot.tasks}
        previous = self._inventory_previous_context
        gap = planned.get("target_gap_kwh")
        review = {"step": snapshot.step, "gap_increase_kwh": 0., "classification": "initial",
                  "input_revision": False, "known_progress_error_work": 0.,
                  "new_arrived_work": 0., "energy_progress_error_kwh": 0.,
                  "prediction_error_proven": False}
        if previous is not None:
            input_revision = forecast_signature(0) != previous["forecast_tail_sha256"]
            progress = max((abs(current_known.get(task, 0.) - value)
                            for task, value in previous["expected_remaining_work"].items()),
                           default=0.)
            new_work = sum(value for task, value in current_known.items()
                           if task not in previous["expected_remaining_work"])
            energy_error = (abs(snapshot.soc_kwh - previous["expected_energy_kwh"])
                            if previous["expected_energy_kwh"] is not None else None)
            increase = (max(float(gap) - previous["planning_gap_kwh"], 0.)
                        if gap is not None and previous["planning_gap_kwh"] is not None else 0.)
            classification = "unchanged_recovery"
            if increase > 1e-6:
                if progress > 1e-6 or energy_error is None or energy_error > 1e-6:
                    classification = "execution_progress_revision"
                elif new_work > 1e-6 or input_revision:
                    classification = "observed_planning_input_revision"
                else:
                    classification = "planner_consistency_loss"
            review.update(gap_increase_kwh=increase, classification=classification,
                          input_revision=input_revision, known_progress_error_work=progress,
                          new_arrived_work=new_work, energy_progress_error_kwh=energy_error,
                          previous_expected_forecast_sha256=previous["forecast_tail_sha256"],
                          actual_planning_forecast_sha256=forecast_signature(0))
        audit = info["inventory_audit"]
        audit["transition_review"] = review
        self._inventory_audits.append(audit)
        task_work = planned.get("planned_step0_task_work", {})
        self._inventory_previous_context = {
            "forecast_tail_sha256": forecast_signature(1),
            "expected_remaining_work": {task: max(value - task_work.get(task, 0.), 0.)
                                        for task, value in current_known.items()},
            "expected_energy_kwh": planned.get("planned_next_energy_kwh"),
            "planning_gap_kwh": gap}
        if terminated:
            audit["terminal_gap_assessment"] = summarize_inventory_audits(
                self._inventory_audits, audit["actual_terminal_target_gap_kwh"])

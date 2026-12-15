"""Run one frozen train-only solver-free arm, including boundary evaluations."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from envs import mixed_cloud
from envs.overnight_tasks import OvernightTaskClock, close_day, open_day
from envs.ranked_env import RankedEnv
from evaluation.adapter import neutral_rule
from evaluation.inventory import evaluate_with_inventory
from evaluation.service_standard import FROZEN_PROJECT_SERVICE_STANDARD, MIXED_SERVICE_STANDARD
from runs.writer import write_run
from safe_rl_v2.controlled_formal_train import _generators
from safe_rl_v2.formal_train_loop import build_lagrangian, build_optimizer
from safe_rl_v2.ranked_checkpoint import load_boundary, write_boundary
from safe_rl_v2.ranked_learning import REJECTION_ADVANTAGE, RejectedAction, Transition, update
from safe_rl_v2.ranked_policy import SCHEMA, RankedPolicy, observe
from safe_rl_v2.solver_free_guard import forbid_online_optimization
from scripts.ranked_train_inputs import ROOT, load_input, registered

ARMS = {"A": None, "B": None, "C": None, "D05": 0.5, "D1": 1.0, "D2": 2.0}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    os.replace(tmp, path)


class Episode(RankedEnv):
    v3 = False
    dispatch = False
    price_dispatch = False
    continuous_battery = False
    safe_wait = False
    mixed_workload = False
    scheduling_reward = "legacy"

    def choose(self, obs):
        state = observe(self, v3=self.v3, dispatch=self.dispatch, service_mode=self.safe_wait)
        if self.arm == "A":
            self.pending = None
            return neutral_rule(obs)
        if hasattr(self.policy, "act_env"):
            if self.training:
                raise ValueError("research reference controllers cannot supply PPO samples")
            try:
                raw, order, detail = self.policy.act_env(self, state)
            except Exception as exc:
                self.failure_detail = f'{type(exc).__name__}: {exc}'
                raise
            self.reference_diagnostic = detail
            self.pending = (state, torch.tensor(raw, dtype=torch.float32), order,
                            torch.tensor(0.), torch.zeros(5))
            return raw
        raw, order, lp, val = self.policy.act(
            state, self.rng, rank=self.arm != "B", deterministic=not self.training and not getattr(self,"sampled_execution",False)
        )
        self.pending = (state, raw, order, lp, val)
        if getattr(self, "battery_diagnostics", False):
            with torch.no_grad():
                mean = self.policy.parameters_for(state)[0][-1].item()
                std = self.policy.base.log_std[-1].exp().item()
            self.battery_diagnostic = dict(
                mean=mean, std=std,
                charge_probability=(1 - (self.policy.battery_exploration or 0.))
                * 0.5 * math.erfc(mean / std / math.sqrt(2))
                + (self.policy.battery_exploration or 0.) * 0.5,
                reward_value=float(val[0]), energy_value=float(val[4]) if len(val) == 5 else None,
            )
        return raw.numpy()

    def potential(self):
        return (
            -self.reward_load_smooth_weight * np.abs(self.prev_loads - self.base_load).mean()
            - self.reward_action_smooth_weight * np.abs(self.prev_action).mean()
        )

    def unavoidable_soc_gap(self):
        # Optimistic nameplate bound: even at maximum power, can the final band be reached?
        if getattr(self, "continuous_battery", False) or self.bess_capacity_kWh <= 0:
            return 0.0
        hours = (self.horizon - self.current_step) * self.delta_t_hours
        max_gain = (
            hours
            * self.bess_charge_power_max_kW
            * self.bess_charge_efficiency
            / self.bess_capacity_kWh
        )
        max_drop = (
            hours
            * self.bess_discharge_power_max_kW
            / self.bess_discharge_efficiency
            / self.bess_capacity_kWh
        )
        return max(
            0.0,
            self.bess_soc_target - self.bess_soc_final_tolerance - self.bess_soc - max_gain,
            self.bess_soc - max_drop - self.bess_soc_target - self.bess_soc_final_tolerance,
        )

    def step(self, action):
        prev = self.potential()
        order = None
        if self.pending and self.pending[2] is not None:
            order = tuple(self.pending[0].ids[i] for i in self.pending[2])
        if self.continuous_battery and self.arm == "A":
            order = tuple(
                str(t.task_id)
                for t in sorted(
                    self.candidates(),
                    key=lambda t: (
                        -t.priority,
                        t.latest_finish_time,
                        t.arrival_time,
                        str(t.task_id),
                    ),
                )
            )
        trace = {
            "step": int(self.current_step),
            "task_step": int(self.task_step),
            "raw": np.asarray(action).tolist(),
            "active_ids": list(self.pending[0].ids)
            if self.pending
            else [str(t.task_id) for t in self.candidates()],
            "order": order,
            "old_raw_log_prob": float(self.pending[3]) if self.pending and self.training else None,
        }
        self.trace.append(trace)
        if hasattr(self, "reference_diagnostic"):
            trace["reference_controller"] = self.reference_diagnostic
        mixture = getattr(getattr(self, "policy", None), "battery_exploration", None)
        if self.pending and mixture is not None:
            from safe_rl_v2.battery_learning import probability_contract

            trace["raw_probability_contract"] = probability_contract(mixture)
            if getattr(self.policy, "raw_probability_contract", None) is not None:
                trace["raw_probability_contract"] = self.policy.raw_probability_contract.copy()
        if getattr(self, "battery_diagnostics", False) and self.pending:
            trace["battery_policy"] = self.battery_diagnostic
        try:
            command = action
            if self.dispatch:
                from envs.ranked_dispatch import dispatch_command, due_feedback, peak_feedback

                command, order, trace["bounds"] = dispatch_command(self, action, order)
                trace["execution_order"] = order
                trace["mapped"] = command.tolist()
                if self.safe_wait:
                    waiting_tasks = self.candidates()
                    speed_count_ref = self._task_count_ref()
                    from envs.ranked_scheduling_reward import PROTOCOL, event_snapshot

                    if self.scheduling_reward not in ("legacy", PROTOCOL):
                        raise ValueError("unknown scheduling reward protocol")
                    switching_before = event_snapshot(waiting_tasks)
                previous_peak = self.episode_grid_peak_power_kW
                due = [
                    t
                    for t in self.tasks
                    if t.arrival_time <= self.task_step
                    and t.latest_finish_time == self.task_step + 1
                ]
            elif self.v3:
                from envs.ranked_v3_action import map_action
                from safe_rl_v2.ranked_policy import completion_slack

                command, trace["bounds"] = map_action(self, action, order)
                trace["mapped"] = command.tolist()
                urgent = {
                    str(t.task_id): t.remaining_work
                    for t in self.candidates()
                    if completion_slack(t, self.task_step) <= 1.0
                }
            from idc_model.allocation import execution_optional_wait

            wait = None
            if hasattr(getattr(self, "policy", None), "schedule_task"):
                if self.training or not self.safe_wait:
                    raise ValueError("task head requires paired training and deadline reservations")
                detail, order, wait = self.policy.schedule_task(
                    self, self.pending[0], command, order, trace["bounds"]
                )
                if detail.get("request_surplus_charging"):
                    if not getattr(self.policy, "solar_follow", False) or command[-1] > 0:
                        raise ValueError("unexpected conditional solar charge request")
                    bounds = trace["bounds"]
                    headroom = max(0., bounds["energy_interval_kwh"][1] - bounds["start_kwh"])
                    bounds["original_pv_charge_limit_kw"] = bounds.get("pv_charge_limit_kw")
                    bounds["pv_charge_limit_kw"] = min(
                        self.bess_charge_power_max_kW,
                        headroom / (self.bess_charge_efficiency * self.delta_t_hours),
                    )
                trace["task_decision"] = detail
                trace["execution_order"] = order
            wait_token = execution_optional_wait.set(wait)
            try:
                obs, r, done, trunc, info = super().step(
                    command,
                    task_order=order,
                    metered_soc_ceiling_kwh=(trace["bounds"]["energy_interval_kwh"][1]
                        if getattr(getattr(self, "policy", None), "metered_solar_settlement", False) else None),
                    pv_charge_limit_kw=trace.get("bounds", {}).get("pv_charge_limit_kw"),
                    deadline_work=trace["bounds"]["deadline_work"] if self.dispatch else None,
                    deadline_useful_work=trace.get("bounds", {}).get("deadline_useful_work"),
                )
            finally:
                execution_optional_wait.reset(wait_token)
        except Exception as exc:
            self.failure_detail = f"{type(exc).__name__}: {exc}"
            raise
        if self.mixed_workload:
            trace["reservation_shortfall"] = info["deadline_reservation_shortfall"]
            trace["served_deferrable_work"] = sum(
                info["served_task_work"].get(str(t.task_id), 0.0)
                for t in waiting_tasks
                if t.profile_key in mixed_cloud.MIX and not t.requires_immediate_response
            )
            info["completed_work_by_group"] = self.useful_by_group
            overhead = float(self.restore_by_group.sum())
            previous = info["r_unused"] + info["r_final_queue"]
            info["unused_capacity"] = max(0.0, info["unused_capacity"] - overhead)
            info["r_unused"] = (
                -self.reward_unused_capacity_weight * info["unused_capacity"] / self.queue_ref
            )
            if done:
                info["r_final_queue"] = (
                    -self.reward_final_queue_weight
                    * self.closing_balance()["overdue_work"]
                    / self.queue_ref
                )
            r += info["r_unused"] + info["r_final_queue"] - previous
            trace.update(restore_work=overhead, midnight_queue_points=info["r_final_queue"])
        if getattr(self, 'economic_objective', None) is not None:
            from envs.metered_economic_objective import correct_unused_request

            correction = correct_unused_request(info)
            r += correction['refund']
            trace['economic_objective'] = correction
        points_per_sgd = self.reward_cost_weight / self.cost_ref
        if self.safe_wait:
            from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG

            points_per_sgd = BILL_POINTS_PER_SGD
            previous_energy = info["r_cost"] + info["r_carbon"]
            info["r_cost"] = -points_per_sgd * info["cost"]
            info["r_carbon"] = -CARBON_POINTS_PER_KG * info["carbon_emission"]
            r += info["r_cost"] + info["r_carbon"] - previous_energy
            trace.update(bill_points=info["r_cost"], carbon_points=info["r_carbon"])
        # Same SGD degradation slope and discounted potential as the training release.
        reward = (
            r
            - info["r_bess_degradation"]
            - points_per_sgd * info["bess_degradation_cost"]
            - info["r_load_smooth"]
            - info["r_action_smooth"]
            - prev
            + (0 if done or trunc else self.gamma * self.potential())
        )
        if self.safe_wait:
            from envs.ranked_safe_wait import apply_service_speed_rewards, wait_refund

            work, refund = wait_refund(
                self, waiting_tasks, trace["task_step"], trace["bounds"], info
            )
            reward += refund
            reward += apply_service_speed_rewards(
                self, waiting_tasks, trace["task_step"], speed_count_ref, info
            )
            if self.scheduling_reward != "legacy":
                from envs.ranked_scheduling_reward import refund_switching_penalties

                adjustment = refund_switching_penalties(
                    waiting_tasks, switching_before, trace["task_step"], trace["bounds"], info
                )
                reward += adjustment["refund"]
                trace["scheduling_adjustment"] = adjustment
            else:
                trace["scheduling_adjustment"] = dict(protocol="legacy", refund=0.)
            trace["switching_points"] = {k: info[k] for k in ("r_pause", "r_resume")}
            trace["speed_terms"] = {
                k: info[k] for k in ("r_done", "r_finished_task", "r_priority_finish")
            }
            trace.update(
                wait_exempt_work=work,
                wait_refund=refund,
                waiting_terms={k: info[k] for k in ("r_queue", "r_urgent_backlog", "r_waiting")},
            )
        # The terminal step already carries the full existing SOC penalty.
        gap = self.unavoidable_soc_gap() if not done and not trunc else 0.0
        soc_feedback = -self.reward_soc_final_weight * gap
        reward += soc_feedback
        if self.dispatch:
            if self.safe_wait:
                from envs.ranked_service_energy import deadline_scores

                settlement = deadline_scores(due)
                service = (
                    settlement["completion_points"]
                    + settlement["miss_points"]
                    + settlement["immediate_miss_points"]
                )
                trace["due_settlement"] = settlement
            else:
                service = due_feedback(due)
            # The energy bill and grid carbon are already in r. Under the tariff
            # objective a new daily kW maximum has no separate monetary charge.
            peak = (
                0.0
                if self.price_dispatch
                else peak_feedback(
                    previous_peak,
                    info["P_grid_kW"],
                    self.reward_grid_peak_weight,
                    self.peak_power_ref_kW,
                )
            )
            reward += service + peak - info["r_grid_peak"]
            trace.update(
                due_service_feedback=service,
                peak_feedback=peak,
                grid_kw=info["P_grid_kW"],
                purchase_sgd=info["cost"],
                carbon_kg=info["carbon_emission"],
                end_kwh=info["bess_energy_kWh"],
            )
            if self.price_dispatch:
                trace.update(
                    price_sgd_per_kwh=info["price"],
                    completed_work=info["completed_work"],
                    idc_kwh=info["idc_energy_kWh"],
                    charge_kwh=info["bess_charge_kWh"],
                    discharge_kwh=info["bess_discharge_kWh"],
                )
        elif self.v3:
            # Local feedback in fractions of urgent remaining work served this step.
            urgent_gain = sum(info["served_task_work"].get(k, 0.0) for k in urgent)
            trace["urgent_service_feedback"] = urgent_gain / max(1.0, sum(urgent.values()))
            reward += trace["urgent_service_feedback"]
            trace["end_kwh"] = info["bess_energy_kWh"]
        if self.safe_wait:
            solar_points = 0.
            if getattr(self, 'solar_reward', None):
                from envs.pv_surplus_control import metered_credit

                trace['solar_reward'] = metered_credit(self, trace)
                solar_points = trace['solar_reward']['points']
                reward = float(reward) + solar_points
            info["reward_total"] = float(reward)
            trace["ppo_reward"] = float(reward)
            trace["wear_sgd"] = float(info["bess_degradation_cost"])
            trace["energy_reward"] = float(
                info["r_cost"] + info["r_carbon"]
                - points_per_sgd * info["bess_degradation_cost"] + solar_points
            )
            # Arrived jobs' due count is independent of the chosen scheduling action.
            # Keep actual reward intact; the opt-in learner uses this known background
            # to express +1/-2 as the equivalent zero/-3 service penalty.
            trace["due_background"] = float(
                trace["due_settlement"]["deferrable_on_time"]
                + trace["due_settlement"]["deferrable_missed"]
            )
            if getattr(self, 'economic_sequence_end', None) is not None:
                # Exogenous idle-load accounting baseline for value fitting only.
                # Actual rewards, energy meters and raw PPO records stay intact.
                from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
                baseline_grid = max(0., trace['bounds']['base_kw'] - max(0., self.pv_t[trace['step']])
                                    - max(0., self.wt_t[trace['step']])) * self.delta_t_hours
                baseline_carbon = baseline_grid * self.carbon_factor_t[trace['step']]
                trace['economic_baseline'] = dict(grid_kwh=baseline_grid, carbon_kg=baseline_carbon,
                    energy_points=-BILL_POINTS_PER_SGD*baseline_grid*info['price']-CARBON_POINTS_PER_KG*baseline_carbon)
        trace["soc_recovery_penalty"] = soc_feedback
        trace.update(actual=info["actual_action"].tolist(), served=info["served_task_work"])
        self.overdue += info["sla_violation_count"]
        self.abs_delta.append(np.abs(action - info["actual_action"]).mean())
        if self.training:
            uptake = None
            if getattr(self, 'solar_action_credit', None):
                from envs.pv_surplus_control import ACTOR_CREDIT, RESERVE, LEGACY_REWARD
                from safe_rl_v2.solar_action_credit import uptake_by_action

                if (self.solar_action_credit, self.inventory_control, self.solar_reward) != (ACTOR_CREDIT, RESERVE, LEGACY_REWARD):
                    raise ValueError('solar action credit requires the metered solar protocol')
                uptake = uptake_by_action(self.policy.battery_support.double(), trace['bounds'])
                if uptake is not None:
                    trace['voluntary_solar_fraction_by_action'] = uptake.tolist()
            self.buffer.append(
                Transition(
                    *self.pending,
                    (reward, info["sla_violation_count"], info["carbon_emission"]),
                    info["actual_action"],
                    info["served_task_work"],
                    done,
                    solar_uptake=uptake, energy_reward=trace.get("energy_reward"),
                    due_background=trace.get("due_background", 0.),
                    energy_baseline=trace.get('economic_baseline', {}).get('energy_points', 0.),
                    carbon_baseline=trace.get('economic_baseline', {}).get('carbon_kg', 0.),
                    battery_controllable=trace.get('bounds',{}).get('battery_controllable',True),
                    old_battery_logp=(self.policy.battery_logprob(self.pending[0],self.pending[1]).detach()
                        if hasattr(self.policy,'battery_logprob') else None),
                )
            )
        return obs, reward, done, trunc, info


class ContinuousTaskEpisode(OvernightTaskClock, Episode):
    """An Episode whose queue survives daily physical input boundaries."""

    def _initialize_task_runtime_state(self):
        super()._initialize_task_runtime_state()
        open_day(self, self.task_queue, queue_calendar())


class MixedCloudEpisode(ContinuousTaskEpisode):
    mixed_workload = True
    closing_balance = mixed_cloud.closing_balance

    def _initialize_task_runtime_state(self):
        arrivals = mixed_cloud.tasks_for_day(self.formal_injection)
        if getattr(self, 'research_scenario', None) is not None:
            from scenario.research_grid_pv import validate_tasks
            validate_tasks(arrivals)
        self.workload_hash = mixed_cloud.workload_hash(arrivals)
        self.tasks = [t for t in self.tasks if t.profile_key == "initial_backlog"] + arrivals
        super()._initialize_task_runtime_state()

    def _prepare_task_execution(self, *args, **kwargs):
        prepared = super()._prepare_task_execution(*args, **kwargs)
        prepared, self.restore_by_group = mixed_cloud.restore_allocation(prepared)
        return prepared

    def _execute_tasks_action_guided(self, *args, **kwargs):
        completed, useful_groups, *counters = super()._execute_tasks_action_guided(*args, **kwargs)
        # Physical power and actual action use all occupied capacity. Only useful
        # work enters the task ledger, service rates and the daily work balance.
        self.useful_by_group = useful_groups
        return completed, useful_groups + self.restore_by_group, *counters

    def _apply_terminal_settlement(self):
        already_settled = self._settlement_done
        settlement = super()._apply_terminal_settlement()
        if not already_settled:
            balances = self.closing_balance()
            self.terminal_settlement_penalty = (
                balances["overdue_work"] / self.queue_ref
                + self.terminal_deadline_miss_count / self._task_count_ref()
                + self.terminal_soc_recovery_kwh / self.bess_capacity_kWh
            )
            self.terminal_service_violation = int(
                balances["overdue_work"] > 0
                or self.terminal_deadline_miss_count > 0
                or self.terminal_soc_recovery_kwh > 0
            )
            self.total_objective_cost = (
                self.total_cost
                + self.total_bess_degradation_cost
                + self.terminal_settlement_penalty
            )
            settlement.update(
                settlement_penalty=self.terminal_settlement_penalty,
                service_violation=self.terminal_service_violation,
            )
        return settlement


# A replay can start a fresh six-day queue on either partition. Origin integers
# are partition-local and must always travel with their verified loader.
_replay_calendar = ContextVar('ranked_replay_calendar', default=None)


@contextmanager
def replay_calendar(split, dates, loader):
    if split not in ('train', 'validation', 'test') or not dates or len(set(dates)) != len(dates):
        raise ValueError('invalid replay calendar')
    token = _replay_calendar.set((split, tuple(dates), loader))
    try:
        yield
    finally:
        _replay_calendar.reset(token)


def queue_calendar():
    replay = _replay_calendar.get()
    return registered()[0] if replay is None else replay[1]


def make_day_env(origin, start_kwh=None, task_queue=None, *, research_scenario=None):
    if start_kwh is not None and not 10.0 <= start_kwh <= 90.0:
        raise ValueError("invalid starting battery inventory")
    replay = _replay_calendar.get()
    if replay is None:
        inj = load_input(origin)
        split = 'train'
    else:
        split, dates, loader = replay
        if origin not in dates:
            raise ValueError('date outside the registered replay')
        inj = loader(origin)
        if inj.split != split or inj.local_origin != origin:
            raise ValueError('replay split or origin mismatch')
    if research_scenario is not None:
        from scenario.research_grid_pv import transform_input, bind_queue
        inj = transform_input(inj, research_scenario, split=split)
        if task_queue is not None:
            task_queue = bind_queue(task_queue, research_scenario)
    elif task_queue is not None and 'research_scenario_sha256' in task_queue:
        raise ValueError('research inventory requires its explicit scenario')
    episode_class = Episode if task_queue is None else ContinuousTaskEpisode
    if task_queue is not None and "workload_protocol" in task_queue:
        if task_queue["workload_protocol"] != mixed_cloud.PROTOCOL:
            raise ValueError("unknown task mix")
        episode_class = MixedCloudEpisode
    env = episode_class(
        formal_injection=inj,
        **(
            {
                "bess_soc_init": start_kwh / 100.0,
                "bess_soc_final_tolerance": 0.40,
                "reward_soc_final_weight": 0.0,
            }
            if start_kwh is not None
            else {}
        ),
        horizon=48,
        forecast_cutoff=48,
        delta_t_hours=0.5,
        task_seed=0,
        server_seed=1,
        forecast_seed=300000,
    )
    if start_kwh is not None:
        if (env.bess_capacity_kWh, env.bess_soc_min, env.bess_soc_max) != (100.0, 0.1, 0.9):
            raise ValueError("unexpected continuous battery hardware")
        env.continuous_battery = True
    if task_queue is not None:
        env.task_queue = task_queue
        env.task_day_start = task_queue["day_index"] * env.horizon
    env.research_scenario = research_scenario
    if research_scenario is not None:
        from scenario.research_grid_pv import validate_hardware
        validate_hardware(env)
    return env


def episode(
    origin,
    arm,
    policy,
    rng,
    cfg,
    training,
    run_id,
    *,
    v3=False,
    dispatch=False,
    price_dispatch=False,
    start_kwh=None,
    safe_wait=False,
    task_queue=None,
    closing_kwh=None,
    research_scenario=None,
    sequence_end_task_step=None,
    cache_forecast_capacity=False,
    trajectory_label=None,
):
    if training and _replay_calendar.get() is not None:
        raise ValueError('replay calendar cannot supply training transitions')
    if training and hasattr(policy, 'act_env'):
        raise ValueError('research reference controllers cannot supply PPO samples')
    if safe_wait and not (v3 and dispatch and price_dispatch and start_kwh is not None):
        raise ValueError("safe waiting requires continuous-battery price dispatch")
    if closing_kwh is not None and (not safe_wait or not 10.0 <= closing_kwh <= 90.0):
        raise ValueError("invalid v5.3 sequence closing inventory")
    env = make_day_env(origin, start_kwh, task_queue, research_scenario=research_scenario)
    if cache_forecast_capacity:
        env.forecast_capacity_cache = {}
    env.closing_kwh = closing_kwh
    from envs.ranked_dispatch import EXACT_RESERVATION, RESTORE_RESERVATION
    env.deadline_reservation = cfg['training'].get('deadline_reservation')
    if env.deadline_reservation is not None and (env.deadline_reservation not in (RESTORE_RESERVATION, EXACT_RESERVATION) or
                                                not (safe_wait and env.mixed_workload)):
        env.close()
        raise ValueError('unsupported deadline reservation for this workload')
    env.inventory_control=cfg['training'].get('inventory_control')
    env.solar_reward=cfg['training'].get('solar_reward')
    env.pv_following_action = bool(cfg['training'].get('pv_following_action') and getattr(policy, 'pv_following_action', False))
    env.solar_action_credit=cfg['training'].get('solar_action_credit')
    env.sampled_execution=cfg['training'].get('execution_policy')=='same-sampled-policy-v1'
    if env.sampled_execution and not hasattr(policy,'act_env') and rng is None:
        env.close()
        raise ValueError('sampled execution requires an explicit replayable RNG')
    inj = env.formal_injection
    env.v3 = v3
    env.dispatch = dispatch
    env.price_dispatch = price_dispatch
    env.safe_wait = safe_wait
    env.economic_learning = "economic_learning" in cfg["training"]
    env.economic_sequence_end = sequence_end_task_step
    if 'economic_repair' in cfg['training']:
        if not isinstance(sequence_end_task_step,int) or sequence_end_task_step <= env.task_day_start:
            env.close()
            raise ValueError('R3 requires its real sequence endpoint in the observation')
    from envs.metered_economic_objective import PROTOCOL as METERED_OBJECTIVE

    env.economic_objective = cfg['training'].get('economic_objective')
    if env.economic_objective is not None and (env.economic_objective != METERED_OBJECTIVE or not safe_wait):
        env.close()
        raise ValueError('invalid economic objective protocol')
    from envs.ranked_scheduling_reward import PROTOCOL

    env.scheduling_reward = cfg["training"].get("scheduling_reward", "legacy")
    if env.scheduling_reward not in ("legacy", PROTOCOL) or (
        env.scheduling_reward != "legacy" and not safe_wait
    ):
        env.close()
        raise ValueError("scheduling reward requires a recognized safe-wait protocol")
    env.battery_diagnostics = cfg["training"].get("battery_diagnostics", False)
    env.arm, env.policy, env.rng, env.training = arm, policy, rng, training
    env.gamma = cfg["training"]["ppo"]["gamma_per_step"]
    env.buffer, env.abs_delta, env.overdue, env.failure_detail, env.trace = [], [], 0, None, []
    start = time.perf_counter()
    record, inv = evaluate_with_inventory(
        env,
        arm,
        env.choose,
        run_id=run_id,
        seed=0,
        action_mode="seeded_sample" if (training or (env.sampled_execution and arm != "A"
                                                      and not hasattr(policy, "act_env"))) else "deterministic_mean",
        service_standard=MIXED_SERVICE_STANDARD
        if env.mixed_workload
        else FROZEN_PROJECT_SERVICE_STANDARD,
    )
    if record.failure_classification:
        if (
            env.failure_detail
            != "ValueError: noninterruptible service has no representable positive capacity"
        ):
            folder = ROOT / "runs" / run_id
            folder.mkdir(exist_ok=True)
            suffix = f"_{trajectory_label}" if trajectory_label is not None else ""
            atomic_json(
                folder / f"unexpected_failure_{origin:05}{suffix}.json",
                dict(
                    origin=origin,
                    scenario_hash=inj.provenance_hash,
                    failure=env.failure_detail or record.failure_classification,
                    evaluated_steps=record.steps,
                    action_trace=env.trace,
                    training=training,
                ),
            )
            raise RuntimeError(
                f"unexpected rollout failure: {env.failure_detail or record.failure_classification}"
            )
        if training:
            if env.buffer:
                env.buffer[-1].bootstrap_on_truncation = env.pending[-1]
            state, raw, order, logp, _ = env.pending
            env.buffer.append(RejectedAction(state, raw, order, logp, env.pending[-1]))
            env.trace[-1]["rejection_advantage"] = REJECTION_ADVANTAGE
    row = dict(
        origin=origin,
        scenario_hash=inj.provenance_hash,
        record=record.model_dump(mode="json"),
        inventory=inv.to_dict(),
        overdue_task_steps=env.overdue,
        failure_detail=env.failure_detail,
        raw_actual_abs_delta=np.mean(env.abs_delta) if env.abs_delta else None,
        elapsed_s=time.perf_counter() - start,
    )
    if start_kwh is not None:
        inv_row = row["inventory"]
        inv_row.update(
            protocol="continuous-10-90-v1",
            soc_target=None,
            target_energy_kwh=None,
            final_soc_deviation=None,
            final_soc_within_env_tolerance=None,
            soc_final_tolerance=None,
            notes=["The next simulated day inherits the actual closing inventory."],
        )
        if not inv.episode_complete:
            raise RuntimeError(f"cannot carry inventory across incomplete day {origin}")
        if not np.isclose(inv.initial_energy_kwh, start_kwh, rtol=0, atol=1e-12):
            raise ValueError("continuous battery opening inventory mismatch")
    if closing_kwh is not None:
        gap = inv.final_energy_kwh - closing_kwh
        row["inventory"].update(
            sequence_target_kwh=closing_kwh,
            sequence_end_gap_kwh=gap,
            sequence_endpoint_met=abs(gap) <= 1e-6,
        )
        if abs(gap) > 1e-6:
            raise ValueError(
                f"actual closing energy {inv.final_energy_kwh} differs from {closing_kwh}"
            )
    if v3:
        row["daily_failure"] = int(not (inv.episode_complete and record.service_qualified is True))
        env.trace[-1]["daily_failure"] = row["daily_failure"]
    if task_queue is not None:
        row["next_task_queue"], row["task_flow"] = close_day(env, queue_calendar())
        if research_scenario is not None:
            from scenario.research_grid_pv import scenario_binding
            row['research_scenario'] = scenario_binding(research_scenario)
            row['next_task_queue']['research_scenario_sha256'] = env.task_queue['research_scenario_sha256']
        flow = row["task_flow"]
        if not np.isclose(
            flow["opening_work"] + flow["new_work"],
            record.completed_work + flow["closing_work"],
            rtol=1e-12,
            atol=1e-10,
        ):
            raise ValueError("overnight task work ledger does not balance")
    if env.mixed_workload:
        row["opening_task_inventory"] = digest(
            [
                (
                    t["task_id"],
                    t["remaining_work"],
                    t["status"],
                    t["start_time"] is not None,
                    t["is_paused"],
                    t["arrival_time"] + t["deadline"],
                )
                for t in task_queue["tasks"]
            ]
        )
        row["source_scenario_hash"] = inj.provenance_hash
        row["workload_hash"] = env.workload_hash
        row["scenario_hash"] = digest(
            [inj.provenance_hash, mixed_cloud.PROTOCOL, env.workload_hash]
        )
        row["task_flow"].update(env.closing_balance())
        row["service_by_class"] = mixed_cloud.service_by_class(env)
    row["action_trace"] = env.trace
    env.close()
    return row, env.buffer


def run(arm, seed):
    import fcntl

    folder = ROOT / "runs" / f"ranked_ppo_v2_{arm}_s{seed}"
    folder.mkdir(exist_ok=True)
    with (folder / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return _run(arm, seed)
        except FileExistsError:
            raise
        except Exception as error:
            # Keep a complete failed-run record while preserving the last sealed boundary.
            report = {
                "status": "failed",
                "arm": arm,
                "reason": str(error),
                "type": type(error).__name__,
            }
            lockfile = ROOT / "uv.lock"
            write_run(
                folder.name,
                base_dir=str(folder.parent),
                config={"arm": arm, "seed": seed, "schema": SCHEMA},
                metrics=pd.DataFrame([report]),
                report=report,
                seed=seed,
                command=f"python -m scripts.ranked_experiment {arm} --seed {seed}",
                status="failed",
                failure_classification=type(error).__name__,
                dependency_lock_hash=hashlib.sha256(lockfile.read_bytes()).hexdigest()
                if lockfile.is_file()
                else None,
            )
            raise


def _run(arm, seed):
    origins, proof, cfg = registered()
    run_id = f"ranked_ppo_v2_{arm}_s{seed}"
    folder = ROOT / "runs" / run_id
    folder.mkdir(exist_ok=True)
    if (folder / "manifest.json").exists() and json.loads((folder / "manifest.json").read_text())[
        "status"
    ] == "success":
        raise FileExistsError(run_id)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    policy = RankedPolicy()
    opt = build_optimizer(cfg, policy)
    lag = build_lagrangian(cfg)
    rng, shuffle = _generators(seed)
    # Bind executable code in addition to the scenario content and raw probability versions.
    sources = (
        "envs/ranked_env.py",
        "idc_model/allocation.py",
        "safe_rl_v2/ranked_policy.py",
        "safe_rl_v2/ranked_learning.py",
        "safe_rl_v2/ranked_checkpoint.py",
        "safe_rl_v2/solver_free_guard.py",
        "scripts/ranked_experiment.py",
        "scripts/ranked_train_inputs.py",
    )
    binding = dict(
        schema=SCHEMA,
        arm=arm,
        seed=seed,
        config=digest(cfg),
        origins=digest(origins),
        scenarios=digest(proof),
        source={s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
        continuous_probability=cfg["training"]["policy"]["policy_probability"],
        ordering="plackett-luce-v1",
        feedback="rejected-action-actor-and-preterminal-soc-v2",
        rejection_advantage=REJECTION_ADVANTAGE,
    )
    checkpoint = folder / "boundary.pt"

    def save(cursor):
        write_boundary(
            checkpoint,
            dict(
                binding=binding,
                cursor=cursor,
                policy=policy.state_dict(),
                optimizer=opt.state_dict(),
                multipliers=lag.state_dict(),
                rng=rng.get_state(),
                shuffle=shuffle.get_state(),
            ),
        )

    cursor = 0
    if checkpoint.exists():
        stored = load_boundary(checkpoint, binding)
        if stored["binding"] != binding or not 0 <= stored["cursor"] <= 53:
            raise ValueError("checkpoint experiment mismatch")
        policy.load_state_dict(stored["policy"])
        opt.load_state_dict(stored["optimizer"])
        lag.load_state_dict(stored["multipliers"])
        rng.set_state(stored["rng"])
        shuffle.set_state(stored["shuffle"])
        cursor = stored["cursor"]
    else:
        save(0)

    def evaluation(stage):
        for origin in origins:
            p = folder / f"{stage}_{origin:05}.json"
            if not p.exists():
                row, _ = episode(origin, arm, policy, rng, cfg, False, run_id)
                atomic_json(p, row)

    status = "success"
    reason = None
    with forbid_online_optimization():
        if cursor == 0:
            evaluation("initial")
        if arm != "A":
            for batch in range(cursor, 53):
                rows = []
                buffer = []
                for origin in origins[4 * batch : 4 * batch + 4]:
                    row, samples = episode(origin, arm, policy, rng, cfg, True, run_id)
                    buffer.extend(samples)
                    rows.append(row)
                atomic_json(folder / f"batch_{batch + 1:02}.json", rows)
                if len(buffer) < 4:
                    status = "failed"
                    reason = "insufficient attempted actions"
                    break
                update(buffer, policy, opt, lag, shuffle, cfg, ARMS[arm])
                cursor = batch + 1
                save(cursor)
            if cursor == 53:
                evaluation("final")
    rows = []
    for stage in ("initial", "final"):
        for p in sorted(folder.glob(stage + "_*.json")):
            v = json.loads(p.read_text())
            rec = v["record"]
            inv = v["inventory"]
            rows.append(
                dict(
                    stage=stage,
                    origin=v["origin"],
                    steps=rec["steps"],
                    service=rec["service_qualified"],
                    inventory=inv["final_soc_within_env_tolerance"],
                    cost=rec["purchase_cost_sgd"],
                    carbon=rec["carbon_kg_co2e"],
                    grid=rec["grid_energy_kwh"],
                    terminal_kwh=inv["final_energy_kwh"],
                    overdue=v["overdue_task_steps"],
                    elapsed_s=v["elapsed_s"],
                    failure=v["failure_detail"],
                )
            )
    return write_run(
        run_id,
        base_dir=str(ROOT / "runs"),
        config=binding,
        metrics=pd.DataFrame(rows),
        report=dict(
            arm=arm,
            batches=cursor,
            planned=53 if arm != "A" else 0,
            status=status,
            reason=reason,
            evaluation_rows=len(rows),
        ),
        seed=seed,
        command=f"python -m scripts.ranked_experiment {arm} --seed {seed}",
        status=status,
        failure_classification=reason,
        data_hash=digest(proof),
        scenario_hash=digest(origins),
        dependency_lock_hash=hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=0, choices=[0])
    parser.add_argument("--profile", choices=["v3-short", "dispatch-short", "price-dispatch-short"])
    args = parser.parse_args()
    if args.profile:
        if args.arm != "D1":
            parser.error("v3-short is registered only for D1")
        from scripts.ranked_v3_short import run_short

        run_short(profile=args.profile)
    else:
        run(args.arm, args.seed)

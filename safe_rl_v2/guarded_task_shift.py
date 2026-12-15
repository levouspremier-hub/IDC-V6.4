"""Small task-service updates to an immutable solar-backlog controller."""

import numpy as np
import torch

from envs.idc_price_env import visible_window_slice
from envs.pv_surplus_control import PRICE_REFERENCE
from safe_rl_v2.task_timing_value import EPS, TaskTimingPolicy, future_cost

SCHEMA = "pv60-guarded-task-shift-v1"


class GuardedTaskShift(TaskTimingPolicy):
    def __init__(self):
        super().__init__(solar_backlog=True)
        # Keep prior surplus priority, additional jobs, include cheaper grid bookings.
        self.register_buffer("shift_setting", torch.tensor([1, 0, 0], dtype=torch.int64))

    @staticmethod
    def extra_waits(env, command, bounds, excluded, quota, cheap_grid):
        t = env.current_step
        _, end = visible_window_slice(t, env.forecast_cutoff, env.horizon)
        end = min(end, t + 5)
        if end <= t + 1:
            return []
        room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
        charge = min(
            max(0.0, -command[-1]) * env.bess_charge_power_max_kW,
            room / (env.delta_t_hours * env.bess_charge_efficiency),
        )
        discharge = max(0.0, command[-1]) * env.bess_discharge_power_max_kW
        night = cheap_grid == 4
        if cheap_grid >= 2:
            # Only enable the update when storage is idle and has little usable energy.
            available = (env.bess_soc - env.bess_soc_min) * env.bess_capacity_kWh
            per_slot = (
                env.delta_t_hours * env.bess_discharge_power_max_kW / env.bess_discharge_efficiency
            )
            budget = 0.0 if night else (cheap_grid - 1) * per_slot
            if abs(command[-1]) > EPS or available > budget + EPS:
                return []
        pv = env.pv_t[t]
        if night:
            if pv > EPS or env.price_t[t] < PRICE_REFERENCE:
                return []
            end = min(end, t + 3)
        floor = bounds["base_kw"]
        if pv + discharge > floor + charge + EPS:
            return []
        ceiling = env._idc_power_kw(
            env.base_load + command[:-1] * env.max_task_load_per_server, env.T_amb[t]
        )
        price = env.price_t[t]
        prices = env.price_forecast_t[t + 1 : end]
        carbon = env.carbon_forecast_t[t + 1 : end]
        sun = env.pv_forecast_t[t + 1 : end]
        free = (
            future_cost(
                np.ones_like(prices),
                sun,
                ceiling,
                room,
                env.delta_t_hours,
                env.bess_charge_efficiency,
                env.bess_charge_power_max_kW,
            )
            == 0
        )
        cheaper = cheap_grid and price >= PRICE_REFERENCE and floor > pv + discharge + EPS
        useful = free | (cheaper & (prices <= price - 0.02) & (carbon <= env.carbon_factor_t[t]))
        if not useful.any():
            return []
        hard = set(bounds["required_ids"]) | set(bounds["deadline_work"]) | set(excluded)
        ranked = []
        for task in env.candidates():
            key = str(task.task_id)
            if (
                key in hard
                or task.requires_immediate_response
                or (not task.interruptible and task.start_time is not None)
            ):
                continue
            if bounds["reserved_future_work"].get(key, 0.0) + 1e-9 < task.remaining_work:
                continue
            if night:
                stop = t + task.latest_finish_time - env.task_step
                _, issued = visible_window_slice(t, env.forecast_cutoff, env.horizon)
                if (
                    stop > issued
                    or np.any(env.pv_forecast_t[t + 1 : stop] > floor)
                    or (task.profile_key == "model_training" and task.start_time is not None)
                ):
                    continue
            slots = min(len(useful), max(0, task.latest_finish_time - env.task_step - 1))
            booked = np.asarray(bounds["task_slot_bookings"].get(key, [])[:slots], dtype=float)
            count = len(booked)
            quantity = min(task.remaining_work, task.workload / task.duration)
            if booked[useful[:count]].sum() + EPS < quantity or quantity <= EPS:
                continue
            advantage = np.where(free[:count], max(price, 0.01), price - prices[:count])
            gain = float(booked @ (advantage * useful[:count])) / max(task.remaining_work, EPS)
            ranked.append((gain * quantity, key))
        return [k for _, k in sorted(ranked, key=lambda p: (-p[0], p[1]))[:quota]]

    def schedule_task(self, env, state, command, order, bounds):
        # Apply the fork after composing both parts of the task decision.
        fork = self.fork
        self.fork = None
        try:
            old, _, _ = super().schedule_task(env, state, command, order, bounds)
        finally:
            self.fork = fork
        priority, quota, cheaper = self.shift_setting.tolist()
        action, ids = old["action"], list(old["ids"])
        extra = []
        if action == "advance" and not priority:
            action = "normal"
        if quota and old["kind"] != "surplus":
            extra = self.extra_waits(env, command, bounds, ids, quota, cheaper)
            if extra:
                ids.extend(extra)
                action = "wait"
        if fork is not None and env.task_step == fork[0]:
            if ids != fork[1] or not ids:
                raise ValueError("guarded fork differs from selected jobs")
            action = fork[2]
        rank = {key: i for i, key in enumerate(ids)}
        if action == "advance":
            hard = set(bounds["required_ids"]) | set(bounds["deadline_work"])
            order = sorted(order, key=lambda k: -1 if k in hard else rank.get(k, len(rank)))
        detail = dict(old, action=action, ids=ids, extra_ids=extra, previous_action=old["action"])
        return detail, order, frozenset(ids) if action == "wait" else None

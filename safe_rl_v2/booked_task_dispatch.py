"""Task-only choices using arrived jobs, current supply and issued opportunities."""

import numpy as np
import torch

from envs.idc_price_env import visible_window_slice
from envs.pv_surplus_control import PRICE_REFERENCE
from envs.ranked_group_power import grid_funds_base
from safe_rl_v2.green_dispatch_policy import grid_context
from safe_rl_v2.solar_allocation import current_service
from safe_rl_v2.task_energy_dispatch import MeteredTaskEnergyDispatch
from safe_rl_v2.task_timing_value import future_cost
from safe_rl_v2.v6_joint_ppo import compute_law

SCHEMA = "pv60-booked-task-dispatch-v1"


class BookedTaskDispatch(MeteredTaskEnergyDispatch):
    def __init__(self):
        super().__init__()
        self.register_buffer("booked_setting", torch.zeros(2, dtype=torch.int64))
        self.skip_booked_step = None

    def placement(self, env, t):
        setting = int(self.booked_setting[0])
        if setting <= 3:
            return bool(setting), setting >= 2, setting >= 3
        # Cheaper placement in a spilling slot can merely convert site savings to spill.
        current_grid = grid_funds_base(env, t)
        if not current_grid:
            return False, False, False
        high = env.price_t[t] >= PRICE_REFERENCE
        if setting == 4:
            return True, False, high
        if setting == 5:
            return True, False, True
        if setting == 6:
            return True, high, True
        if setting == 7:
            return True, True, True
        raise ValueError("unknown group selection")

    def decision(self, state):
        logits, values, scores, native, flexible, regime = super().decision(state)
        mode = int(self.booked_setting[1])
        if mode not in (5, 6, 7, 8, 9) or not flexible:
            return logits, values, scores, native, flexible, regime
        price, _, green, _ = grid_context(state)
        slot = round(48 * (1 - float(state.obs[522])))
        forecast = state.obs[136:520].reshape(8, 48)[:, slot + 1 :]
        jobs = state.tasks
        offset = torch.arange(1, forecast.shape[1] + 1, device=jobs.device)
        eligible = (
            (jobs[:, 9] < 0.5) & (jobs[:, 8] * 48 >= 1) & ~((jobs[:, 3] < 0.5) & (jobs[:, 5] > 0.5))
        )
        before_due = (offset[None, :] < (jobs[:, 1:2] * 48).round()) & eligible[:, None]
        # PV60 uses a frozen 100 kWh store, 90 kWh ceiling and 20 kW converter.
        intake = min(20.0, max(0.0, (0.9 - float(state.obs[520])) * 100 / (0.5 * 0.95)))
        site = 14.0 + 3.0 * min(2.0, float(jobs[:, 0].expm1().sum()) / 80.0)
        spill_risk = green > site + intake
        forecast_price = forecast[0] * 4.5
        forecast_pv = forecast[3] * 350.9073696124661
        better = (forecast_pv > site) | ((forecast_price > 0) & (forecast_price < price - 0.02))
        gate = None
        if spill_risk or (mode == 7 and green > site):
            gate = 2
        elif (
            mode in (6, 7, 9)
            and green < site
            and price >= PRICE_REFERENCE
            and (before_due & (forecast_pv > site if mode == 9 else better)).any()
        ):
            gate = 0
        if gate is not None:
            # Same conditional storage law and rank distribution for each compute choice.
            target = torch.full_like(native, 0.01)
            target[gate] = 0.98
            native = torch.lerp(
                logits[:3].softmax(0), target, 0.35 if mode in (8, 9) else 0.80
            ).log()
            logits = torch.cat((compute_law(native, True), logits[3:]))
        return logits, values, scores, native, flexible, regime

    def rank_optional(self, mode, env, order, wait, bounds):
        t = env.current_step
        _, stop = visible_window_slice(t, env.forecast_cutoff, env.horizon)
        floor = bounds["base_kw"]
        green = env.pv_t[t] + env.wt_t[t]
        surplus = green > floor
        high = env.price_t[t] >= PRICE_REFERENCE and green < floor
        hard = set(bounds["required_ids"]) | set(bounds["deadline_work"])
        ranks, extra = {}, []
        for job in env.candidates():
            key = str(job.task_id)
            rate = min(job.remaining_work, job.workload / job.duration)
            priority = 0.0
            if job.profile_key == "model_training" and job.start_time is not None:
                # Keep already-running work contiguous to avoid a paid restore.
                if mode in (10, 12, 14) and job.status == "running":
                    priority = 2.0
            if surplus and mode in (11, 12, 13, 14) and key not in hard:
                # Use available compute first on ready quanta which can really run together.
                priority += (1.0 if job.parallelizable else 0.0) + rate / (1.0 + rate)
            if (
                high
                and mode in (13, 14, 15)
                and key not in hard
                and job.profile_key == "batch_inference"
                and job.start_time is None
                and t + 1 < stop
                and job.latest_finish_time - env.task_step >= 2
                and bounds["reserved_future_work"].get(key, 0.0) >= job.remaining_work
                and (
                    env.pv_forecast_t[t + 1] > floor
                    or env.price_forecast_t[t + 1] < env.price_t[t] - 0.04
                )
            ):
                extra.append(key)
            ranks[key] = priority
        return (
            sorted(order, key=lambda k: (k not in hard, -ranks[k] if k not in hard else 0.0)),
            frozenset(set(wait or ()) | set(extra)) if extra else wait,
            extra,
        )

    def metered_wait(self, mode, env, command, order, wait, bounds):
        """Only postpone service that the actual group plan would otherwise buy now."""
        t = env.current_step
        _, stop = visible_window_slice(t, env.forecast_cutoff, env.horizon)
        price = env.price_t[t]
        floor = bounds["base_kw"]
        storage = max(0.0, command[-1]) * env.bess_discharge_power_max_kW
        if price < PRICE_REFERENCE or stop <= t + 1 or env.pv_t[t] + env.wt_t[t] + storage >= floor:
            return None
        future = env.price_forecast_t[t + 1 : stop]
        sun = env.pv_forecast_t[t + 1 : stop]
        ceiling = env._idc_power_kw(
            env.base_load + command[:-1] * env.max_task_load_per_server, env.T_amb[t]
        )
        room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
        costs = future_cost(
            future,
            sun,
            ceiling,
            room,
            env.delta_t_hours,
            env.bess_charge_efficiency,
            env.bess_charge_power_max_kW,
        )
        target = (costs == 0.0) if mode in (16, 18) else ((costs == 0.0) | (costs < price - 0.06))
        hard = set(bounds["required_ids"]) | set(bounds["deadline_work"]) | set(wait or ())
        candidates = []
        for job in env.candidates():
            key = str(job.task_id)
            if (
                key in hard
                or job.requires_immediate_response
                or (job.start_time is not None and not job.interruptible)
                or (
                    job.profile_key == "model_training"
                    and job.start_time is not None
                    and not job.is_paused
                )
            ):
                continue
            if mode in (18, 19) and not job.is_paused:
                continue
            if bounds["reserved_future_work"].get(key, 0.0) < job.remaining_work:
                continue
            n = min(len(costs), max(0, job.latest_finish_time - env.task_step - 1))
            booked = np.asarray(bounds["task_slot_bookings"].get(key, ())[:n])
            quantity = min(job.remaining_work, job.workload / job.duration)
            useful = booked * target[: len(booked)]
            if useful.sum() + 1e-9 < quantity:
                continue
            advantage = (useful * (price - costs[: len(booked)])).sum() / max(1.0, booked.sum())
            candidates.append((advantage * quantity, key))
        for _, key in sorted(candidates, reverse=True):
            later = frozenset(set(wait or ()) | {key})
            a = current_service(env, command, bounds, order, wait, key, False)
            b = current_service(env, command, bounds, order, later, key, False)
            if a and b and min(a[k] - b[k] for k in ("site", "job", "work")) > 1e-6:
                return key, later
        return None

    def schedule_task(self, env, state, command, order, bounds):
        detail, order, wait = super().schedule_task(env, state, command, order, bounds)
        mode = int(self.booked_setting[1])
        if mode >= 16 and not detail.get("allocation") and env.task_step != self.skip_booked_step:
            selected = self.metered_wait(mode, env, command, order, wait, bounds)
            if selected:
                key, later = selected
                return dict(detail, metered_wait_id=key), order, later
        if (
            10 <= mode <= 15
            and not detail.get("allocation")
            and env.task_step != self.skip_booked_step
        ):
            ranked, later, extra = self.rank_optional(mode, env, order, wait, bounds)
            if ranked != list(order) or extra:
                return dict(detail, ranked_optional=True, booked_wait_ids=extra), ranked, later
        if (
            mode not in (1, 2, 3, 4)
            or detail.get("allocation")
            or env.task_step == self.skip_booked_step
        ):
            return detail, order, wait
        t = env.current_step
        _, stop = visible_window_slice(t, env.forecast_cutoff, env.horizon)
        floor = bounds["base_kw"]
        if env.pv_t[t] + max(0.0, env.wt_t[t]) >= floor or stop <= t + 1:
            return detail, order, wait
        price = env.price_t[t]
        prices = env.price_forecast_t[t + 1 : stop]
        sun = env.pv_forecast_t[t + 1 : stop]
        cheaper = (price >= PRICE_REFERENCE) & (prices <= price - 0.02)
        greener = sun > floor
        desirable = (cheaper | greener) if mode == 1 else (greener | (price >= PRICE_REFERENCE))
        if mode >= 3:
            # Preserve current solar service. Limit new waits to short, restart-free jobs.
            desirable = greener if mode == 3 else greener | cheaper
        excluded = set(bounds["required_ids"]) | set(bounds["deadline_work"]) | set(wait or ())
        extra = []
        for task in env.candidates():
            key = str(task.task_id)
            if mode >= 3 and task.profile_key != "data_processing":
                continue
            if key in excluded or task.requires_immediate_response:
                continue
            if task.start_time is not None and (
                not task.interruptible or task.profile_key == "model_training"
            ):
                continue
            if bounds["reserved_future_work"].get(key, 0.0) < task.remaining_work:
                continue
            slots = min(len(desirable), task.latest_finish_time - env.task_step - 1)
            if slots <= 0:
                continue
            booked = np.asarray(bounds["task_slot_bookings"].get(key, ())[:slots])
            quantity = min(task.remaining_work, task.workload / task.duration)
            if booked[desirable[: len(booked)]].sum() >= quantity:
                extra.append(key)
        if not extra:
            return detail, order, wait
        return dict(detail, booked_wait_ids=extra), order, frozenset(set(wait or ()) | set(extra))

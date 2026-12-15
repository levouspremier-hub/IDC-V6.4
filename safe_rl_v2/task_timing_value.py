"""Task service within a fixed compute command, using issued within-day marginal costs."""

import numpy as np
import torch

from envs.idc_price_env import visible_window_slice
from envs.pv_surplus_control import PRICE_REFERENCE
from safe_rl_v2.compute_only_dispatch import ComputeOnlyPolicy

EPS = 1e-6
SCHEMA = "pv60-task-timing-window-value-v1"
SOLAR_SCHEMA = "pv60-task-timing-solar-backlog-v1"


def future_cost(price, solar, ceiling, room, dt, efficiency, charge_kw):
    """Estimate spill after site consumption and charging available storage headroom."""
    costs = []
    for tariff, pv in zip(price, solar, strict=True):
        spare = max(float(pv) - ceiling, 0.0)
        charge = min(charge_kw, spare, room / (dt * efficiency))
        room = max(0.0, room - dt * efficiency * charge)
        # Marginal task energy is free only after the estimated charge is covered.
        costs.append(0.0 if spare > charge + EPS else float(tariff))
    return np.asarray(costs)


def alternative_cost(costs, remaining, rate):
    """Price of the marginal service quantum when the job can use its cheapest future slots."""
    # With fractional final service, weight the boundary of the sorted service curve.
    if not len(costs):
        return None
    if remaining > len(costs) * rate + EPS:
        return None
    slots = np.sort(costs)
    lots = np.clip(remaining - np.arange(len(slots)) * rate, 0, rate)
    marginal = np.minimum(lots, np.maximum(0, np.cumsum(lots) - max(0, remaining - rate)))
    return float(slots @ marginal / marginal.sum())


class TaskTimingPolicy(ComputeOnlyPolicy):
    task_slot_bookings = True

    def __init__(self, *, solar_backlog=False):
        super().__init__()
        self.register_buffer(
            "timing_setting", torch.zeros(3 if solar_backlog else 2, dtype=torch.float64)
        )
        self.requires_grad_(False)
        self.fork = None

    def schedule_task(self, env, state, command, order, bounds):
        t = env.current_step
        _, end = visible_window_slice(t, env.forecast_cutoff, env.horizon)
        pv, price = float(env.pv_t[t]), float(env.price_t[t])
        ceiling = env._idc_power_kw(
            env.base_load + command[:-1] * env.max_task_load_per_server, env.T_amb[t]
        )
        battery = command[-1] * (
            env.bess_discharge_power_max_kW if command[-1] > 0 else env.bess_charge_power_max_kW
        )
        room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
        dt, efficiency = env.delta_t_hours, env.bess_charge_efficiency
        near_full = room <= dt * efficiency * env.bess_charge_power_max_kW + EPS
        surplus = near_full and pv > ceiling + max(0.0, -battery) + EPS
        grid = bounds["base_kw"] > pv + max(0.0, battery) + EPS
        kind = "surplus" if surplus else "price" if grid and price >= PRICE_REFERENCE else "grid"
        limit, threshold, *solar = self.timing_setting.tolist()
        quota = int(solar[0]) if solar else 0
        shoulder = (
            quota > 0
            and not grid
            and not surplus
            and not near_full
            and battery < -EPS
            and pv > bounds["base_kw"] + EPS
            and pv <= ceiling - battery + EPS
        )
        if shoulder:
            kind = "solar_charge"
        choices = []
        if limit and (grid or surplus or shoulder):
            prices = env.price_forecast_t[t + 1 : end]
            sun = env.pv_forecast_t[t + 1 : end]
            costs = future_cost(
                prices,
                sun,
                ceiling,
                room,
                dt,
                efficiency,
                env.bess_charge_power_max_kW,
            )
            hard = set(bounds["required_ids"]) | set(bounds["deadline_work"])
            for task in env.candidates():
                key = str(task.task_id)
                if (
                    key in hard
                    or task.requires_immediate_response
                    or (not task.interruptible and task.start_time is not None)
                ):
                    continue
                remaining = task.remaining_work
                if bounds["reserved_future_work"].get(key, 0.0) + 1e-9 < remaining:
                    continue
                until = task.latest_finish_time - env.task_step - 1
                rate = task.workload / task.duration
                if not task.interruptible:
                    # Respect the duration of a contiguous run when estimating future cost.
                    n = int(np.ceil(remaining / rate - 1e-12))
                    ahead = costs[: max(0, until)]
                    if n <= 0 or len(ahead) < n:
                        continue
                    weights = np.minimum(rate, remaining - rate * np.arange(n))
                    alt = float(np.min(np.correlate(ahead, weights / weights.sum(), mode="valid")))
                else:
                    alt = alternative_cost(costs[: max(0, until)], remaining, rate)
                if alt is None:
                    continue
                gain = alt if surplus else price - alt
                # At ordinary prices, build backlog only for forecast free solar service.
                if gain <= threshold or (kind in ("grid", "solar_charge") and alt > EPS):
                    continue
                quantity = min(remaining, rate)
                choices.append((gain * quantity, key, alt <= EPS))
        choices.sort(key=lambda v: (-v[0], v[1]))
        selected = [] if shoulder else [key for _, key, _ in choices[: int(limit)]]
        if quota and (grid or shoulder):
            for _, key, forecast_free in choices:
                if len(selected) >= quota:
                    break
                if forecast_free and key not in selected:
                    selected.append(key)
        action = ("advance" if surplus else "wait") if selected else "normal"
        if self.fork is not None and self.fork[0] == env.task_step:
            if self.fork[1] != selected or not selected:
                raise ValueError("task fork did not reproduce the selection")
            action = self.fork[2]
        detail = dict(kind=kind, action=action, ids=selected, room_kwh=room)
        if action == "advance":
            rank = {key: i for i, key in enumerate(selected)}
            hard = set(bounds["deadline_work"]) | set(bounds["required_ids"])
            order = sorted(order, key=lambda k: -1 if k in hard else rank.get(k, len(rank)))
        return detail, order, frozenset(selected) if action == "wait" else None

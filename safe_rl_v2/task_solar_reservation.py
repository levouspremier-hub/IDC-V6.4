"""Finite, issued-forecast solar energy shared among flexible jobs in one decision."""

import numpy as np

from envs.pv_surplus_control import PRICE_REFERENCE
from envs.ranked_safe_wait import future_group_capacity


class SolarReservations:
    def __init__(self, env, bounds, excess_kwh):
        self.energy = np.maximum(0.0, np.asarray(excess_kwh, dtype=float))
        self.bookings = bounds["task_slot_bookings"]
        self.cap = self.single = np.zeros(len(self.energy))
        if not self.energy.any():
            return
        groups = future_group_capacity(env, env.current_step + 1 + len(self.energy))
        occupied = np.zeros(len(groups))
        for booked in self.bookings.values():
            n = min(len(groups), len(booked))
            occupied[:n] += booked[:n]
        self.cap = np.maximum(0.0, groups.sum(1) - occupied)
        # For a job confined to a single group, this much room exists in at least one
        # group even without knowing its identity. The executor still enforces placement.
        self.single = np.maximum(self.cap / groups.shape[1], groups.max(1) - occupied)

    def offer(self, key, task, step, quantity, kwh_per_work):
        plan = []
        if not task.interruptible or kwh_per_work <= 1e-12:
            return plan
        ledger = self.bookings.get(key, ())
        end = min(len(self.energy), len(self.cap), max(0, task.latest_finish_time - step - 1))
        rate = task.workload / task.duration
        for j in np.flatnonzero(self.energy[:end] > 1e-9):
            own = ledger[j] if j < len(ledger) else 0.0
            extra = self.cap[j] if task.parallelizable else min(self.single[j], self.cap[j])
            take = min(quantity, rate, own + extra, self.energy[j] / kwh_per_work)
            if take > 0.0:
                plan.append((j, take, own))
                quantity -= take
            if quantity <= 1e-9:
                break
        return plan

    def consume(self, plan, deferred, kwh_per_work, displaced_charge):
        for j, work, own in plan:
            used = min(work, deferred)
            self.energy[j] = max(0.0, self.energy[j] - used * kwh_per_work)
            extra = max(0.0, used - own)
            self.cap[j] = max(0.0, self.cap[j] - extra)
            self.single[j] = max(0.0, self.single[j] - extra)
            deferred -= used
        # Spending less on charging now creates room for later forecast spill.
        for j in np.flatnonzero(self.energy > 1e-9):
            take = min(self.energy[j], displaced_charge)
            self.energy[j] -= take
            displaced_charge -= take
            if displaced_charge <= 1e-9:
                break


def task_solar_budget(env, win, demand, excess):
    """Offer prospective PV to arrived jobs after reserving stock for dearer net demand."""
    dt = env.delta_t_hours
    net = demand - win["pv"] - win["wind"]
    price = win["price"]
    if net[0] <= 0 or not np.any(net[1:] < 0):
        return excess
    eta_c, eta_d = env.bess_charge_efficiency, env.bess_discharge_efficiency
    wear = env.bess_degradation_cost_per_kWh
    acquire = (price[0] + wear) / eta_c
    discharge = (price - wear) * eta_d > acquire
    cheaper = (price + wear) / eta_c < acquire
    minimum = env.bess_soc_min * env.bess_capacity_kWh
    usable = env.bess_soc_max * env.bess_capacity_kWh - minimum
    target = env.bess_soc_target * env.bess_capacity_kWh - minimum
    terminal = env.task_step + len(net) == env.economic_sequence_end
    required = target if terminal or (PRICE_REFERENCE - wear) * eta_d > acquire else 0.0
    solar = np.maximum(-net, 0.0) * dt
    free = np.minimum(solar, env.bess_charge_power_max_kW * dt) * eta_c
    headroom = np.clip(env.access_limit_kw - net, 0.0, env.bess_charge_power_max_kW) * dt * eta_c
    load = np.minimum(np.maximum(net, 0.0), env.bess_discharge_power_max_kW) * dt / eta_d
    after = np.zeros(len(net))
    for j in range(len(net) - 1, 0, -1):
        after[j] = required
        if discharge[j] and load[j] > 0:
            required += load[j]
        else:
            required -= headroom[j] if cheaper[j] else free[j]
        required = np.clip(required, 0.0, usable)
    # Do not credit today's optional discharge as still available in the forecast.
    energy = max(0.0, env.bess_energy_kWh - minimum - load[0])
    out = np.zeros(len(net) - 1)
    for j in range(1, len(net)):
        if solar[j] > 0:
            take = min(free[j], max(0.0, after[j] - energy))
            out[j - 1] = max(0.0, solar[j] - take / eta_c)
            energy += take
        elif discharge[j]:
            energy = max(0.0, energy - load[j])
        if cheaper[j]:
            grid_room = max(0.0, headroom[j] - free[j])
            energy += min(grid_room, max(0.0, after[j] - energy))
    return out

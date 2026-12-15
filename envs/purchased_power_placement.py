"""Reassign already chosen task quanta while keeping solar and storage flows fixed."""

from fractions import Fraction
from math import fsum

import numpy as np

from envs.pv_surplus_control import settle_metered_solar


def pack_rows(env, jobs, capacity, temp):
    """Return an exact per-job matrix; only parallel jobs may be bisected."""
    physical = env._group_capacity_per_step()
    used = np.zeros(len(physical))
    room = list(map(Fraction, capacity))
    matrix = np.zeros((len(jobs), len(physical)))
    for index in sorted(range(len(jobs)), key=lambda i: (-jobs[i][1], jobs[i][0])):
        _, quantity, parallel, efficiency = jobs[index]
        chunks = [quantity] if quantity > 0 else []
        placed = matrix[index]
        while chunks:
            size = chunks.pop()
            amount = Fraction(size)
            ids = [i for i, left in enumerate(room) if not placed[i] and left >= amount]
            if not ids:
                if not parallel or np.count_nonzero(placed) + len(chunks) + 2 > len(room):
                    return None
                half = size / 2
                if not half or 2 * Fraction(half) != amount:
                    return None
                chunks.extend((half, half))
                continue
            trial = np.tile(used, (len(ids), 1))
            trial[np.arange(len(ids)), ids] += size
            watts = env.model.calc_pue_and_total_power(
                env.base_load + trial / physical, np.full(len(ids), temp)
            )[0]
            dest = ids[int(watts.argmin())]
            placed[dest] = size
            used[dest] += size
            room[dest] -= amount
        if fsum(placed * efficiency) != quantity * efficiency:
            return None
    exact = [Fraction(c) - rest for c, rest in zip(capacity, room, strict=True)]
    return matrix, used, exact


def issue_limits(env, used, exact, budget, max_power, temp):
    physical = env._group_capacity_per_step() * env.max_task_load_per_server
    gate = (used / physical).astype(np.float32)

    def decode():
        return (
            gate.astype(float)
            * env.max_task_load_per_server
            * env.model.C_server
            * env.delta_t_hours
        )

    limits = decode()
    under = np.array([Fraction(c) < need for c, need in zip(limits, exact, strict=True)])
    gate[under] = np.nextafter(gate[under], np.float32(1))
    limits = decode()
    if (
        np.any(gate > 1)
        or limits.sum() > budget
        or any(Fraction(c) < need for c, need in zip(limits, exact, strict=True))
        or env._idc_power_kw(
            env.base_load + gate.astype(float) * env.max_task_load_per_server, temp
        )
        > max_power
    ):
        return None
    return gate, limits


def purchase_placement(env, allocation, tasks, capacity, command, bounds, receipt):
    """Return the executable allocation and its admitted group capacities."""
    physical = env._group_capacity_per_step()
    temp = env.T_amb[env.current_step]
    pv, wind = env.pv_t[env.current_step], env.wt_t[env.current_step]
    if env.price_t[env.current_step] < 0 or not allocation.matrix:
        return allocation, capacity
    lo, hi = env.bess_soc_min * env.bess_capacity_kWh, env.bess_soc_max * env.bess_capacity_kWh
    dt, start = env.delta_t_hours, bounds["start_kwh"]
    discharge = min(
        max(0.0, command[-1]) * env.bess_discharge_power_max_kW,
        (start - lo) * env.bess_discharge_efficiency / dt,
    )
    charge = min(
        max(0.0, -command[-1]) * env.bess_charge_power_max_kW,
        (hi - start) / (dt * env.bess_charge_efficiency),
        max(0.0, bounds["supply_kw"] - bounds["base_kw"]),
    )
    ceiling = bounds["energy_interval_kwh"][1]
    power_budget = bounds["supply_kw"] + discharge - charge

    def flows(site):
        return settle_metered_solar(env, site, pv, wind, charge, min(discharge, site), ceiling)

    old_kw = env._idc_power_kw(env.base_load + np.sum(allocation.matrix, axis=0) / physical, temp)
    old_flows = flows(old_kw)
    floor = pv + wind + old_flows[1] + 1e-8 / dt
    if old_kw <= floor:
        return allocation, capacity
    best_kw, best, limits = old_kw, allocation, capacity
    jobs = [
        (
            str(t.task_id),
            fsum(row),
            t.parallelizable,
            0.9 if t.profile_key == "model_training" and t.is_paused else 1.0,
        )
        for t, row in zip(tasks, allocation.matrix, strict=True)
    ]
    for reissue, room in [(False, capacity), (True, physical * env.max_task_load_per_server)]:
        trial = pack_rows(env, jobs, room, temp)
        if trial is None:
            continue
        matrix, used, exact = trial
        kw = env._idc_power_kw(env.base_load + used / physical, temp)
        if not floor <= kw < best_kw - 1e-9 / dt or flows(kw) != old_flows:
            continue
        gate = None
        if reissue:
            issued = issue_limits(env, used, exact, capacity.sum(), power_budget, temp)
            if issued is None:
                continue
            gate, room = issued
        best_kw, best, limits = kw, allocation.model_copy(update={"matrix": matrix.tolist()}), room
        receipt.update(
            mode="reissued" if reissue else "within",
            group_gate=None if gate is None else gate.tolist(),
            saved_kwh=(old_kw - kw) * dt,
        )
    return best, limits

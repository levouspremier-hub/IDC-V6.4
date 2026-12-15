"""One bounded group swap at fixed per-job service and fixed battery command."""

from fractions import Fraction

import numpy as np


def grid_funds_base(env, step):
    return env.pv_t[step] + env.wt_t[step] < env._idc_power_kw(env.base_load, env.T_amb[step])


def efficient_placement(env, allocation, capacity, step):
    # At a negative price reducing purchases could increase the actual bill.
    if not allocation.matrix or env.price_t[step] < 0:
        return allocation
    matrix = np.asarray(allocation.matrix, dtype=np.float64)
    work = matrix.sum(axis=0)
    left, right = np.triu_indices(len(work), k=1)
    feasible = (
        (work[left] != work[right])
        & (work[left] <= capacity[right])
        & (work[right] <= capacity[left])
    )
    left, right = left[feasible], right[feasible]
    if not len(left):
        return allocation
    # Row zero represents the currently certified placement.
    candidates = np.tile(work, (len(left) + 1, 1))
    rows = np.arange(1, len(left) + 1)
    candidates[rows, left], candidates[rows, right] = work[right], work[left]
    loads = env.base_load + candidates / env._group_capacity_per_step()
    power = env.model.calc_pue_and_total_power(loads, np.full(len(loads), env.T_amb[step]))[0]
    best = int(np.argmin(power))
    if best == 0:
        return allocation
    a, b = left[best - 1], right[best - 1]
    # A rounded column sum can hide a positive binary64 tail. Certify only the
    # moved columns exactly before replacing the previously validated assignment.
    for source, target in ((a, b), (b, a)):
        if sum(map(Fraction, matrix[:, source])) > Fraction(capacity[target]):
            return allocation
    moved = matrix.copy()
    moved[:, [a, b]] = matrix[:, [b, a]]
    return type(allocation)(
        task_ids=allocation.task_ids, group_ids=allocation.group_ids, matrix=moved.tolist()
    )


def compact_placement(env, allocation, capacity, step):
    """Pack existing indivisible service chunks by incremental facility power."""
    if not allocation.matrix or env.price_t[step] < 0:
        return allocation
    original = np.asarray(allocation.matrix, dtype=np.float64)
    rows, columns = np.nonzero(original)
    if not len(rows):
        return allocation
    capacity = np.asarray(capacity, dtype=float)
    physical = env._group_capacity_per_step()
    remaining = list(map(Fraction, capacity))
    packed = np.zeros_like(original)
    work = np.zeros_like(capacity)
    temp = env.T_amb[step]

    def watts(quantities):
        loads = env.base_load + quantities / physical
        return env.model.calc_pue_and_total_power(loads, np.full(len(loads), temp))[0]

    for index in np.argsort(-original[rows, columns], kind="stable"):
        row, col = rows[index], columns[index]
        amount = original[row, col]
        exact = Fraction(amount)
        feasible = np.array(
            [j for j, room in enumerate(remaining) if room >= exact and packed[row, j] == 0],
            dtype=int,
        )
        if not len(feasible):
            return allocation
        options = np.tile(work, (len(feasible), 1))
        options[np.arange(len(feasible)), feasible] += amount
        dest = feasible[np.argmin(watts(options))]
        work[dest] += amount
        packed[row, dest] = amount
        remaining[dest] -= exact
    old, new = watts(np.stack((original.sum(axis=0), packed.sum(axis=0))))
    if new >= old:
        return allocation
    return type(allocation)(
        task_ids=allocation.task_ids, group_ids=allocation.group_ids, matrix=packed.tolist()
    )


def economical_reserve(env, work, capacity, step):
    """Reassign whole reserved group bundles without splitting a due job."""
    if env.price_t[step] < 0 or not np.any(work):
        return work
    occupied = np.zeros_like(work)
    physical = env._group_capacity_per_step()
    temp = env.T_amb[step]
    for index in np.argsort(-work, kind="stable"):
        amount = work[index]
        if amount <= 0:
            break
        choices = np.flatnonzero((occupied == 0) & (capacity >= amount))
        # Rounded sums in the original reservation may sit one ULP above a group limit.
        if not len(choices):
            return work
        options = np.tile(occupied, (len(choices), 1))
        options[np.arange(len(choices)), choices] = amount
        power = env.model.calc_pue_and_total_power(
            env.base_load + options / physical, np.full(len(choices), temp)
        )[0]
        occupied[choices[np.argmin(power)]] = amount
    loads = env.base_load + np.stack((work, occupied)) / physical
    old, new = env.model.calc_pue_and_total_power(loads, np.array([temp, temp]))[0]
    return occupied if new < old else work


def concentrate_optional(env, groups, reserve, caps, budget, step):
    """Keep guaranteed service and distribute at most the sampled optional compute budget."""
    if env.price_t[step] < 0:
        return groups
    free = caps * (1.0 - reserve)
    quantity = float((caps * (groups - reserve)).sum())
    if quantity <= 0 or quantity >= free.sum() - 1e-9:
        return groups
    base = env.base_load + reserve * env.max_task_load_per_server
    proposals = np.tile(base, (len(caps), 1))
    idx = np.arange(len(caps))
    proposals[idx, idx] = np.broadcast_to(env.base_load + env.max_task_load_per_server, caps.shape)
    temp = env.T_amb[step]
    watts = env.model.calc_pue_and_total_power(proposals, np.full(len(caps), temp))[0]
    floor = env.model.calc_pue_and_total_power(base.reshape(1, -1), np.array([temp]))[0][0]
    price = np.divide(watts - floor, free, out=np.full_like(caps, np.inf), where=free > 0)
    order = np.argsort(price, kind="stable")
    add = np.minimum(
        free[order], np.maximum(quantity - np.r_[0.0, np.cumsum(free[order])[:-1]], 0.0)
    )
    target = reserve.copy()
    target[order] += add / caps[order]
    target = np.minimum(target, 1.0)
    encoded = target.astype(np.float32)
    high = encoded.astype(float) > target
    encoded[high] = np.nextafter(encoded[high], np.float32(0))
    encoded = encoded.astype(float)
    if np.any(encoded < reserve) or np.dot(encoded - reserve, caps) > quantity + 1e-9:
        return groups
    loads = env.base_load + np.stack((groups, encoded)) * env.max_task_load_per_server
    old, new = env.model.calc_pue_and_total_power(loads, np.array([temp, temp]))[0] / 1000
    return encoded if new <= min(old, budget) else groups

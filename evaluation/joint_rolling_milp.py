"""Causal workload–storage MILP. Only the first planned slot enters the shared executor."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from envs.pv_surplus_control import FOLLOW_COMMAND, PRICE_REFERENCE
from envs.ranked_dispatch import dispatch_command
from evaluation.research_dispatch import causal_window
from safe_rl_v2.solar_inventory import confirmed_solar_window
from safe_rl_v2.v64_joint import JointController

SOLVER = dict(time_limit=2.0, mip_rel_gap=1e-4, threads=1)


class LinearModel:
    def __init__(self):
        self.cost, self.lo, self.hi, self.integer = [], [], [], []
        self.row, self.col, self.val, self.lower, self.upper = [], [], [], [], []

    def variables(self, size, *, cost=0.0, low=0.0, high=np.inf, integer=False):
        first = len(self.cost)
        for dest, value in (
            (self.cost, cost),
            (self.lo, low),
            (self.hi, high),
            (self.integer, integer),
        ):
            dest.extend(np.broadcast_to(value, (size,)).tolist())
        return np.arange(first, first + size)

    def constrain(self, terms, low, high):
        for j, coefficient in terms:
            self.row.append(len(self.lower))
            self.col.append(j)
            self.val.append(coefficient)
        self.lower.append(low)
        self.upper.append(high)

    def solve(self):
        matrix = coo_matrix(
            (self.val, (self.row, self.col)), shape=(len(self.lower), len(self.cost))
        ).tocsc()
        with warnings.catch_warnings():
            # SciPy forwards the native HiGHS thread limit.
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*")
            return milp(
                self.cost,
                integrality=self.integer,
                bounds=Bounds(self.lo, self.hi),
                constraints=LinearConstraint(matrix, self.lower, self.upper),
                options=SOLVER,
            )


def expected_new_work(arrivals):
    """Nominal service for future cohorts; current unfinished jobs are modeled individually."""
    new = np.asarray(arrivals, dtype=float).copy()
    new[0] = 0.0
    out = np.zeros_like(new)
    for share, duration in ((0.4, 1), (0.2, 1), (0.25, 3), (0.15, 6)):
        for lag in range(min(duration, len(out))):
            out[lag:] += (share / duration) * new[: len(out) - lag]
    return out


def solve_slot(env, win, tasks, first_bounds):
    model = LinearModel()
    price, temp = win["price"], win["temperature"]
    green = win["pv"] + win["wind"]
    h, dt = len(price), env.delta_t_hours
    cap = env.bess_capacity_kWh
    eta_c, eta_d = env.bess_charge_efficiency, env.bess_discharge_efficiency
    cmax, dmax = env.bess_charge_power_max_kW, env.bess_discharge_power_max_kW
    wear = env.bess_degradation_cost_per_kWh
    e0 = env.bess_energy_kWh
    grid = model.variables(h, cost=dt * price, high=env.access_limit_kw)
    charge = model.variables(h, cost=dt * wear, high=cmax)
    discharge = model.variables(h, cost=dt * wear, high=dmax)
    spill = model.variables(h, cost=dt * PRICE_REFERENCE, high=green)
    mode = model.variables(h, high=1, integer=True)
    energy = model.variables(h, low=cap * env.bess_soc_min, high=cap * env.bess_soc_max)
    model.lo[energy[0]], model.hi[energy[0]] = first_bounds["energy_interval_kwh"]
    closing = env.task_step + h == env.economic_sequence_end
    if closing:
        model.constrain([(energy[-1], 1.0)], cap * env.bess_soc_target, cap * env.bess_soc_target)
    else:
        model.cost[energy[-1]] = -eta_d * PRICE_REFERENCE

    caps = env._group_capacity_per_step() * env.max_task_load_per_server
    temps = np.asarray(temp)

    def site(load):
        loads = np.full((h, env.model.N), load)
        return env.model.calc_pue_and_total_power(loads, temps)[0] / 1000.0

    base = site(env.base_load)
    slope = (site(env.base_load + env.max_task_load_per_server) - base) / caps.sum()
    expected = expected_new_work(win["arrival"])
    occupancy = [[] for _ in range(h)]
    current = {}
    for key, job in tasks.items():
        due = job.latest_finish_time - env.task_step
        slots = min(h, due)
        if slots < 1:
            raise ValueError("overdue task in active queue")
        rate = min(job.workload / job.duration, caps.sum() if job.parallelizable else caps.max())
        remaining = job.remaining_work
        chunk = min(remaining, rate)
        factor = np.ones(slots)
        if job.profile_key == "model_training" and job.is_paused:
            factor[0] = 0.9
        # One-slot noninterruptible jobs choose an indivisible start.
        binary = not job.interruptible and remaining <= rate + 1e-12
        scale = chunk if binary else 1.0
        x = model.variables(slots, high=1.0 if binary else chunk, integer=binary)
        if job.requires_immediate_response or (
            not job.interruptible and job.start_time is not None
        ):
            model.lo[x[0]] = model.hi[x[0]]
        if due <= h:
            required = remaining
        else:
            required = max(0.0, remaining - (due - h) * rate)
            # Unfinished work has a fixed replacement-energy value at midnight.
            for j, efficiency in zip(x, factor, strict=True):
                model.cost[j] = -PRICE_REFERENCE * dt * np.mean(slope) * scale * efficiency
        model.constrain(
            [(j, scale * eff) for j, eff in zip(x, factor, strict=True)], required, remaining
        )
        for t, j in enumerate(x):
            occupancy[t].append((j, scale))
        current[key] = (x[0], scale)
    for t in range(h):
        model.constrain(occupancy[t], 0.0, caps.sum() - expected[t])
        terms = [(grid[t], 1.0), (charge[t], -1.0), (discharge[t], 1.0), (spill[t], -1.0)]
        balance = base[t] + slope[t] * expected[t] - green[t]
        model.constrain(terms + [(j, -slope[t] * v) for j, v in occupancy[t]], balance, balance)
        terms = [(energy[t], 1.0), (charge[t], -dt * eta_c), (discharge[t], dt / eta_d)]
        if t:
            terms.append((energy[t - 1], -1.0))
        model.constrain(terms, 0.0 if t else e0, 0.0 if t else e0)
        model.constrain([(charge[t], 1.0), (mode[t], -cmax)], -np.inf, 0.0)
        model.constrain([(discharge[t], 1.0), (mode[t], dmax)], -np.inf, dmax)
    ans = model.solve()
    if ans.x is None:
        return {}, None, int(ans.status)
    return (
        {k: float(ans.x[j] * scale) for k, (j, scale) in current.items()},
        float(ans.x[energy[0]]),
        int(ans.status),
    )


class RollingMILP(JointController):
    mode = "rolling"

    def __init__(self):
        self.statuses = []

    def act_env(self, env, state):
        win = confirmed_solar_window(env, causal_window(env, 48), 60.0)
        tasks = {str(t.task_id): t for t in env.candidates()}
        priority = sorted(tasks, key=lambda k: (tasks[k].latest_finish_time, -tasks[k].priority, k))
        order = tuple(state.ids.index(k) for k in priority)
        raw = np.r_[np.ones(env.model.N), 0.0]
        _, _, bounds = dispatch_command(env, raw, priority)
        self.service, end, status = solve_slot(env, win, tasks, bounds)
        self.statuses.append(status)
        if end is None:
            # A forecast infeasibility never cancels real jobs. Serve feasible EDF work
            # and charge from actual surplus. Report every intervention by solver status.
            self.service = {k: t.remaining_work for k, t in tasks.items()}
            raw[-1] = FOLLOW_COMMAND
        else:
            lo, hi = bounds["energy_interval_kwh"]
            neutral = np.clip(env.bess_energy_kWh, lo, hi)
            room = hi - neutral if end >= neutral else neutral - lo
            value = float(np.clip((neutral - end) / room, -1.0, 1.0)) if room > 1e-10 else 0.0
            raw[-1] = np.nextafter(value, 0.0) if value == FOLLOW_COMMAND else value
        return (
            raw,
            order,
            dict(status=status, horizon=len(win["price"]), issued_end=win["issued_window_end"]),
        )

    def schedule_task(self, env, state, command, order, bounds):
        self.command, self.bounds, self.receipt = command.copy(), bounds, {}
        jobs = {str(t.task_id): t for t in env.candidates()}
        rows = []

        def choose(key, amounts, groups):
            i = int(np.argmin(np.abs(np.asarray(amounts) - self.service[key])))
            job = jobs[key]
            rows.append(
                dict(
                    id=key,
                    requested=amounts[i],
                    restore=job.profile_key == "model_training" and job.is_paused,
                )
            )
            return i

        env.choose_metered_service = choose
        return (
            dict(schema="rolling-milp-v1", decisions=rows, placement=self.receipt),
            order,
            frozenset(bounds["deferred_start_ids"]),
        )

"""PV60 direct per-job requests. Storage and server placement are frozen comparators."""

from math import ceil

import numpy as np
import torch
from torch import nn

from evaluation.research_dispatch import ResearchReference, causal_window
from safe_rl_v2.task_timing_value import future_cost

SCHEMA = "pv60-direct-task-service-v1"
FEATURES = 23


class ServiceActor(nn.Module):
    """Shared job encoder with queue, supply, future bookings and current residual capacity."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURES, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh()
        )
        self.policy = nn.Linear(32, 3)
        self.value = nn.Linear(32, 1)
        self.action_value = nn.Linear(32, 3)
        nn.init.orthogonal_(self.policy.weight, gain=0.02)
        nn.init.zeros_(self.policy.bias)

    def forward(self, features):
        h = self.encoder(features)
        return self.policy(h), self.value(h).squeeze(-1), self.action_value(h)


def latest_start(task, step, bookings):
    """Latest booked prefix that can be skipped while retaining enough useful service."""
    rate = task.workload / task.duration
    ideal = max(0, task.latest_finish_time - step - ceil(task.remaining_work / rate))
    if task.start_time is not None and not task.interruptible:
        return 0
    if bookings is None:
        return 0
    left = task.remaining_work
    for i in reversed(range(len(bookings))):
        left -= bookings[i]
        if left <= 1e-12:
            return min(i + 1, ideal)
    return 0


def rolling_targets(tasks, step, floors, costs, future_groups, current_capacity):
    """Visible-horizon aggregate relaxation. Execution rechecks indivisibility and restoration."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    periods = min(len(costs), 1 + len(future_groups))
    caps = [current_capacity, *[sum(g) for g in future_groups[: periods - 1]]]
    indices, assignments, prices, limits = [], [], [], []
    required = []
    for j, t in enumerate(tasks):
        rate = t.workload / t.duration
        slots = max(0, t.latest_finish_time - step)
        # Beyond the forecast we promise no cheap energy. Only work that cannot
        # fit after this horizon has to be placed in its visible prefix.
        required.append(
            max(floors.get(str(t.task_id), 0), t.remaining_work - max(0, slots - periods) * rate)
        )
        for k in range(min(periods, slots)):
            indices.append(j)
            assignments.append(k)
            prices.append(costs[k])
            limits.append(
                (floors.get(str(t.task_id), 0.0) if k == 0 else 0.0, min(rate, t.remaining_work))
            )
    if not prices:
        return {}
    nj, nv = len(tasks), len(prices)
    matrix = coo_matrix(
        (
            np.r_[-np.ones(nv), np.ones(nv), np.ones(nv)],
            (
                np.r_[indices, nj + np.array(indices), 2 * nj + np.array(assignments)],
                np.tile(np.arange(nv), 3),
            ),
        ),
        shape=(2 * nj + periods, nv),
    ).tocsr()
    result = linprog(
        prices,
        A_ub=matrix,
        b_ub=np.r_[-np.array(required), [t.remaining_work for t in tasks], caps],
        A_eq=None,
        bounds=limits,
        method="highs",
    )
    if result.status == 2:
        # The aggregate reference may be infeasible at the forecast boundary.
        # Serve earliest deadlines and disclose fallback; physical floors still apply.
        return None
    if not result.success:
        raise RuntimeError(result.message)
    return {
        str(tasks[j].task_id): float(result.x[i])
        for i, (j, k) in enumerate(zip(indices, assignments, strict=True))
        if k == 0
    }


class ServiceController:
    task_slot_bookings = True
    precise_terminal_meter = True
    metered_solar_settlement = True

    def __init__(self, donor, actor, mode, noise, *, sample=False, flip=None, battery_tape=None):
        self.donor, self.actor, self.mode, self.noise = donor, actor, mode, noise
        self.sample, self.flip, self.battery_tape = sample, flip, battery_tape
        self.pv_following_action = getattr(donor, "pv_following_action", False)
        self.reference = ResearchReference("task_rule")

    def act_env(self, env, state):
        # The donor's native draw, including its conditional compute draw, is
        # identical for every arm on an identical state and slot.
        gen = torch.Generator().manual_seed(self.noise * 100000 + env.task_step)
        native, order, _, _ = self.donor.act(state, gen, rank=True, deterministic=False)
        raw = native.numpy().copy()
        donor_gate = float(raw[0])
        if self.mode == "strong":
            reference, order, _ = self.reference.act_env(env, state)
            raw[:-1] = reference[:-1]
        elif self.mode != "r6":
            raw[:-1] = 1.0
        if self.battery_tape is not None:
            raw[-1] = self.battery_tape[env.task_step]
        return raw, tuple(order), dict(donor_gate=donor_gate, raw_battery=float(raw[-1]))

    def schedule_task(self, env, state, command, order, bounds):
        detail = dict(schema=SCHEMA, mode=self.mode, decisions=[])
        if self.mode == "r6":
            return detail, order, None
        tasks = env.candidates()
        ids = {str(t.task_id): t for t in tasks}
        bookings = bounds["task_slot_bookings"]
        waits = frozenset(bounds["deferred_start_ids"])
        slack = {k: latest_start(t, env.task_step, bookings.get(k)) for k, t in ids.items()}
        if self.mode != "strong":
            order = sorted(ids, key=lambda k: (slack[k], k))
            if self.mode == "edf":
                order = sorted(ids, key=lambda k: (ids[k].latest_finish_time, k))
        window = causal_window(env, horizon=48)
        now = env.current_step
        base = bounds["base_kw"]
        green = window["pv"] + window["wind"]
        room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
        costs = future_cost(
            window["price"],
            green,
            base,
            room,
            env.delta_t_hours,
            env.bess_charge_efficiency,
            env.bess_charge_power_max_kW,
        )
        total = sum(t.remaining_work for t in tasks)
        floors = bounds["deadline_work"]
        targets = {}
        if self.mode == "rolling":
            from envs.ranked_safe_wait import future_group_capacity

            capacity = env._group_capacity_per_step() * env.max_task_load_per_server
            future = future_group_capacity(env, now + len(costs))
            targets = rolling_targets(
                tasks,
                env.task_step,
                floors,
                costs,
                future,
                max(sum(floors.values()), float(capacity @ command[:-1])),
            )
            detail["rolling_fallback"] = targets is None
        rows = detail["decisions"]
        price = window["price"][0]

        def choose(key, amounts):
            task = ids[key]
            ledger = bookings.get(key, ())
            due = task.latest_finish_time - env.task_step
            ahead = min(len(ledger), len(costs) - 1)
            booked = np.array(ledger[:ahead])
            booked_cost = costs[1 : ahead + 1][booked > 0]
            restore = task.profile_key == "model_training" and task.is_paused
            rate = task.workload / task.duration
            raw = [
                np.log1p(task.remaining_work) / 5,
                due / 48,
                slack[key] / 48,
                min(task.duration, 48) / 48,
                float(task.interruptible),
                float(task.parallelizable),
                float(restore),
                float(task.start_time is not None),
                np.log1p(total) / 7,
                len(tasks) / 32,
                sum(floors.values()) / 40,
                price,
                costs[0],
                green[0] / 60,
                env.bess_soc,
                room / env.bess_capacity_kWh,
                min(booked_cost, default=costs[0]),
                max(booked_cost, default=costs[0]),
                np.mean(booked_cost) if booked_cost.size else costs[0],
                sum(ledger) / max(task.remaining_work, 1e-12),
                amounts[0] / rate,
                (amounts[-1] - amounts[0]) / rate,
                now / 48,
            ]
            row = dict(
                id=key,
                step=env.task_step,
                floor=amounts[0],
                options=list(amounts),
                slack=slack[key],
                latest_start=env.task_step + slack[key],
                restore=restore,
                booked=list(ledger),
                due=task.latest_finish_time,
            )
            idx, lp = 0, 0.0
            if len(amounts) > 1:
                if self.mode == "actor":
                    with torch.no_grad():
                        features = torch.tensor(raw, dtype=torch.float32)
                        logits, val, _ = self.actor(features)
                        support = option_indices(len(amounts))
                        loglaw = logits[support].log_softmax(0)
                        gen = torch.Generator().manual_seed(
                            (self.noise * 1000003 + env.task_step * 10000019 + int(key) * 97)
                            % (2**63 - 1)
                        )
                        idx = (
                            int(torch.multinomial(loglaw.exp(), 1, generator=gen))
                            if self.sample
                            else int(loglaw.argmax())
                        )
                        if self.flip is not None and self.flip[:2] == (env.task_step, key):
                            idx = self.flip[2]
                        lp = float(loglaw[idx])
                        row.update(
                            features=features.tolist(), value=float(val), law=loglaw.tolist()
                        )
                elif self.mode == "rolling" and targets is not None:
                    idx = min(
                        range(len(amounts)), key=lambda i: abs(amounts[i] - targets.get(key, 0.0))
                    )
                else:
                    idx = len(amounts) - 1
            row.update(a_raw=idx, logp=lp, requested=amounts[idx])
            rows.append(row)
            return idx

        env.choose_optional_service = choose
        return detail, order, waits


def option_indices(n):
    return {1: [0], 2: [0, 2], 3: [0, 1, 2]}[n]

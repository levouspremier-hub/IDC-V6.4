"""Choose a visible job for discretionary service inside the frozen compute envelope."""

import torch
from torch import nn

from envs.pv_surplus_control import PRICE_REFERENCE
from safe_rl_v2.compute_only_dispatch import ComputeOnlyPolicy

PROTOCOL = "pv60-fixed-gate-task-service-v2"
CLASSES = ("must", "price", "surplus")
EPS = 1e-6


def candidates(state, bounds, *, pv, price, battery_kw, room, charge_per_slot, site_ceiling):
    """Inputs are present meters, current reservations, and the issued remainder of this day."""
    slot = round(48 * (1 - float(state.obs[522])))
    forecasts = state.obs[136:520].reshape(8, 48)[:, slot + 1 :]
    floor = bounds["base_kw"]
    expensive = price >= PRICE_REFERENCE and floor - pv - max(0.0, battery_kw) > EPS
    # An AC charge command can absorb part of the present surplus. Require
    # residual power even at the frozen gate's upper site-load bound.
    full_sun = pv > site_ceiling + max(0.0, -battery_kw) + EPS and room <= charge_per_slot + EPS
    options = {k: [] for k in CLASSES}
    for key, job in zip(state.ids, state.tasks, strict=True):
        if job[9] > 0.5:  # Online work is already mandatory for the whole slot.
            continue
        remaining = float(job[0].double().expm1())
        deadline = round(float(job[1]) * 48)
        slack = float(job[8]) * 48
        required = bounds["deadline_useful_work"].get(key, 0.0)
        ongoing = bool(job[3] < 0.5 and job[5] > 0.5)
        future = forecasts[:, : max(0, deadline - 1)]
        better = (future[0] * 4.5 < price - 0.01) | (future[3] * 350.9073696124661 > site_ceiling)
        booked = bounds["reserved_future_work"].get(key, 0.0)
        # Binary32 observations may round log remaining work. Verify full booking
        # against the executor's original quantity supplied alongside this observation.
        can_wait = booked + 1e-9 >= bounds["visible_remaining"][key] and slack >= 1.0 - EPS
        ledger = bounds["task_slot_bookings"].get(key, [])
        rate = bounds["visible_rates"][key]
        better_booked = sum(
            w for w, favorable in zip(ledger, better.tolist(), strict=False) if favorable
        )
        if required > EPS or ongoing or deadline <= 1 or slack < 1.0 - EPS:
            kind = "must"
        elif full_sun and can_wait:
            kind = "surplus"
        elif (
            expensive
            and can_wait
            and better_booked + EPS >= min(bounds["visible_remaining"][key], rate)
        ):
            kind = "price"
        else:
            continue
        features = [
            1.0,
            min(slack / 24, 1.0),
            min(deadline / 48, 1.0),
            min(1.0, rate / 12),
            float(job[7]),
            min(1.0, max(0.0, room / 80)),
            min(1.0, better_booked / max(remaining, EPS)),
            max(-1.0, min(1.0, (pv - site_ceiling) / 20)),
        ]
        options[kind].append(
            dict(
                id=key,
                kind=kind,
                x=features,
                required=required,
                booked=booked,
                better_booked=better_booked,
                deadline=deadline,
                slack=slack,
            )
        )
    return options


class TaskOpportunityPolicy(ComputeOnlyPolicy):
    task_slot_bookings = True

    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.task_weight = nn.Parameter(torch.zeros(3, 8, dtype=torch.float64))
        self.register_buffer("supported", torch.zeros(3, dtype=torch.bool))
        self.collect = False
        self.intervention = None

    def schedule_task(self, env, state, command, order, bounds):
        t = env.current_step
        ceiling = env._idc_power_kw(
            env.base_load + command[:-1] * env.max_task_load_per_server, env.T_amb[t]
        )
        power = float(command[-1]) * (
            env.bess_discharge_power_max_kW if command[-1] > 0 else env.bess_charge_power_max_kW
        )
        room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
        physical = dict(
            bounds,
            visible_remaining={str(j.task_id): j.remaining_work for j in env.candidates()},
            visible_rates={str(j.task_id): j.workload / j.duration for j in env.candidates()},
        )
        choices = candidates(
            state,
            physical,
            pv=float(env.pv_t[t]),
            price=float(env.price_t[t]),
            battery_kw=power,
            room=room,
            charge_per_slot=env.delta_t_hours
            * env.bess_charge_power_max_kW
            * env.bess_charge_efficiency,
            site_ceiling=ceiling,
        )
        options = choices["surplus"] + choices["price"]
        action = "normal"
        target = None
        if self.collect:
            all_rows = options or choices["must"]
            if all_rows:
                target = all_rows[env.task_step % len(all_rows)]
        else:
            eligible = [j for j in options if self.supported[CLASSES.index(j["kind"])]]
            if eligible:
                scores = [
                    float(
                        self.task_weight[CLASSES.index(j["kind"])]
                        @ self.task_weight.new_tensor(j["x"])
                    )
                    for j in eligible
                ]
                index = max(range(len(scores)), key=lambda i: abs(scores[i]))
                target = eligible[index]
                if abs(scores[index]) >= 0.4:
                    action = "advance" if scores[index] > 0 else "wait"
        if self.intervention is not None and env.task_step == self.intervention[0]:
            _, key, action = self.intervention
            target = next(j for group in choices.values() for j in group if j["id"] == key)
        detail = dict(
            target=target,
            action=action,
            must_ids=[j["id"] for j in choices["must"]],
            price_jobs=len(choices["price"]),
            surplus_jobs=len(choices["surplus"]),
            site_ceiling_kw=float(ceiling),
            battery_room_kwh=float(room),
        )
        wait = None
        if target:
            key = target["id"]
            if action == "wait":
                wait = key
            elif action == "advance" and target["kind"] != "must":
                # Preserve the complete hard-priority prefix, including all continuity holds.
                hard = set(bounds["deadline_work"]) | set(bounds["required_ids"])
                order = sorted(order, key=lambda k: 0 if k in hard else 1 if k == key else 2)
        return detail, order, wait

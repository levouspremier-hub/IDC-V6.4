"""Fresh gates, battery commands and job grades for the PV60 plant."""

import numpy as np
import torch
from torch import nn

from envs.purchased_power_placement import purchase_placement
from envs.pv_surplus_control import FOLLOW_COMMAND, PRICE_REFERENCE
from envs.ranked_group_power import grid_funds_base
from evaluation.research_dispatch import causal_window, demand_estimate
from safe_rl_v2.direct_task_service import option_indices
from safe_rl_v2.solar_inventory import confirmed_solar_window

SCHEMA = "v64-fresh-joint-paired-ppo-v1"
GATES = (0.0, 0.5, 1.0)
STORAGE = (-1.0, -0.5, 0.0, 0.5, 1.0, FOLLOW_COMMAND)
HEADS = ("gate", "battery", "task")
COMMON = 23


class JointActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleDict()
        for name, size, outputs, neutral in (
            ("gate", COMMON, 3, 1),
            ("battery", COMMON + 1, 6, 5),
            ("task", COMMON + 10, 3, 1),
        ):
            net = nn.Sequential(nn.Linear(size, 32), nn.Tanh(), nn.Linear(32, outputs))
            nn.init.orthogonal_(net[-1].weight, gain=0.015)
            # Weak, state-independent preference, with 80% uniform exploration.
            prior = torch.full((outputs,), 0.8 / outputs)
            prior[neutral] += 0.2
            with torch.no_grad():
                net[-1].bias.copy_(prior.log())
            self.heads[name] = net

    def law(self, name, x, ids):
        return self.heads[name](torch.as_tensor(x, dtype=torch.float32))[..., ids].log_softmax(-1)


def observations(env, nameplate):
    win = confirmed_solar_window(env, causal_window(env, 48), nameplate)
    green = win["pv"] + win["wind"]
    net = (demand_estimate(env, win, 0.5) - green) / env.access_limit_kw
    price = win["price"] / PRICE_REFERENCE
    visible = np.r_[env.price_t[: env.current_step] / PRICE_REFERENCE, price]
    median = float(np.median(visible))
    x = [
        env.bess_soc,
        (env.economic_sequence_end - env.task_step) / 192,
        env.current_step / 48,
        price[0],
        price[0] - median,
        net[0],
        green[0] / nameplate,
        len(price) / 48,
    ]
    # Keep early deficits distinct from sunshine that can arrive only after the peak.
    for a, b in ((1, 5), (5, 13), (13, 25), (25, 48)):
        prices, gaps = price[a:b], net[a:b]
        x.extend(
            (
                max(prices, default=price[0]) - price[0],
                np.maximum(-gaps, 0).sum() / 12,
                np.maximum(gaps, 0)[prices > median].sum() / 12,
            )
        )
    tasks = env.candidates()
    x.extend(
        (
            len(tasks) / 32,
            sum(t.remaining_work for t in tasks) / 300,
            sum(t.latest_finish_time <= env.task_step + 1 for t in tasks) / 16,
        )
    )
    return win, np.clip(x, -8, 8).tolist()


class JointController:
    mode = "v64"
    task_slot_bookings = precise_terminal_meter = metered_solar_settlement = pv_following_action = (
        True
    )

    def __init__(self, actor, noise, *, nameplate, flip=None):
        self.actor, self.noise, self.nameplate, self.flip = actor, noise, nameplate, flip

    def draw(self, name, x, ids, step, key):
        p = self.actor.law(name, x, ids)
        head = HEADS.index(name)
        key_id = int(key) if name == "task" else 0
        noise = (self.noise * 1000003 + step * 10000019 + head * 7919 + key_id * 97) % (2**63 - 1)
        rng = torch.Generator().manual_seed(noise)
        action = int(torch.multinomial(p.exp(), 1, generator=rng))
        if self.flip is not None and self.flip[:3] == (step, name, key):
            action = self.flip[3]
        return dict(
            head=name,
            key=key,
            step=step,
            features=x,
            indices=ids,
            law=p.tolist(),
            a_raw=action,
            logp=p[action].item(),
        )

    def act_env(self, env, state):
        self.win, self.x = observations(env, self.nameplate)
        gate = self.draw("gate", self.x, [0, 1, 2], env.task_step, "gate")
        level = GATES[gate["a_raw"]]
        battery = self.draw("battery", [*self.x, level], list(range(6)), env.task_step, "battery")
        raw = np.r_[np.full(env.model.N, level), STORAGE[battery["a_raw"]]]
        tasks = {str(t.task_id): t for t in env.candidates()}
        order = sorted(
            range(len(state.ids)),
            key=lambda i: (
                tasks[state.ids[i]].latest_finish_time,
                -tasks[state.ids[i]].priority,
                state.ids[i],
            ),
        )
        return (
            raw,
            tuple(order),
            dict(
                gate=gate,
                battery=battery,
                forecast_end=self.win["issued_window_end"],
                issued_as_of=env.task_step,
            ),
        )

    def placement(self, env, t):
        relocate = grid_funds_base(env, t)
        return False, relocate, relocate

    def place_purchased_work(self, env, allocation, tasks, capacity):
        return purchase_placement(
            env, allocation, tasks, capacity, self.command, self.bounds, self.receipt
        )

    def schedule_task(self, env, state, command, order, bounds):
        self.command, self.bounds, self.receipt = command.copy(), bounds, {}
        ids = {str(t.task_id): t for t in env.candidates()}
        order = sorted(ids, key=lambda k: (ids[k].latest_finish_time, -ids[k].priority, k))
        rows = []
        temp = self.win["temperature"][0]
        caps = env._group_capacity_per_step()

        def choose(key, amounts, groups):
            t = ids[key]
            restore = t.profile_key == "model_training" and t.is_paused
            row = dict(
                id=key,
                step=env.task_step,
                options=list(amounts),
                restore=restore,
                floor=amounts[0],
                due=t.latest_finish_time,
                a_raw=0,
                logp=0.0,
            )
            if len(amounts) > 1:
                due = t.latest_finish_time - env.task_step
                pv = self.win["pv"] + self.win["wind"]
                site, full = [
                    env._idc_power_kw(env.base_load + np.asarray(g) / caps, temp)
                    for g in (groups[0], groups[-1])
                ]
                visible = slice(1, max(1, due))
                future = self.win["price"][visible]
                x = [
                    *self.x,
                    float(np.mean(command[:-1])),
                    float(command[-1]),
                    due / 48,
                    t.remaining_work / max(t.workload / t.duration, 1e-9) / 48,
                    float(restore),
                    (full - site) / env.access_limit_kw,
                    (pv[0] - site) / env.access_limit_kw,
                    (amounts[-1] - amounts[0]) / max(t.workload / t.duration, 1e-9),
                    (min(future, default=self.win["price"][0]) - self.win["price"][0])
                    / PRICE_REFERENCE,
                    max(pv[visible], default=pv[0]) / self.nameplate,
                ]
                row.update(
                    self.draw(
                        "task",
                        np.clip(x, -8, 8).tolist(),
                        option_indices(len(amounts)),
                        env.task_step,
                        key,
                    )
                )
            row["requested"] = amounts[row["a_raw"]]
            rows.append(row)
            return row["a_raw"]

        env.choose_metered_service = choose
        return (
            dict(schema=SCHEMA, decisions=rows, placement=self.receipt),
            order,
            frozenset(bounds["deferred_start_ids"]),
        )

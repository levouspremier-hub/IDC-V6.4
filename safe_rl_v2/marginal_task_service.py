"""Per-job service priced against remaining solar, storage and issued future tariffs."""

import numpy as np
import torch
from torch import nn

from envs.pv_surplus_control import PRICE_REFERENCE, settle_metered_solar
from evaluation.research_dispatch import causal_window, demand_estimate
from safe_rl_v2.direct_task_service import ServiceController

SCHEMA = "pv60-metered-job-service-v1"


def option_features(energy, grid, storage, price, alternative, efficiency):
    """Costs in SGD relative to mandatory service. Storage use has a replacement value."""
    energy, grid, storage = (np.asarray(v, dtype=float) for v in (energy, grid, storage))
    return np.stack(
        (energy * alternative, -grid * price, -storage * PRICE_REFERENCE * efficiency), axis=-1
    )


class MarginalActor(nn.Module):
    """Positive coefficients calibrate interpretable cost terms; logits are cents."""

    def __init__(self):
        super().__init__()
        self.log_weight = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        return (x * self.log_weight.exp()).sum(-1) * 100


def tariff_bands(env, win):
    # Only elapsed settlement prices and the current issued forecast are available.
    visible = np.r_[env.price_t[: env.current_step], win["price"]]
    return np.quantile(visible, [0.25, 0.50, 0.75])


def future_solar(env, win, demand):
    """Forecast energy left after the site and all available solar charging."""
    green = win["pv"] + win["wind"]
    dt = env.delta_t_hours
    # The future battery has no guaranteed spare power. Price only the
    # forecast residual after forecast site load and available charging.
    room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
    room = max(
        0.0, room - min(room, max(0.0, green[0] - demand[0]) * dt * env.bess_charge_efficiency)
    )
    costs = []
    excess = []
    for tariff, supply, load in zip(win["price"][1:], green[1:], demand[1:], strict=True):
        spare = max(0.0, supply - load)
        charged = min(spare, env.bess_charge_power_max_kW, room / (dt * env.bess_charge_efficiency))
        room = max(0.0, room - charged * dt * env.bess_charge_efficiency)
        costs.append(0.0 if spare > charged + 1e-6 else tariff)
        excess.append((spare - charged) * dt)
    return costs, excess


class MarginalController(ServiceController):
    def act_env(self, env, state):
        raw, order, detail = super().act_env(env, state)
        win = causal_window(env, horizon=48)
        low, middle, high = tariff_bands(env, win)
        demand = demand_estimate(env, win, 0.0)
        room = max(0.0, (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh)
        charge = min(
            env.bess_charge_power_max_kW, room / (env.delta_t_hours * env.bess_charge_efficiency)
        )
        likely_spill = win["pv"][0] + win["wind"][0] > demand[0] + charge
        if self.mode == "solar_reserved" and not likely_spill and win["pv"][0] > demand[0]:
            _, excess = future_solar(env, win, demand_estimate(env, win, 1.0))
            likely_spill = sum(excess) > 1e-7
        if win["price"][0] > low and not likely_spill:
            if win["price"][0] >= high and high > low:
                raw[:-1] = 0.0
            elif win["price"][0] > middle:
                raw[:-1] = detail["donor_gate"]
        return raw, order, detail

    def schedule_task(self, env, state, command, order, bounds):
        win = causal_window(env, horizon=48)
        demand = demand_estimate(env, win, 1.0)
        green = win["pv"] + win["wind"]
        dt = env.delta_t_hours
        eta = env.bess_charge_efficiency * env.bess_discharge_efficiency
        ceiling = bounds["energy_interval_kwh"][1]
        caps = env._group_capacity_per_step()
        temp = win["temperature"][0]
        charge = max(0.0, -command[-1]) * env.bess_charge_power_max_kW
        discharge = max(0.0, command[-1]) * env.bess_discharge_power_max_kW
        costs, excess = future_solar(env, win, demand)
        tasks = {str(t.task_id): t for t in env.candidates()}
        order = sorted(tasks, key=lambda k: (tasks[k].latest_finish_time, -tasks[k].priority, k))
        low, middle, high = tariff_bands(env, win)
        bookings = bounds["task_slot_bookings"]
        rows = []
        bank = None
        if self.mode == "solar_reserved":
            from safe_rl_v2.task_solar_reservation import SolarReservations

            if getattr(self, "reserve_solar_work", False):
                from safe_rl_v2.task_solar_reservation import task_solar_budget

                excess = task_solar_budget(env, win, demand, excess)
            bank = SolarReservations(env, bounds, excess)

        def choose(key, amounts, groups):
            t = tasks[key]
            restore = t.profile_key == "model_training" and t.is_paused
            row = dict(
                id=key,
                step=env.task_step,
                options=list(amounts),
                restore=restore,
                floor=amounts[0],
                due=t.latest_finish_time,
            )
            idx, logp = 0, 0.0
            if len(amounts) > 1:
                loads = env.base_load + np.asarray(groups) / caps
                site = (
                    env.model.calc_pue_and_total_power(loads, np.full(len(loads), temp))[0] / 1000.0
                )
                grid, stored, solar_charging = [], [], []
                for kw in site:
                    c, d = settle_metered_solar(
                        env, kw, win["pv"][0], win["wind"][0], charge, min(discharge, kw), ceiling
                    )
                    grid.append(max(0.0, kw + c - d - green[0]) * dt)
                    stored.append((d / eta - c) * dt)
                    solar_charging.append(min(c, max(0.0, green[0] - kw)) * dt)
                energy = (site - site[0]) * dt
                past_floor = np.asarray(amounts) - amounts[0]
                # A restored job pays for all occupied capacity but only its useful
                # output displaces later work. Value the same work at a common rate.
                energy_per_work = max(0.0, energy[-1]) / past_floor[-1]
                avoided = past_floor * energy_per_work * (0.9 if restore else 1.0)
                ledger = bookings.get(key, ())
                end = max(0, min(len(costs), t.latest_finish_time - env.task_step - 1))
                valid = np.asarray(ledger[:end]) > 0
                booked = np.array(costs[: len(valid)])[valid]
                if len(booked):
                    alternative = float(np.average(booked, weights=np.asarray(ledger[:end])[valid]))
                else:
                    alternative = middle
                if end:
                    # A rolling market estimate accounts for replanning before the
                    # deadline; only the shared reservation certifies feasibility.
                    market = float(np.median(costs[: min(12, end)]))
                    alternative = (alternative + market) / 2
                # Outside the short booked prefix a flexible job can be replanned.
                # Keep a scarce cheap slot productive, but respect forecast free solar.
                if win["price"][0] <= low and alternative > 0.0:
                    alternative = max(middle, alternative)
                elif win["price"][0] >= high:
                    alternative = min(middle, alternative)
                inventory = np.subtract(stored, stored[0])
                if bank is not None:
                    plan = bank.offer(key, t, env.task_step, past_floor[-1], energy_per_work)
                    reserved = sum(q for _, q, _ in plan)
                    replaceable = np.maximum(0.0, np.subtract(solar_charging[0], solar_charging))
                    # Every option is compared with its own feasible remaining solar budget:
                    # first reserve energy for the part left for later, then reuse leftover
                    # spill to replace charging displaced by doing real work now.
                    held = np.minimum(reserved, past_floor[-1] - past_floor)
                    recoverable = np.minimum(
                        replaceable, np.maximum(0.0, bank.energy.sum() - held * energy_per_work)
                    )
                    if hasattr(getattr(self, "heads", None), "solar_bid"):
                        row["solar_forgone_kwh"] = ((reserved - held) * energy_per_work).tolist()
                        row["alternative"] = alternative
                    inventory = inventory - recoverable
                    avoided = np.maximum(
                        0.0,
                        avoided - (reserved - held) * energy_per_work * (0.9 if restore else 1.0),
                    )
                x = option_features(
                    avoided,
                    np.subtract(grid, grid[0]),
                    inventory,
                    win["price"][0],
                    alternative,
                    eta,
                )
                features = torch.as_tensor(x, dtype=torch.float32)
                logits = self.actor(features)
                if hasattr(self, "grade_scores"):
                    logits = self.grade_scores(
                        env, t, amounts, site, grid, inventory, logits, row, economic=x
                    )
                law = logits.log_softmax(0)
                if self.sample:
                    gen = torch.Generator().manual_seed(
                        (self.noise * 1000003 + env.task_step * 10000019 + int(key) * 97)
                        % (2**63 - 1)
                    )
                    idx = int(torch.multinomial(law.exp(), 1, generator=gen))
                else:
                    # Deterministic ties prefer completing the task now.
                    idx = len(amounts) - 1 - int(law.flip([0]).argmax())
                if self.flip is not None and self.flip[:2] == (env.task_step, key):
                    idx = self.flip[2]
                if bank is not None:
                    bank.consume(
                        plan, past_floor[-1] - past_floor[idx], energy_per_work, recoverable[idx]
                    )
                    row.update(
                        solar_reserved_work=reserved,
                        displaced_charge_recovered_kwh=float(recoverable[idx]),
                    )
                logp = float(law[idx])
                row.update(
                    features=features.tolist(),
                    law=law.tolist(),
                    grid_delta=np.subtract(grid, grid[0]).tolist(),
                    alternative=alternative,
                )
            row.update(a_raw=idx, logp=logp, requested=amounts[idx])
            rows.append(row)
            return idx

        if getattr(self, "price_options", None) is not None:
            choose.price_options = self.price_options
        env.choose_metered_service = choose
        schema = SCHEMA if bank is None else "pv60-booked-solar-job-service-v1"
        return dict(schema=schema, decisions=rows), order, frozenset(bounds["deferred_start_ids"])

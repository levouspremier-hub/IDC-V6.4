"""Warm-start V6.3 repair heads. All features are known before the action is sampled."""

import numpy as np
import torch
from torch import nn

from envs.purchased_power_placement import purchase_placement
from envs.pv_surplus_control import PRICE_REFERENCE, settle_metered_solar
from envs.ranked_group_power import efficient_placement, grid_funds_base
from evaluation.research_dispatch import causal_window, demand_estimate
from safe_rl_v2.marginal_task_service import MarginalController
from safe_rl_v2.storage_stock_value import inventory_law

SCHEMA = "pv60-v63-repair-52-v1"
STOCK_SCHEMA = "pv60-v63-inventory-repair-53-v1"


class RepairHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.task = nn.Parameter(torch.zeros(3, 8, dtype=torch.float64))
        self.battery = nn.Parameter(torch.zeros(6, 10, dtype=torch.float64))

    def logits(self, head, features, base, indices):
        x = torch.as_tensor(features, dtype=torch.float64)
        weights = getattr(self, head)[indices]
        scores = torch.as_tensor(base, dtype=torch.float64) + (weights * x).sum(-1)
        # V6.3 resolves task ties after binary32 normalization. Preserve its law at zero.
        return scores.float() if head == "task" else scores


def adjusted_draw(old, new, native_index, generator):
    """Maximally couple the changed categorical law to the registered R6 draw."""
    if torch.equal(old, new) or new[native_index] >= old[native_index]:
        return native_index
    if (
        torch.rand((), generator=generator, dtype=torch.float64) * old[native_index]
        < new[native_index]
    ):
        return native_index
    return int(torch.multinomial((new - old).clamp_min(0), 1, generator=generator))


class RepairController(MarginalController):
    def __init__(
        self,
        donor,
        actor,
        heads,
        noise,
        *,
        sample=False,
        flip=None,
        placement=True,
        preview=True,
        battery_prior=None,
        group_budget=False,
        stock_value=False,
        solar_room=False,
        protect_peak=False,
        confirm_daylight=False,
        defer_grid=False,
        reserve_solar_work=False,
    ):
        super().__init__(
            donor,
            actor,
            "solar_reserved",
            noise,
            sample=sample,
            flip=flip if flip and flip[1] != "battery" else None,
        )
        self.heads = heads
        self.battery_flip = flip if flip and flip[1] == "battery" else None
        self.battery_prior = battery_prior
        if battery_prior is not None and not (
            torch.equal(donor.compute_support, battery_prior.compute_support)
            and torch.equal(donor.battery_support, battery_prior.battery_support)
        ):
            raise ValueError("incompatible conditional storage action supports")
        self.reserve_solar_work = reserve_solar_work or hasattr(heads, "solar_bid")
        self.stock_value = stock_value
        self.solar_room = solar_room
        self.protect_peak = protect_peak
        self.confirm_daylight = confirm_daylight
        self.defer_grid = defer_grid
        if not group_budget:
            self.placement = None
        self.purchase_enabled = placement
        if not preview:
            self.price_options = None

    def placement(self, env, t):
        relocate = grid_funds_base(env, t)
        return False, relocate, relocate

    def act_env(self, env, state):
        raw, order, detail = super().act_env(env, state)
        donor_logits = self.donor.parameters_for(state)[0]
        c = int((self.donor.compute_support == detail["donor_gate"]).nonzero().item())
        donor_base = donor_logits[3:].reshape(3, 6)[c].double().log_softmax(0)
        base = donor_base
        if self.battery_prior is not None:
            prior_logits = self.battery_prior.parameters_for(state)[0]
            base = prior_logits[3:].reshape(3, 6)[c].double().log_softmax(0)
        native = int((self.donor.battery_support == raw[-1]).nonzero().item())
        win = causal_window(env, 48)
        if getattr(self, "metered_pv_nameplate_kw", None) is not None:
            from safe_rl_v2.solar_inventory import confirmed_solar_window, solar_headroom_window

            issued = win
            estimate = confirmed_solar_window if self.confirm_daylight else solar_headroom_window
            win = estimate(env, issued, self.metered_pv_nameplate_kw)
            detail["solar_room_forecast"] = dict(
                source="issued daylight plus PV metered through the decision",
                as_of_task_step=env.task_step,
                visible_end_exclusive=issued["issued_window_end"],
                issued_pv_kw=issued["pv"].tolist(),
                headroom_pv_kw=win["pv"].tolist(),
            )
        demand = demand_estimate(env, win, detail["donor_gate"])
        net = demand - win["pv"] - win["wind"]
        price = win["price"]
        if self.stock_value:
            base, detail["stock_budget"] = inventory_law(
                env,
                net,
                price,
                self.donor.battery_support,
                base,
                solar_room=self.solar_room,
                protect_peak=self.protect_peak,
                defer_grid=self.defer_grid,
            )
        future = price[1:][net[1:] > 0]
        peak = max(future, default=price[0])
        dt = env.delta_t_hours
        capacity = env.bess_capacity_kWh
        spare = env.bess_energy_kWh - env.bess_soc_min * capacity
        room = env.bess_soc_max * capacity - env.bess_energy_kWh
        # Available dispatchable load is estimated before the task decision.
        # Include the last realized site meter, never the future realized demand.
        last = getattr(self, "last_site_kw", demand[0])
        x = [
            1.0,
            price[0] / PRICE_REFERENCE,
            (peak - price[0]) / PRICE_REFERENCE,
            spare / capacity,
            room / capacity,
            net[0] / env.access_limit_kw,
            sum(np.maximum(0.0, -net[1:])) * dt / capacity,
            sum(net[1:][(price[1:] >= peak) & (net[1:] > 0)]) * dt / capacity,
            (env.economic_sequence_end - env.task_step) / 192.0,
            last / env.access_limit_kw,
        ]
        indices = list(range(6))
        logits = self.heads.logits("battery", x, base, indices)
        p = logits.log_softmax(0)
        rng = torch.Generator().manual_seed(9173 + self.noise * 100003 + env.task_step)
        b = adjusted_draw(donor_base.softmax(0), logits.softmax(0), native, rng)
        if self.battery_flip and self.battery_flip[0] == env.task_step:
            b = self.battery_flip[2]
        raw[-1] = self.donor.battery_support[b].item()
        detail.update(
            battery=dict(
                features=list(map(float, x)),
                base=base.tolist(),
                indices=indices,
                law=p.tolist(),
                a_raw=b,
                logp=p[b].item(),
                raw_value=float(raw[-1]),
                native=native,
            )
        )
        return raw, order, detail

    def schedule_task(self, env, state, command, order, bounds):
        self.context = env, command.copy(), bounds
        self.visible = {str(t.task_id): t for t in env.candidates()}
        self.receipt = {}
        detail, order, wait = super().schedule_task(env, state, command, order, bounds)
        detail.update(schema=STOCK_SCHEMA if self.stock_value else SCHEMA, placement=self.receipt)
        return detail, order, wait

    def price_options(self, states, matrix, index, choices, capacity):
        # Price each actual row witness before any later optional jobs choose.
        env, command, bounds = self.context
        tasks = [self.visible[str(s.task_id)] for s in states]
        from contracts.models import TaskAllocation

        template = TaskAllocation(
            task_ids=[s.task_id for s in states],
            group_ids=list(range(len(capacity))),
            matrix=[[float(v) for v in row] for row in matrix],
        )
        self.preview_kw = []
        caps = np.asarray(capacity, dtype=float)
        for row in choices.values():
            trial = [*template.matrix]
            trial[index] = [float(v) for v in row]
            allocation = template.model_copy(update={"matrix": trial})
            allocation = efficient_placement(env, allocation, caps, env.current_step)
            if self.purchase_enabled:
                allocation, _ = purchase_placement(
                    env, allocation, tasks, caps, command, bounds, {}
                )
            used = np.sum(allocation.matrix, axis=0)
            self.preview_kw.append(
                env._idc_power_kw(
                    env.base_load + used / env._group_capacity_per_step(),
                    env.T_amb[env.current_step],
                )
            )

    def grade_scores(self, env, task, amounts, old_site, grid, inventory, logits, row, *, economic):
        _, command, bounds = self.context
        pv, wind = env.pv_t[env.current_step], env.wt_t[env.current_step]
        dt = env.delta_t_hours
        sites = getattr(self, "preview_kw", old_site)
        extra_work = np.subtract(amounts, amounts[0])
        rows = []
        spill = []
        for i, site in enumerate(sites):
            c, d = settle_metered_solar(
                env,
                site,
                pv,
                wind,
                max(0.0, -command[-1]) * env.bess_charge_power_max_kW,
                min(site, max(0.0, command[-1]) * env.bess_discharge_power_max_kW),
                bounds["energy_interval_kwh"][1],
            )
            purchase = max(0.0, site + c - d - pv - wind) * dt
            spill.append(max(0.0, pv + wind + d - site - c) * dt)
            if i == 0:
                floor_grid, floor_solar_charge = purchase, min(c, max(0.0, pv - site))
            rows.append(
                [
                    1.0,
                    extra_work[i] / max(1.0, task.remaining_work),
                    min(2.0, (task.latest_finish_time - env.task_step) / 48.0),
                    (site - sites[0]) * dt,
                    purchase - floor_grid,
                    (floor_solar_charge - min(c, max(0.0, pv - site))) * dt,
                    inventory[i],
                    (logits[i] - logits.max()).item(),
                ]
            )
        indices = [0, 1, 2] if len(amounts) == 3 else [0, 2]
        if hasattr(self.heads, "solar_bid"):
            # All bids are known before sampling. Price only the grid kWh used by
            # this grade and the fraction of a credible solar reservation it gives up.
            tariff = env.price_t[env.current_step]
            grid_kwh = np.array([r[4] for r in rows])
            rows = np.column_stack(
                (
                    -100.0 * np.asarray(row["solar_forgone_kwh"]) * row["alternative"],
                    100.0 * grid_kwh * (row["alternative"] - tariff),
                    100.0 * PRICE_REFERENCE * (spill[0] - np.asarray(spill)),
                )
            )
        elif hasattr(self.heads, "task_price"):
            weights = self.actor.log_weight.detach().double().exp().tolist()
            # Cost in economic[:,2] already credits credible future PV recharge.
            # Measure grid purchases and changes to stored energy in the same currency.
            terms = 100.0 * np.asarray(economic) * [weights[0], weights[1], weights[1]]
            logits = torch.as_tensor(terms.sum(1), dtype=torch.float32)
            captured = (spill[0] - np.asarray(spill)) * 100.0 * PRICE_REFERENCE * weights[1]
            rows = np.column_stack((terms, captured))
        row.update(repair_features=np.asarray(rows).tolist(), base=logits.tolist(), indices=indices)
        return self.heads.logits("task", rows, logits, indices)

    def place_purchased_work(self, env, allocation, tasks, capacity):
        _, command, bounds = self.context
        if self.purchase_enabled:
            allocation, capacity = purchase_placement(
                env, allocation, tasks, capacity, command, bounds, self.receipt
            )
        used = np.sum(allocation.matrix, axis=0) if allocation.matrix else np.zeros_like(capacity)
        self.last_site_kw = env._idc_power_kw(
            env.base_load + used / env._group_capacity_per_step(), env.T_amb[env.current_step]
        )
        return allocation, capacity

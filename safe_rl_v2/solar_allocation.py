"""Allocate optional service when the visible PV forecast leaves storage headroom."""

import numpy as np
import torch

from envs.idc_price_env import visible_window_slice
from envs.pv_surplus_control import PRICE_REFERENCE
from safe_rl_v2.task_timing_value import EPS, TaskTimingPolicy

SCHEMA = "pv60-conditional-solar-allocation-v1"
COUPLED_SCHEMA = "pv60-conditional-solar-follow-v1"
PREVIEW_SCHEMA = "pv60-metered-solar-allocation-v1"
KINDS = ("expensive", "cheap")


def storage_value(env, bounds):
    """Value of one extra AC charge under an issued solar and peak-demand forecast."""
    t = env.current_step
    _, end = visible_window_slice(t, env.forecast_cutoff, env.horizon)
    dt = env.delta_t_hours
    base = bounds["base_kw"]
    now = min(env.bess_charge_power_max_kW, env.pv_t[t] - base) * dt
    if now <= EPS or end <= t + 1:
        return None
    prices = env.price_forecast_t[t + 1 : end]
    pv = env.pv_forecast_t[t + 1 : end]
    spare = np.minimum(env.bess_charge_power_max_kW, np.maximum(pv - base, 0)) * dt
    ec, ed = env.bess_charge_efficiency, env.bess_discharge_efficiency
    room = (env.bess_soc_max - env.bess_soc) * env.bess_capacity_kWh
    # Allow even the entire current surplus and assume no discharge before later PV.
    headroom = room - ec * (now + spare.sum())
    if headroom <= EPS:
        return None
    quantum = min(now, 1.0)
    initial = (env.bess_soc - env.bess_soc_min) * env.bess_capacity_kWh
    wear = env.bess_degradation_cost_per_kWh

    def peak_revenue(inventory):
        revenue = 0.0
        for p, sun, add in zip(prices, pv, spare, strict=True):
            inventory += add * ec
            if p >= PRICE_REFERENCE:
                output = min(
                    inventory * ed, max(0.0, base - sun) * dt, env.bess_discharge_power_max_kW * dt
                )
                revenue += output * (p - wear)
                inventory -= output / ed
        return revenue

    value = (peak_revenue(initial + ec * quantum) - peak_revenue(initial)) / quantum - wear
    return float(max(0, value)), float(headroom), prices, pv


class SolarAllocationPolicy(TaskTimingPolicy):
    def __init__(self, *, solar_follow=False, preview_current=False):
        super().__init__(solar_backlog=True)
        # Minimum validated predicted price advantage in each direction. Negative disables it.
        self.register_buffer("minimum_gain", torch.full((2,), -1.0, dtype=torch.float64))
        self.preview_current = preview_current
        self.solar_follow = solar_follow
        self.intervention = None
        self.advance_until = None

    def opportunity(self, env, command, bounds):
        if not np.any(command[:-1] > EPS) or command[-1] > EPS:
            return None
        if (
            self.solar_follow
            and env.pv_t[env.current_step] <= bounds.get("reserved_idc_kw", bounds["base_kw"]) + EPS
        ):
            return None
        forecast = storage_value(env, bounds)
        if forecast is None:
            return None
        store, room, prices, sun = forecast
        hard = set(bounds["required_ids"]) | set(bounds["deadline_work"])
        choices = []
        for task in env.candidates():
            key = str(task.task_id)
            if (
                key in hard
                or task.requires_immediate_response
                or (
                    not task.interruptible
                    and (not self.solar_follow or task.start_time is not None)
                )
                or (task.profile_key == "model_training" and task.start_time is not None)
            ):
                continue
            slots = task.latest_finish_time - env.task_step - 1
            if slots <= 0 or slots > len(prices):
                continue
            booked = np.asarray(bounds["task_slot_bookings"].get(key, ())[:slots], dtype=float)
            if booked.sum() + EPS < task.remaining_work:
                continue
            qty = min(task.remaining_work, task.workload / task.duration)
            n = len(booked)
            # First use the cheapest feasible booked work. Only call the fallback expensive
            # if the marginal quantum really needs high-price grid service.
            costs = np.where(sun[:n] < bounds["base_kw"], prices[:n], 0.0)
            idx = np.argsort(costs, kind="stable")
            used = np.minimum(
                booked[idx],
                np.maximum(0, task.remaining_work - np.r_[0.0, booked[idx].cumsum()[:-1]]),
            )
            marginal = np.minimum(used, np.maximum(0, used.cumsum() - (task.remaining_work - qty)))
            if qty <= EPS or marginal.sum() + EPS < qty:
                continue
            effective = costs[idx][marginal > EPS]
            if not len(effective):
                continue
            alt = float(costs[idx] @ marginal / marginal.sum())
            if effective.min() >= PRICE_REFERENCE and alt > store + EPS:
                kind, gain = "expensive", alt - store
            elif (
                effective.max() < PRICE_REFERENCE
                and store > alt + EPS
                and np.all(sun[:n][idx][marginal > EPS] < bounds["base_kw"])
            ):
                # Additional freed PV must have a charging path under the frozen battery.
                if (
                    not self.solar_follow
                    and bounds.get("pv_charge_limit_kw", 0) <= EPS
                    and command[-1] >= -EPS
                ):
                    continue
                kind, gain = "cheap", store - alt
            else:
                continue
            if not task.interruptible:
                occupied = np.flatnonzero(booked > EPS)
                if (
                    not len(occupied)
                    or occupied[-1] - occupied[0] + 1 != len(occupied)
                    or (
                        kind == "expensive"
                        and (occupied[0] != 0 or key in bounds.get("deferred_start_ids", ()))
                    )
                ):
                    continue
            choices.append((gain * qty, key, kind, gain, alt))
        if not choices:
            return None
        _, key, kind, gain, alt = max(choices, key=lambda c: (c[0], c[1]))
        # One task per choice makes direct PV displacement attributable to a named job.
        return dict(
            group=kind,
            ids=[key],
            gain=float(gain),
            alternative=float(alt),
            storage=store,
            forecast_room=room,
        )

    def schedule_task(self, env, state, command, order, bounds):
        previous = super().schedule_task(env, state, command, order, bounds)
        offer = self.opportunity(env, command, bounds)
        if offer is None:
            return previous
        detail, base_order, base_wait = previous
        detail = dict(detail, offer=offer)
        kind = offer["group"]
        threshold = float(self.minimum_gain[KINDS.index(kind)])
        action = "advance" if kind == "expensive" else "wait"
        key = offer["ids"][0]
        hard = set(bounds["deadline_work"]) | set(bounds["required_ids"])
        advance_order = sorted(base_order, key=lambda k: 0 if k in hard else 1 if k == key else 2)
        advance_wait = frozenset(set(base_wait or ()) - {key}) or None
        later_wait = frozenset(set(base_wait or ()) | {key})
        if self.preview_current:
            follow = kind == "cheap"
            priority = current_service(
                env, command, bounds, advance_order, advance_wait, key, follow
            )
            later = current_service(env, command, bounds, base_order, later_wait, key, follow)
            parent = current_service(env, command, bounds, base_order, base_wait, key, False)
            expected, other = (priority, later) if kind == "expensive" else (later, priority)
            if not physical_gain(kind, expected, other, parent):
                detail.pop("offer")
                return (
                    dict(detail, screened_offer=offer, preview=[priority, later, parent]),
                    base_order,
                    base_wait,
                )
            detail["preview"] = [priority, later, parent]
        forced = self.intervention
        if forced and forced[0] == env.task_step:
            if offer["ids"] != forced[1] or kind != forced[2]:
                raise ValueError("solar task fork changed its target")
            action = forced[3]
        elif (
            threshold < 0
            or offer["gain"] < threshold
            or (
                kind == "expensive"
                and self.advance_until is not None
                and env.task_step > self.advance_until
            )
        ):
            return detail, base_order, base_wait
        if self.solar_follow and kind == "cheap":
            detail["request_surplus_charging"] = True
        if action == "advance":
            return dict(detail, allocation=action), advance_order, advance_wait
        if action == "wait":
            return dict(detail, allocation=action), base_order, later_wait
        raise ValueError("unknown solar task action")


def current_service(env, command, bounds, order, wait, key, follow):
    """Read-only executor preview on arrived tasks. Abstain if compute would need projection."""
    from copy import copy

    from idc_model.allocation import (
        execution_deadline_work,
        execution_optional_wait,
        execution_order,
    )

    preview = copy(env)
    preview.tasks = [t for t in env.tasks if t.arrival_time <= env.task_step]
    dt = env.delta_t_hours
    action = np.asarray(command, dtype=np.float32)
    loads = np.clip(action[:-1], 0.0, 1.0).astype(np.float64) * env.max_task_load_per_server
    caps = (loads * np.asarray(env.model.C_server, dtype=np.float64)) * dt
    temp = env.T_amb[env.current_step]
    pv = env.pv_t[env.current_step]
    fixed = max(0.0, -float(action[-1])) * env.bess_charge_power_max_kW
    if (
        env._idc_power_kw(np.clip(env.base_load + loads, 0.0, 1.0), temp)
        > bounds["supply_kw"] - fixed + 1e-9
    ):
        return None
    tokens = []
    try:
        for var, value in (
            (execution_order, order),
            (execution_deadline_work, bounds["deadline_work"]),
            (execution_optional_wait, wait),
        ):
            tokens.append((var, var.set(value)))
        tasks, allocation, _, _ = preview._prepare_task_execution(caps, caps, env.current_step)
    finally:
        for var, token in reversed(tokens):
            var.reset(token)
    matrix = np.asarray(allocation.matrix, dtype=float)
    occupied = matrix.sum(axis=0) + preview.restore_by_group
    work = {str(t.task_id): float(row.sum()) for t, row in zip(tasks, matrix, strict=True)}
    site = env._idc_power_kw(
        np.clip(env.base_load + env._loads_from_group_completion(occupied), 0.0, 1.0), temp
    )
    limit = bounds.get("pv_charge_limit_kw", 0.0)
    if follow:
        limit = min(
            env.bess_charge_power_max_kW,
            max(0.0, bounds["energy_interval_kwh"][1] - bounds["start_kwh"])
            / (dt * env.bess_charge_efficiency),
        )
    spare = max(0.0, pv - site)
    charge = max(fixed, min(spare, limit))
    direct_kw = min(site, pv)
    if getattr(getattr(env, "policy", None), "metered_solar_settlement", False):
        from envs.pv_surplus_control import settle_metered_solar

        discharge = min(site, max(0.0, float(action[-1])) * env.bess_discharge_power_max_kW)
        charge, discharge = settle_metered_solar(
            env,
            site,
            pv,
            max(0.0, env.wt_t[env.current_step]),
            fixed,
            discharge,
            bounds["energy_interval_kwh"][1],
        )
        direct_kw = min(pv, site - discharge)
    return dict(
        job=work.get(key, 0.0),
        work=sum(work.values()),
        site=site * dt,
        direct=direct_kw * dt,
        solar_charge=min(spare, charge) * dt,
        charge=charge * dt,
    )


def physical_gain(kind, preferred, alternative, parent):
    if any(x is None for x in (preferred, alternative, parent)):
        return False
    for other in (alternative, parent):
        sign = 1 if kind == "expensive" else -1
        if min(sign * (preferred[k] - other[k]) for k in ("job", "work")) <= EPS:
            return False
        keys = ("direct",) if sign == 1 else ("solar_charge", "charge")
        if min(preferred[k] - other[k] for k in keys) <= EPS:
            return False
    return True

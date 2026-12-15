"""Paired date-block perturbations and a pre-settlement information boundary for V6.4."""

from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from evaluation.research_dispatch import ResearchReference
from scenario.env_injection import _provenance_hash
from scenario.research_grid_pv import transform_input
from scripts.ranked_experiment import Episode, digest
from scripts.ranked_train_inputs import load_input
from scripts.train_v64 import training_data


@lru_cache(maxsize=1)
def training_blocks():
    windows = training_data()["windows"]
    starts = sorted({tuple(w["dates"][:4]) for w in windows.values()})
    origins = sorted({o for block in starts for o in block})
    residual = {}
    light_residual = []
    for origin in origins:
        day = transform_input(load_input(origin), "pv60_surplus")
        f = day.causal_forecasts
        pred = np.asarray(f["pv_forecast"])
        pv = np.asarray(day.local_pv_kw) - pred
        price = np.asarray(day.price_sgd_per_kwh) - f["price_forecast"]
        residual[origin] = (pv, price)
        light_residual.extend(abs(pv[pred > 0.05]))
    scales = np.array([np.mean(light_residual), np.mean([abs(p) for _, p in residual.values()])])
    if not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError("Invalid training residual normalization")
    return starts, residual, scales


def perturb(day, origin, amplitudes, noise_id, design):
    """Inputs before nameplate transformation; no test realizations enter the forecast."""
    starts, residual, scales = training_blocks()
    year, start, repeat, position = noise_id
    rng = np.random.default_rng([design["noise_seed"], year, start, repeat])
    reference = starts[int(rng.integers(len(starts)))][position]
    pv_noise, price_noise = residual[reference]
    f = day.causal_forecasts.copy()
    # The signed parent describes 500 kWp; the plant subsequently scales it to 60.
    pv = np.asarray(f["pv_forecast"])
    daylight = pv * (60 / 500) > 0.05
    delta = amplitudes[0] * 500 * pv_noise / scales[0]
    if amplitudes[0]:
        f["pv_forecast"] = tuple(np.where(daylight, np.clip(pv + delta, 0, 500), pv))
    if amplitudes[1]:
        f["price_forecast"] = tuple(
            np.asarray(f["price_forecast"])
            + amplitudes[1] * design["price_scale_sgd_kwh"] * price_noise / scales[1]
        )
    receipt = dict(
        parent=day.provenance_hash,
        training_origin=reference,
        issue=day.start,
        visible_slots=day.horizon,
        noise_id=noise_id,
        amplitudes=amplitudes,
        origin=origin,
    )
    modified = replace(
        day,
        causal_forecasts=f,
        sources=day.sources + (("forecast_stress", digest(receipt)),),
        provenance_hash="",
    )
    return replace(modified, provenance_hash=_provenance_hash(modified)), receipt


def current_forecasts(env):
    """Copy observed history and replace unresolved slots with their issued values."""
    view = copy(env)
    t = env.current_step
    for key, issued in (
        ("pv_t", "pv_forecast_t"),
        ("price_t", "price_forecast_t"),
        ("T_amb", "temperature_forecast_t"),
    ):
        values = np.asarray(getattr(env, issued)).copy()
        values[:t] = getattr(env, key)[:t]
        if key == "pv_t" and t:
            values[t] = values[t - 1]
        setattr(view, key, values)
    return view


class UnsettledRule(ResearchReference):
    unsettled = True

    def act_env(self, env, state):
        return super().act_env(current_forecasts(env), state)


class CommittedPolicy:
    """Commit forecast-based service quantities before the physical feasibility check."""

    unsettled = True

    def __init__(self, policy):
        self.base = policy

    def __getattr__(self, name):
        return getattr(self.base, name)

    def act_env(self, env, state):
        # Policy state and learned weights can be shared; mutable physical state cannot.
        memo = {id(self): self.base, id(env.trace): [], id(env.buffer): []}
        shadow = deepcopy(current_forecasts(env), memo)
        shadow.policy = self.base
        raw = shadow.choose(None)
        order = tuple(shadow.pending[2])
        meta = shadow.reference_diagnostic
        shadow.step(raw)
        decisions = shadow.trace[-1]["task_decision"]["decisions"]
        self.request = {r["id"]: r["requested"] for r in decisions}
        self.place = self.base.placement(shadow, max(0, shadow.current_step - 1))
        return raw, order, meta

    def placement(self, env, t):
        return self.place

    def schedule_task(self, env, state, command, order, bounds):
        base = self.base
        base.command, base.bounds, base.receipt = command.copy(), bounds, {}
        tasks = {str(j.task_id): j for j in env.candidates()}
        order = sorted(tasks, key=lambda k: (tasks[k].latest_finish_time, -tasks[k].priority, k))
        rows = []

        def choose(key, amounts, groups):
            # Project the committed quantity onto the realized feasible grades.
            idx = int(np.argmin(np.abs(np.asarray(amounts) - self.request.get(key, 0.0))))
            job = tasks[key]
            rows.append(
                dict(
                    id=key,
                    requested=amounts[idx],
                    planned=self.request.get(key, 0.0),
                    restore=job.profile_key == "model_training" and job.is_paused,
                )
            )
            return idx

        env.choose_metered_service = choose
        return (
            dict(schema="committed-quantity-v1", decisions=rows, placement=base.receipt),
            order,
            frozenset(bounds["deferred_start_ids"]),
        )


@contextmanager
def settle_at_real_price():
    """Expose the issued tariff to dispatch and settle metered imports at the realized price."""
    original = Episode.step

    def step(env, action):
        if not getattr(env.policy, "unsettled", False):
            return original(env, action)
        slot = env.current_step
        price = float(env.price_t[slot])
        quoted = np.asarray(env.price_t).copy()
        quoted[slot] = env.price_forecast_t[slot]
        with patch.object(env, "price_t", quoted):
            observation, reward, done, trunc, info = original(env, action)
        trace = env.trace[-1]
        bill = trace["grid_kw"] * env.delta_t_hours * price
        trace.update(purchase_sgd=bill, price_sgd_per_kwh=price)
        info.update(cost=bill, price=price)
        return observation, reward, done, trunc, info

    with patch.object(Episode, "step", step):
        yield

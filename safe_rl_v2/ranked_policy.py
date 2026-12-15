"""Continuous bounded actions and a conditional Plackett-Luce task permutation."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from safe_rl_v2.policy import SafePPOPolicy, _sample_pre_squash, _squash
from safe_rl_v2.policy_probability import quantized_log_mass, quantized_log_mass_components

SCHEMA = "solver-free-ranked-ppo-v1"


@dataclass(frozen=True)
class State:
    obs: torch.Tensor
    tasks: torch.Tensor
    ids: tuple[str, ...]
    past_prices: torch.Tensor | None = None


def completion_slack(task, step):
    return task.latest_finish_time - step - task.remaining_work / (task.workload / task.duration)


def observe(env, *, v3=False, dispatch=False, service_mode=False):
    tasks = env.candidates()
    rows = [
        [
            np.log1p(t.remaining_work),
            (t.latest_finish_time - env.task_step) / env.horizon,
            t.priority / 5.0,
            float(t.interruptible),
            float(t.parallelizable),
            float(t.start_time is not None),
            float(t.status == "running"),
            float(t.status == "paused"),
        ]
        + ([completion_slack(t, env.task_step) / env.horizon] if v3 else [])
        + ([float(t.requires_immediate_response)] if service_mode else [])
        for t in tasks
    ]
    obs = np.r_[
        env._get_obs(),
        env.bess_soc,
        env.bess_soc_target,
        (env.horizon - env.current_step) / env.horizon,
    ]
    if dispatch:
        t = env.current_step
        obs = np.r_[
            obs,
            np.log1p(max(0.0, env.pv_t[t]) / env.pv_ref_kw),
            np.log1p(max(0.0, env.wt_t[t]) / env.wind_ref_kw),
            env.episode_grid_peak_power_kW / env.peak_power_ref_kW,
        ]
    if getattr(env, "economic_learning", False):
        closing = getattr(env, "closing_kwh", None)
        obs = np.r_[obs, float(closing is not None),
                    0. if closing is None else closing / env.bess_capacity_kWh]
    if getattr(env, 'economic_sequence_end', None) is not None:
        obs = np.r_[obs, (env.economic_sequence_end - env.task_step) / 192.]
    return State(
        torch.tensor(obs, dtype=torch.float32),
        torch.tensor(rows, dtype=torch.float32).reshape(-1, 8 + int(v3) + int(service_mode)),
        tuple(str(t.task_id) for t in tasks),
        (torch.as_tensor(np.array(env.price_t[:env.current_step], copy=True),dtype=torch.float32)
         if getattr(env, "economic_learning", False) else None),
    )


def order_logprob(scores, order):
    if sorted(order) != list(range(len(scores))):
        raise ValueError("invalid task permutation")
    picked = scores[list(order)].double()
    return (picked - picked.flip([0]).logcumsumexp(0).flip([0])).sum()


class RankedPolicy(nn.Module):
    def __init__(self, *, v3=False, dispatch=False, service_mode=False, energy_value=False,
                 battery_exploration=None):
        super().__init__()
        if battery_exploration is not None and (
            not (v3 and dispatch and service_mode) or not 0 <= battery_exploration < 1
        ):
            raise ValueError("invalid explicit battery exploration mixture")
        self.battery_exploration = battery_exploration
        if energy_value and not (v3 and dispatch and service_mode):
            raise ValueError("energy value requires mixed-workload price dispatch")
        self.service_mode = service_mode
        self.encoder = nn.Sequential(
            nn.Linear(8 + int(v3) + int(service_mode), 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        obs_dim = 526 if dispatch else 523
        self.context = nn.Linear(obs_dim, 64)
        self.score = nn.Linear(64, 1)
        self.base = SafePPOPolicy(obs_dim + 64)

        self.day_value = (
            nn.Sequential(nn.Linear(obs_dim + 64, 64), nn.Tanh(), nn.Linear(64, 1)) if v3 else None
        )
        self.energy_value = (
            nn.Sequential(nn.Linear(obs_dim + 64, 64), nn.Tanh(), nn.Linear(64, 1))
            if energy_value else None
        )
        if self.energy_value is not None:
            # Explicit warm-start starts with the original total estimate intact:
            # residual = old total, new energy estimate = zero. No fake labels.
            nn.init.zeros_(self.energy_value[-1].weight)
            nn.init.zeros_(self.energy_value[-1].bias)

    def parameters_for(self, state):
        h = self.encoder(state.tasks)
        context = self.context(state.obs)
        scores = self.score(torch.tanh(h + context)).flatten()
        pool = h.mean(0) if len(h) else context.new_zeros(64)
        features = torch.cat([state.obs, pool])
        mean, values = self.base(features)
        if self.day_value is not None:
            values = torch.cat([values, self.day_value(features)])
        if self.energy_value is not None:
            values = torch.cat([values, self.energy_value(features)])
        return mean, values, scores

    @torch.no_grad()
    def act(self, state, rng, *, rank, deterministic=False):
        mean, values, scores = self.parameters_for(state)
        u = (
            mean
            if deterministic
            else _sample_pre_squash(mean.double(), self.base.log_std.double().exp(), rng)
        )
        if not deterministic and self.battery_exploration is not None:
            # Reuse the independent battery Normal's standard variate, with a
            # separate mixture coin. A zero-mixture diagnostic control consumes
            # the same coin, preserving paired sampling/order RNG streams.
            use_reference = torch.rand((), generator=rng) < self.battery_exploration
            if use_reference:
                u[-1] = (u[-1] - mean[-1].double()) / self.base.log_std[-1].double().exp()
        raw = _squash(u, 21)
        order = None
        if rank:
            # IID exponential races sample a Plackett-Luce permutation in one sort.
            logits = scores.double()
            if not deterministic:
                logits = logits - torch.empty_like(logits).exponential_(generator=rng).log()
            order = tuple(logits.argsort(descending=True, stable=True).tolist())
        lp = self.continuous_logprob(mean, raw)
        if order is not None:
            lp = lp + order_logprob(scores, order)
        return raw, order, lp, values

    def evaluate(self, state, raw, order):
        mean, values, scores = self.parameters_for(state)
        lp = self.continuous_logprob(mean, raw)
        if order is not None:
            lp = lp + order_logprob(scores, order)
        return lp, values

    def continuous_logprob(self, mean, raw):
        weight = self.battery_exploration
        if not weight:
            return quantized_log_mass(mean, self.base.log_std, raw)
        parts = quantized_log_mass_components(mean, self.base.log_std, raw)
        reference = quantized_log_mass(torch.zeros_like(mean[-1:]),
                                       torch.zeros_like(self.base.log_std[-1:]), raw[-1:])
        battery = torch.logaddexp(math.log1p(-weight) + parts[-1],
                                  math.log(weight) + reference)
        return parts[:-1].sum() + battery

"""On-policy updates for the joint continuous/permutation action."""

from dataclasses import dataclass

import numpy as np
import torch

from safe_rl_v2.models import compute_three_value_targets
from safe_rl_v2.ppo_objective import clipped_surrogate, effective_advantage
from safe_rl_v2.ranked_policy import State
from safe_rl_v2.battery_learning import battery_reference_kl, settings, split_energy_targets


@dataclass
class Transition:
    state: State
    raw: torch.Tensor
    order: tuple | None
    old_logp: torch.Tensor
    values: torch.Tensor
    signals: tuple
    actual: np.ndarray
    served: dict
    terminal: bool
    bootstrap_on_truncation: torch.Tensor | None = None
    energy_reward: float | None = None
    due_background: float = 0.0
    energy_baseline: float = 0.0
    carbon_baseline: float = 0.0
    battery_controllable: bool = True
    old_battery_logp: torch.Tensor | None = None
    solar_uptake: torch.Tensor | None = None


@dataclass
class RejectedAction:
    state: State
    raw: torch.Tensor
    order: tuple | None
    old_logp: torch.Tensor
    values: torch.Tensor | None = None


REJECTION_ADVANTAGE = -1.0


def _executed_targets(batch, tr):
    heads = ("reward", "business", "carbon")
    signals = np.array([t.signals for t in batch])
    vals = torch.stack([t.values[:3] for t in batch]).numpy()
    after = np.roll(vals, -1, axis=0)
    for i, t in enumerate(batch):
        if t.terminal:
            after[i] = 0
        elif t.bootstrap_on_truncation is not None:
            after[i] = t.bootstrap_on_truncation[:3].numpy()
    targets = compute_three_value_targets(
        *signals.T,
        dict(zip(heads, vals.T, strict=True)),
        dict(zip(heads, after.T, strict=True)),
        terminated=[t.terminal for t in batch],
        truncated=[t.bootstrap_on_truncation is not None for t in batch],
        gamma=tr["ppo"]["gamma_per_step"],
        lam=tr["ppo"]["gae_lambda"],
    )
    adv = torch.tensor(np.stack([targets[k][0] for k in heads], axis=1))
    goal = torch.tensor(np.stack([targets[k][1] for k in heads], axis=1))
    excess = torch.tensor(
        signals.mean(axis=0)[1:] - np.array([tr["budgets"][k + "_budget"] for k in heads[1:]])
    )
    return adv, goal, excess, signals


def update(batch, policy, opt, lag, shuffle, cfg, kappa, *, daily=None):
    if len(batch) < 4:
        raise ValueError("insufficient attempted actions for four minibatches")
    executed = [t for t in batch if isinstance(t, Transition)]
    positions = {id(t): i for i, t in enumerate(executed)}
    tr = cfg["training"]
    battery = settings(tr)
    energy_mode = battery is not None and battery["mode"] == "energy"
    expected_mixture = 0. if battery is None else battery["reference_mixture"]
    if (getattr(policy, "battery_exploration", None) or 0.) != expected_mixture:
        raise ValueError("battery exploration configuration and sampling law differ")
    if energy_mode != (getattr(policy, "energy_value", None) is not None):
        raise ValueError("battery configuration and policy value schema differ")
    if executed:
        adv, goal, excess, signals = _executed_targets(executed, tr)
        if energy_mode:
            adv, goal = split_energy_targets(executed, tr)
    old = torch.stack([t.old_logp for t in batch]).detach()
    mult = lag.multipliers()
    eps = tr["ppo"]["clip_epsilon"]
    for _ in range(tr["sampling"]["epochs_per_batch"]):
        for indices in torch.randperm(len(batch), generator=shuffle).tensor_split(4):
            ev = [policy.evaluate(batch[i].state, batch[i].raw, batch[i].order) for i in indices]
            logps, values = map(torch.stack, zip(*ev, strict=True))
            ratio = (logps - old[indices]).exp()
            day_loss = 0.0
            if daily is not None:
                advantages, targets, multiplier, date_count = daily
                # Average whole-trajectory score gradients over attempted dates.
                actor = clipped_surrogate(ratio, -advantages[indices], clip_epsilon=eps)
                day_loss = (
                    -multiplier * actor.mean() * len(batch) / date_count
                    + (values[:, 3] - targets[indices]).square().mean()
                )
            values = values[:, [0, 1, 2, 4]] if energy_mode else values[:, :3]
            valid = [k for k, i in enumerate(indices) if isinstance(batch[i], Transition)]
            refused = [k for k, i in enumerate(indices) if isinstance(batch[i], RejectedAction)]
            if len(valid) + len(refused) != len(indices):
                raise ValueError("unknown learning sample")
            rejection_loss = -clipped_surrogate(
                ratio[refused],
                torch.full_like(ratio[refused], REJECTION_ADVANTAGE),
                clip_epsilon=eps,
            ).sum() / len(indices)
            if valid:
                positions_in_targets = [positions[id(batch[indices[k]])] for k in valid]
                ratio, values = ratio[valid], values[valid]
                a = adv[positions_in_targets]
                if kappa is None:
                    eff = effective_advantage(
                        *a.T, lambda_business=mult["business"], lambda_carbon=mult["carbon"]
                    )
                    loss = -clipped_surrogate(ratio, eff, clip_epsilon=eps).mean()
                else:
                    loss = -clipped_surrogate(ratio, a[:, 0], clip_epsilon=eps).mean()
                    # First-order change vs current policy; centering leaves estimate
                    # at the measured batch cost when ratio=1.
                    cost_change = ((ratio - 1)[:, None] * a[:, 1:]).mean(0)
                    loss = loss + kappa * torch.relu(cost_change + excess).sum()
                loss = loss + (values - goal[positions_in_targets]).square().mean(0).sum()
                loss = loss * (len(valid) / len(indices)) + rejection_loss
            else:
                loss = rejection_loss
            loss = loss + day_loss
            if battery is not None:
                exploration = torch.stack([
                    battery_reference_kl(policy.parameters_for(batch[i].state)[0],
                                         policy.base.log_std)
                    for i in indices
                ]).mean()
                loss = loss + battery["reference_kl_weight"] * exploration
            if not torch.isfinite(loss):
                raise ValueError("nonfinite joint PPO objective")
            opt.zero_grad()
            loss.backward()
            if any(not p.grad.isfinite().all() for p in policy.parameters() if p.grad is not None):
                raise ValueError("nonfinite joint PPO gradient")
            opt.step()
    if kappa is None and executed:
        lag.update(dict(zip(("business", "carbon"), signals[:, 1:].T, strict=True)))

"""Opt-in battery exploration and additive, long-return energy value learning.

The KL is a training regularizer on the latent battery Normal, not a reward,
raw-action likelihood, or entropy of the quantized action. Rollout probabilities
continue to use the unchanged float32 cell-mass implementation.
"""

import math
from dataclasses import replace

import numpy as np
import torch

from safe_rl_v2.models import compute_signal_gae

VERSION = "battery-learning-v2"


def probability_contract(mixture):
    return dict(
        probability_measure_version="float32-rne-battery-normal-mixture-cell-mass-v1",
        sampling_version="shared-normal-mixture-coin-float64-squash-once-float32-v1",
        battery_reference_mixture=mixture,
    )


def settings(training):
    options = training.get("battery_learning")
    if options is None:
        return None
    if (set(options) != {"version", "mode", "reference_kl_weight", "energy_lambda", "reference_mixture"}
            or options["version"] != VERSION or options["mode"] not in ("exploration", "energy")
            or not math.isfinite(options["reference_kl_weight"])
            or options["reference_kl_weight"] <= 0
            or not 0 < options["reference_mixture"] < 1
            or not 0 <= options["energy_lambda"] <= 1):
        raise ValueError("invalid battery learning configuration")
    return options


def configure(cfg, mode):
    """Explicit new-run opt-in; never mutate a cached/frozen source configuration."""
    from copy import deepcopy

    cfg = deepcopy(cfg)
    cfg["training"]["battery_learning"] = dict(
        version=VERSION, mode=mode, reference_kl_weight=0.01, energy_lambda=1.0,
        reference_mixture=0.2,
    )
    cfg["training"]["policy"]["policy_probability"] = probability_contract(0.2)
    settings(cfg["training"])
    return cfg


def battery_reference_kl(mean, log_std):
    """KL(N(mu_b, sigma_b) || N(0,1)); both charge and discharge retain support."""
    mu, log_s = mean[..., -1].double(), log_std[..., -1].double()
    return 0.5 * (mu.square() + (2 * log_s).exp() - 1 - 2 * log_s)


def split_energy_targets(batch, training):
    """Decompose the existing reward exactly; change only its energy estimator.

    V[0] learns reward minus metered energy points; V[4] learns those points.
    Same gamma, independent lambda. Add advantages at the original unit weight.
    Future *realized rewards* are training labels, never policy observations.
    """
    from safe_rl_v2.ranked_learning import _executed_targets

    options = settings(training)
    if options is None or options["mode"] != "energy":
        raise ValueError("energy targets require explicit energy learning mode")
    if any(t.energy_reward is None or not math.isfinite(t.energy_reward)
           or t.values.shape != (5,) for t in batch):
        raise ValueError("missing energy reward or versioned five-head values")
    if not batch[-1].terminal and batch[-1].bootstrap_on_truncation is None:
        raise ValueError("energy trajectory needs an explicit final bootstrap or terminal")
    residual = [replace(t, signals=(t.signals[0] - t.energy_reward, *t.signals[1:]))
                for t in batch]
    adv, goal, _, _ = _executed_targets(residual, training)
    values = np.array([float(t.values[4]) for t in batch])
    after = np.roll(values, -1)
    for i, t in enumerate(batch):
        if t.terminal:
            after[i] = 0.
        elif t.bootstrap_on_truncation is not None:
            if t.bootstrap_on_truncation.shape != (5,):
                raise ValueError("energy bootstrap requires five-head values")
            after[i] = float(t.bootstrap_on_truncation[4])
    energy_adv, energy_goal = compute_signal_gae(
        [t.energy_reward for t in batch], values, after,
        terminated=[t.terminal for t in batch],
        truncated=[t.bootstrap_on_truncation is not None for t in batch],
        gamma=training["ppo"]["gamma_per_step"], lam=options["energy_lambda"],
    )
    adv[:, 0] += torch.as_tensor(energy_adv)
    return adv, torch.cat([goal, torch.as_tensor(energy_goal)[:, None]], dim=1)

"""M5.4 / M5.1b 策略网络：actor（obs → 21 维**有界** raw 动作）+ critic（obs → 3 套 value）。

raw 动作空间与 `envs/idc_price_env.py` 完全一致：前 `action_dim-1` 维计算强度 ∈ [0,1]，
末维有符号储能 ∈ [-1,1]（负充电、正放电）。

采样用 tanh-squash：`u ~ Normal(mean, std)`，`raw = squash(u)`。
用户批准 P2（2026-10-24）：raw 为 float32 数值，概率为舍入单元质量。
`old_raw_log_prob` 一律由 `evaluate_raw_actions()` 从**最终 raw 动作**重算，
因此概率记录永远对应真正落库的 `raw_action`——**禁止**先 clip 再沿用 clip 前的概率。

本卡（M5.1b）不实现 PPO ratio/clip、GAE、actor loss、熵项或乘子更新。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from safe_rl_v2.policy_probability import (
    PROBABILITY_MEASURE_VERSION,
    SAMPLING_VERSION,
    quantized_log_mass,
)


def raw_action_bounds(action_dim: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """返回 (low, high)：前 action_dim-1 维 [0,1]，末维 [-1,1]。"""
    low = np.concatenate(
        [np.zeros(action_dim - 1, dtype=np.float32), np.array([-1.0], dtype=np.float32)]
    )
    high = np.ones(action_dim, dtype=np.float32)
    return low, high


def _sample_pre_squash(
    mean: torch.Tensor, std: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    """从 N(mean, std) 采样。给定 `generator` 时**只**消耗该 generator。

    不使用 `torch.manual_seed`：全局 RNG 状态属于调用方，本模块不得改动。
    """
    expanded = std.expand_as(mean)
    if generator is None:
        return torch.normal(mean, expanded)
    return torch.normal(mean, expanded, generator=generator)


def _squash(u: torch.Tensor, action_dim: int) -> torch.Tensor:
    """Stable binary64 transform, then one RNE binary32 rounding; no clipping."""
    u = u.double()
    if not bool(torch.isfinite(u).all()):
        raise ValueError('Normal sample must be finite')
    compute = torch.sigmoid(2. * u[..., : action_dim - 1])
    storage = torch.tanh(u[..., action_dim - 1 :])
    return torch.cat([compute, storage], dim=-1).float().detach()


class SafePPOPolicy(nn.Module):
    probability_measure_version = PROBABILITY_MEASURE_VERSION
    sampling_version = SAMPLING_VERSION

    def __init__(self, obs_dim: int, action_dim: int = 21, hidden: int = 64) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, action_dim)
        )
        self.critic = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, 3))
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(obs), self.critic(obs)

    def act(
        self, obs: torch.Tensor, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """采样**有界** raw 动作，并返回与**该最终动作**严格对应的 log-prob。

        `generator` 给定时采样只消耗该 generator，全局 Torch RNG 不受影响。
        """
        mean, values = self.forward(obs)
        scale = self.log_std.double().exp()
        if (not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(scale).all())
                or bool((scale <= 0).any())):
            raise ValueError('Normal mean/scale must be finite with positive representable scale')
        u = _sample_pre_squash(mean.double(), scale, generator)
        raw_action = _squash(u, self.action_dim)
        # 概率从最终 raw 动作重算：与 evaluate_raw_actions 同路径，故二者恒等
        log_prob = self.evaluate_raw_actions(obs, raw_action)
        return raw_action, log_prob, values

    def evaluate_raw_actions(self, obs: torch.Tensor, raw_action) -> torch.Tensor:
        """给定 raw 动作重算 log-prob；`act()` 对同一样本返回同一数值。"""
        mean, _ = self.forward(obs)
        return quantized_log_mass(mean, self.log_std, raw_action)

    def act_mean(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return mean

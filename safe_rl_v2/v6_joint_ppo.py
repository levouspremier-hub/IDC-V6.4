"""Component-wise on-policy PPO for joint task and storage decisions in PV60."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from safe_rl_v2.compute_shift_policy import REGIMES, ComputeShiftPolicy, compute_context
from safe_rl_v2.grid_pv_learning import optimizers as base_optimizers
from safe_rl_v2.grid_pv_learning import validate
from safe_rl_v2.ppo_objective import clipped_surrogate
from safe_rl_v2.pv_context_policy import SolarFollowingPolicy
from safe_rl_v2.ranked_policy import order_logprob
from safe_rl_v2.storage_wait_policy import FEATURES, opportunity

PROTOCOL = "pv60-joint-factor-ppo-v1"
SETTINGS = {
    "protocol": PROTOCOL,
    "calibrated_fraction": 0.20,
    "compute_probability_floor": 0.01,
    "compute_reverse_kl_weight": 0.01,
    "factor_kl_stop": 0.03,
}


def compute_law(logits, flexible):
    """Retain support where a deferrable job has observable slack.

    Logits inside the protected simplex have their ordinary softmax law.
    The reverse KL in the optimizer also acts on the pre-floor logits, so a
    saturated option still has a restoring gradient when its sampling floor binds.
    """
    raw = logits.double().log_softmax(0)
    if not flexible:
        return raw
    floor = SETTINGS["compute_probability_floor"]
    mass = raw.exp()
    if mass.min() >= floor:
        return raw
    excess = (mass - floor).clamp_min(0)
    return (floor + (1.0 - len(mass) * floor) * excess / excess.sum()).log()


def _row_mask(rows, count, device):
    if rows is None:
        return torch.ones(count, dtype=torch.bool, device=device)
    result = torch.as_tensor(rows, device=device)
    if result.dtype != torch.bool or result.shape != (count,):
        raise ValueError("calibration row masks must contain one boolean per context")
    return result


class JointPPOPolicy(ComputeShiftPolicy):
    """Three compute levels, six conditional storage actions, and a task permutation."""

    raw_probability_contract = {
        "probability_measure_version": "pv60-factor-categorical-conditional-pl-v1",
        "sampling_version": "pv60-factor-sampled-compute-storage-order-v1",
        "battery_reference_mixture": 0.0,
    }

    def __init__(self):
        super().__init__()
        self.storage_opportunity_weights = nn.Parameter(
            torch.zeros(6, FEATURES, dtype=torch.float64)
        )
        self.register_buffer("weak_calibration_applied", torch.tensor(False))

    @torch.no_grad()
    def initialize_weak_calibration(self, calibrated, *, compute_rows=None, storage_rows=None):
        """Initialize accepted rows with a probability mixture and keep all heads trainable."""
        if self.weak_calibration_applied:
            raise ValueError("weak calibration was already applied")
        if not isinstance(calibrated, ComputeShiftPolicy) or int(
            getattr(calibrated, "n_examples", 0)
        ):
            raise ValueError(
                "calibration requires fresh compute/storage preferences without waiting exemplars"
            )
        if (
            self.base.actor[-1].weight.count_nonzero()
            or self.compute_bias.count_nonzero()
            or self.compute_weights.count_nonzero()
            or self.storage_opportunity_weights.count_nonzero()
        ):
            raise ValueError("weak calibration requires an untrained policy")
        target_params = dict(self.named_parameters())
        for name, value in calibrated.named_parameters():
            if name not in ("compute_bias", "storage_logits") and not torch.equal(
                value, target_params[name]
            ):
                raise ValueError(f"calibration changed the original parameters: {name}")
        cmask = _row_mask(compute_rows, len(self.compute_bias), self.compute_bias.device)
        bmask = _row_mask(storage_rows, len(self.storage_logits), self.storage_logits.device)
        fraction = SETTINGS["calibrated_fraction"]
        base = self.base.actor[-1].bias[:3].double()
        proposal = (base + calibrated.compute_bias.double()).softmax(-1)
        compute = torch.lerp(base.softmax(0).expand_as(proposal), proposal, fraction).log()
        battery = torch.lerp(
            self.storage_logits.double().softmax(-1),
            calibrated.storage_logits.double().softmax(-1),
            fraction,
        ).log()
        if not torch.isfinite(compute).all() or not torch.isfinite(battery).all():
            raise ValueError("nonfinite calibration preference")
        self.compute_bias[cmask] = (compute - base.log_softmax(0))[cmask].to(self.compute_bias)
        self.storage_logits[bmask] = battery[bmask].to(self.storage_logits)
        self.weak_calibration_applied.fill_(True)

    def decision(self, state):
        parent, values, scores = SolarFollowingPolicy.parameters_for(self, state)
        regime, features = compute_context(state)
        flexible = bool(features[0] > 0)
        compute = parent[:3].double() + self.compute_bias[regime] + self.compute_weights @ features
        conditional = (
            parent[3:].reshape(3, 6).double()
            + opportunity(state) @ self.storage_opportunity_weights.T
        )
        log_compute = compute_law(compute, flexible)
        logits = torch.cat((log_compute, conditional.flatten()))
        return logits, values, scores, compute, flexible, regime

    def parameters_for(self, state):
        logits, values, scores, *_ = self.decision(state)
        return logits, values, scores


def optimizers(policy, cfg):
    actor, critic = base_optimizers(policy, cfg)
    actor.add_param_group(
        {
            "params": [
                policy.compute_bias,
                policy.compute_weights,
                policy.storage_opportunity_weights,
            ]
        }
    )
    return actor, critic


@dataclass
class Decision:
    selected: torch.Tensor
    compute: torch.Tensor
    battery: torch.Tensor
    native_compute: torch.Tensor
    flexible: bool
    regime: int
    compute_index: int
    battery_index: int


def _decision(policy, item):
    logits, _, scores, native, flexible, regime = policy.decision(item.state)
    # Use the same normalizations and support validation as act/evaluate.
    compute_lp, battery_lp = policy.components(logits, item.raw)
    rank_lp = (
        order_logprob(scores, item.order) if item.order is not None else compute_lp.new_zeros(())
    )
    ci = int((policy.compute_support == item.raw[0]).nonzero().item())
    bi = int((policy.battery_support == item.raw[-1]).nonzero().item())
    return Decision(
        torch.stack((compute_lp, battery_lp, rank_lp)),
        logits[:3].log_softmax(0),
        logits[3:].reshape(3, 6)[ci].log_softmax(0),
        native.log_softmax(0),
        flexible,
        regime,
        ci,
        bi,
    )


def _stratified_batches(strata, shuffle):
    """Shuffle within regimes and visit every main-trajectory row exactly once per epoch."""
    groups = [[] for _ in range(min(4, len(strata)))]
    cursor = 0
    for regime in range(len(REGIMES)):
        indices = [i for i, value in enumerate(strata) if value == regime]
        for j in torch.randperm(len(indices), generator=shuffle).tolist():
            groups[cursor].append(indices[j])
            cursor = (cursor + 1) % len(groups)
    return groups


def _credit_advantage(scores, old_log_law, action):
    q = torch.as_tensor(scores, dtype=old_log_law.dtype, device=old_log_law.device).detach()
    if q.shape != old_log_law.shape or not torch.isfinite(q).all():
        raise ValueError("paired credit requires finite returns for the complete action support")
    return q[action] - old_log_law.exp() @ q


def _actor_targets(batch, old, advantages, credit):
    # The ordinary joint economic return remains the fallback on unmeasured states.
    joint = (advantages[:, 0] + advantages[:, 4]).double().detach()
    scale = joint.std(unbiased=False).clamp_min(1e-6)
    targets = (joint - joint.mean()).unsqueeze(1).repeat(1, 3)
    available = [0, 0]
    for slot, entry in credit.items():
        if not isinstance(slot, int) or not 0 <= slot < len(batch):
            raise ValueError("credit slot outside the on-policy main batch")
        x = old[slot]
        for factor, (name, law, action) in enumerate(
            [("compute", x.compute, x.compute_index), ("battery", x.battery, x.battery_index)]
        ):
            if entry.get("sampled_" + name, action) != action:
                raise ValueError("credit branch disagrees with sampled raw action")
            scores = entry.get(name + "_q")
            if scores is not None and (factor == 0 or batch[slot].battery_controllable):
                targets[slot, factor] = _credit_advantage(scores, law, action)
                available[factor] += 1
    return targets / scale, scale, available


def update_actor(batch, policy, opt, shuffle, cfg, adv, *, credit=None):
    """Optimize sampled categorical factors; counterfactual rollouts are never actor rows."""
    validate(cfg)
    if not batch or not isinstance(policy, JointPPOPolicy) or adv.shape != (len(batch), 5):
        raise ValueError("expected a versioned joint policy and aligned five-head main advantages")
    if cfg["training"].get("joint_factor_ppo", SETTINGS) != SETTINGS:
        raise ValueError("unrecognized factor PPO settings")
    credit = {} if credit is None else credit
    with torch.no_grad():
        old = [_decision(policy, item) for item in batch]
        old_lps = torch.stack([x.selected for x in old])
        joint_lp = old_lps[:, 0] + old_lps[:, 1] + old_lps[:, 2]
        if not torch.equal(joint_lp, torch.stack([t.old_logp for t in batch])):
            raise ValueError("main sampled raw joint log probability failed replay")
        if any(t.old_battery_logp is None for t in batch) or not torch.equal(
            old_lps[:, 1], torch.stack([t.old_battery_logp for t in batch])
        ):
            raise ValueError("old conditional battery probability failed replay")
        target, scale, credited = _actor_targets(batch, old, adv, credit)
    battery_control = torch.tensor([t.battery_controllable for t in batch], dtype=torch.bool)
    active = torch.ones_like(old_lps, dtype=torch.bool)
    active[:, 1] = battery_control
    active[:, 2] = torch.tensor([t.order is not None and len(t.order) > 1 for t in batch])
    business = (adv[:, 1] - adv[:, 1].mean()).detach()
    excess = sum(t.signals[1] for t in batch) / len(batch)
    eps = cfg["training"]["ppo"]["clip_epsilon"]
    params = [p for g in opt.param_groups for p in g["params"]]
    strata = [x.regime for x in old]
    updates = 0
    for _ in range(cfg["training"]["sampling"]["epochs_per_batch"]):
        for ix in _stratified_batches(strata, shuffle):
            decisions = [_decision(policy, batch[i]) for i in ix]
            delta = torch.stack([x.selected for x in decisions]) - old_lps[ix]
            mask = active[ix]
            surrogate = clipped_surrogate(delta.exp(), target[ix], clip_epsilon=eps)
            loss = -(surrogate * mask).sum(dim=1).mean()
            joint_ratio = (delta * mask).sum(dim=1).exp()
            loss = loss + torch.relu(((joint_ratio - 1.0) * business[ix]).mean() + excess) / scale
            # An independent gradient on *native* logits remains useful even when the
            # executable probability floor is active and ordinary PPO cannot move a tail.
            reverse_kl = [
                -x.native_compute.mean() - math.log(3.0)
                for i, x in zip(ix, decisions, strict=True)
                if x.flexible and credit.get(i, {}).get("physical_compute_opportunity", True)
            ]
            if reverse_kl:
                loss = loss + SETTINGS["compute_reverse_kl_weight"] * torch.stack(reverse_kl).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite factor PPO loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            updates += 1
        with torch.no_grad():
            new = [_decision(policy, t) for t in batch]
            delta = torch.stack([x.selected for x in new]) - old_lps
            kl_samples = delta.expm1() - delta
            factor_kl = (kl_samples * active).sum(0) / active.sum(0).clamp_min(1)
            joint_change = (delta * active).sum(1)
            joint_kl = float((joint_change.expm1() - joint_change).mean())
        if max(joint_kl, float(factor_kl.max())) > SETTINGS["factor_kl_stop"]:
            break
    return dict(
        updates=updates,
        approx_kl=joint_kl,
        compute_kl=float(factor_kl[0]),
        battery_kl=float(factor_kl[1]),
        rank_kl=float(factor_kl[2]),
        compute_entropy=float(torch.stack([-(x.compute.exp() @ x.compute) for x in new]).mean()),
        battery_entropy=float(torch.stack([-(x.battery.exp() @ x.battery) for x in new]).mean()),
        compute_credit_slots=credited[0],
        battery_credit_slots=credited[1],
        compute_action_counts=torch.bincount(
            torch.tensor([x.compute_index for x in old]), minlength=3
        ).tolist(),
        advantage_std=float(scale),
        carbon_constraint_active=False,
        uncontrollable_battery_steps=int((~battery_control).sum()),
    )

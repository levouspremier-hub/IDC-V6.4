"""Conditional action credit for the fully announced, battery-only training probe."""
import torch

from safe_rl_v2.battery_refinement import (
    BatteryPolicy as R7Policy, configure as r7_config, entropy_coefficient, exploration_loss, features,
)
from safe_rl_v2.grid_pv_learning import validate
from safe_rl_v2.ppo_objective import clipped_surrogate


PROTOCOL = 'announced-battery-all-action-ppo-r8-v1'
MIN_RETURN_SCALE = 1e-6


def configure(source):
    cfg = r7_config(source)
    cfg['training']['control_learning'].update(
        protocol=PROTOCOL, advantage='metered Q minus frozen policy expectation at each visited state',
        action_credit_scale='old-policy conditional standard deviation',
        min_return_scale=MIN_RETURN_SCALE, estimation='all raw battery actions; publicly issued probe only',
    )
    return cfg


class BatteryPolicy(R7Policy):
    def __init__(self):
        super().__init__()
        self.register_buffer('battery_credit_version', torch.tensor(1))

    def battery_logits_from_features(self, inputs):
        return self.base.actor(inputs)[..., 3:]


def action_advantages(q, old_probability):
    # Subtract a reference before taking the mean to preserve exact zero for ties.
    delta = q - q[..., :1]
    centered = delta - (old_probability * delta).sum(-1, keepdim=True)
    scale = (old_probability * centered.square()).sum(-1, keepdim=True).sqrt()
    return centered / scale.clamp_min(MIN_RETURN_SCALE)


def expected_surrogate(new_logp, old_logp, advantages, epsilon):
    ratio = (new_logp - old_logp).exp()
    per_action = clipped_surrogate(ratio, advantages, clip_epsilon=epsilon)
    return (old_logp.exp() * per_action).sum(-1)


def update_battery_actor(batch, policy, opt, shuffle, cfg, q_values):
    """Exact expectation over the battery marginal of the frozen behavior policy."""
    validate(cfg)
    tr = cfg['training']
    if tr['control_learning']['protocol'] != PROTOCOL:
        raise ValueError('Expected the announced-probe action credit protocol')
    active = [i for i, sample in enumerate(batch) if sample.battery_controllable]
    if not active or q_values.shape != (len(batch), len(policy.battery_support)) or not q_values.isfinite().all():
        raise ValueError('Expected controllable probe states with complete metered returns')
    inputs = torch.stack([features(batch[i].state) for i in active])
    with torch.no_grad():
        old_logp = policy.battery_logits_from_features(inputs).double().log_softmax(-1)
        objective = action_advantages(q_values.detach()[active], old_logp.exp())
    coefficient = entropy_coefficient(cfg, int(policy.battery_learning_steps))
    updates = 0
    for _ in range(tr['sampling']['epochs_per_batch']):
        for ix in torch.randperm(len(active), generator=shuffle).tensor_split(4):
            if not ix.numel():
                continue
            logits = policy.battery_logits_from_features(inputs[ix])
            new_logp = logits.double().log_softmax(-1)
            loss = -expected_surrogate(new_logp, old_logp[ix], objective[ix], tr['ppo']['clip_epsilon']).mean()
            loss = loss + exploration_loss(logits, coefficient)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.base.actor.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            updates += 1
        with torch.no_grad():
            new_logp = policy.battery_logits_from_features(inputs).double().log_softmax(-1)
            kl = float((old_logp.exp() * (old_logp - new_logp)).sum(-1).mean())
        if kl > .03:
            break
    with torch.no_grad():
        probability = new_logp.exp()
        entropy = float(-(probability * new_logp).sum(-1).mean())
        hold = float(probability[:, policy.battery_support == 0.].mean())
        policy.battery_learning_steps.add_(len(batch))
    return dict(updates=updates, exact_battery_kl=kl, battery_entropy=entropy,
                battery_hold_probability=hold, battery_entropy_coefficient=coefficient,
                battery_learning_steps=int(policy.battery_learning_steps),
                uncontrollable_battery_steps=len(batch)-len(active))

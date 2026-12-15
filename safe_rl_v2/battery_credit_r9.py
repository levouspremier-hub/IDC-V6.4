"""Learn battery preferences from pairwise, physically settled action returns."""
import torch
from torch.nn import functional as F

from safe_rl_v2.battery_credit import BatteryPolicy as R8Policy, configure as r8_config
from safe_rl_v2.battery_refinement import entropy_coefficient, exploration_loss, features
from safe_rl_v2.grid_pv_learning import validate


PROTOCOL = 'announced-battery-pairwise-credit-r9-v1'
RETURN_TOLERANCE = 1e-6


def configure(source):
    cfg = r8_config(source)
    settings = cfg['training']['control_learning']
    for inherited in ('advantage', 'action_credit_scale', 'min_return_scale'):
        del settings[inherited]
    settings.update(protocol=PROTOCOL, battery_update='pairwise metered action-return policy improvement',
                    pair_weight='equal within each visited controllable state',
                    return_tolerance=RETURN_TOLERANCE)
    return cfg


class BatteryPolicy(R8Policy):
    def __init__(self):
        super().__init__()
        self.register_buffer('battery_pairwise_credit_version', torch.tensor(1))


def pairwise_loss(logits, q):
    """Average over distinguishable action pairs per state; ties have no gradient."""
    better = q.unsqueeze(-1) > q.unsqueeze(-2) + RETURN_TOLERANCE
    # For a pair (a, b) with Q(a)>Q(b), increase logit(a) relative to logit(b).
    worse_minus_better = logits.unsqueeze(-2) - logits.unsqueeze(-1)
    pair_costs = F.softplus(worse_minus_better) * better
    return (pair_costs.sum((-1, -2)) / better.sum((-1, -2)).clamp_min(1)).mean()


def update_battery_actor(batch, policy, opt, shuffle, cfg, q_values):
    return update_preferences(batch, policy, opt, shuffle, cfg, q_values, PROTOCOL, pairwise_loss)


def update_preferences(batch, policy, opt, shuffle, cfg, q_values, protocol, loss_function):
    validate(cfg)
    tr = cfg['training']
    if tr['control_learning']['protocol'] != protocol:
        raise ValueError('Unexpected metered battery learning protocol')
    active = [i for i, t in enumerate(batch) if t.battery_controllable]
    if not active or q_values.shape != (len(batch), len(policy.battery_support)) or not q_values.isfinite().all():
        raise ValueError('Expected complete frozen returns for controllable battery states')
    inputs = torch.stack([features(batch[i].state) for i in active])
    q = q_values.detach()[active]
    coefficient = entropy_coefficient(cfg, int(policy.battery_learning_steps))
    with torch.no_grad():
        old = policy.battery_logits_from_features(inputs).double().log_softmax(-1)
    updates = 0
    for _ in range(tr['sampling']['epochs_per_batch']):
        for ix in torch.randperm(len(active), generator=shuffle).tensor_split(4):
            if not ix.numel():
                continue
            logits = policy.battery_logits_from_features(inputs[ix])
            loss = loss_function(logits.double(), q[ix]) + exploration_loss(logits, coefficient)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.base.actor.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            updates += 1
        with torch.no_grad():
            new = policy.battery_logits_from_features(inputs).double().log_softmax(-1)
            kl = float((old.exp() * (old - new)).sum(-1).mean())
        if kl > .03:
            break
    with torch.no_grad():
        probability = new.exp()
        policy.battery_learning_steps.add_(len(batch))
    return dict(updates=updates, exact_battery_kl=kl, battery_entropy=float(-(probability * new).sum(-1).mean()),
                battery_hold_probability=float(probability[:, policy.battery_support == 0.].mean()),
                battery_entropy_coefficient=coefficient, battery_learning_steps=int(policy.battery_learning_steps),
                uncontrollable_battery_steps=len(batch) - len(active))

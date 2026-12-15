"""Project a battery policy onto the best metered actions in each issued probe state."""
import torch

from safe_rl_v2.battery_credit import BatteryPolicy as R8Policy, configure as r8_config
from safe_rl_v2.battery_credit_r9 import RETURN_TOLERANCE, update_preferences


PROTOCOL = 'announced-battery-greedy-credit-r10-v1'


def configure(source):
    cfg = r8_config(source)
    settings = cfg['training']['control_learning']
    for inherited in ('advantage', 'action_credit_scale', 'min_return_scale'):
        del settings[inherited]
    settings.update(protocol=PROTOCOL, battery_update='cross entropy to the set of highest metered returns',
                    target_source='old-policy conditional metered Q, uniform over tied maxima',
                    return_tolerance=RETURN_TOLERANCE)
    return cfg


class BatteryPolicy(R8Policy):
    def __init__(self):
        super().__init__()
        self.register_buffer('battery_greedy_credit_version', torch.tensor(1))


def greedy_loss(logits, q):
    best = (q.amax(-1, keepdim=True) - q) <= RETURN_TOLERANCE
    count = best.sum(-1)
    identified = count < q.shape[-1]
    state_loss = -(best * logits.log_softmax(-1)).sum(-1) / count
    return (state_loss * identified).sum() / identified.sum().clamp_min(1)


def update_battery_actor(batch, policy, opt, shuffle, cfg, q_values):
    return update_preferences(batch, policy, opt, shuffle, cfg, q_values, PROTOCOL, greedy_loss)

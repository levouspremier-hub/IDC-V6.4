"""Battery action values measured with the same joint policy controlling subsequent slots."""
import torch

from envs.ranked_service_energy import BILL_POINTS_PER_SGD, CARBON_POINTS_PER_KG
from safe_rl_v2.coupled_dispatch_policy import joint_features
from safe_rl_v2.power_conditioned_order import ContinuingTaskOrder

LEVELS = (-.25, -.0625, 0., .0625, .25)
FEATURE_COUNT = 22
TEMPERATURE = .035


def action_features(state):
    """Shared slopes within each direction, conditional on sampled compute and available forecasts."""
    f = joint_features(state)
    cols = [f.new_ones(3), f[:, 0], f[:, 1], f[:, 2], f[:, 5], f[:, 8],
            f[:, 9], f[:, 10], f[:, 13], f[:, 14]]
    context = torch.stack(cols, dim=-1)
    power = f.new_tensor(LEVELS).abs() / .25
    scaled = context[:, None, :] * power[None, :, None]
    curved = power.square().expand(3, -1).unsqueeze(-1)
    block = torch.cat([scaled, curved], dim=-1)
    sign = f.new_tensor(LEVELS)
    return torch.cat([block * (sign < 0)[None, :, None], block * (sign > 0)[None, :, None]], dim=-1)


class OwnContinuationStorage(ContinuingTaskOrder):
    def __init__(self, count):
        super().__init__(count)
        # Columns predict paired six-day differences in SGD, kg and kWh relative to holding.
        self.register_buffer('outcome_weights', torch.zeros(FEATURE_COUNT, 3, dtype=torch.float64))
        self.register_buffer('replacement', torch.tensor(0., dtype=torch.float64))
        self.register_buffer('loss_price', torch.tensor(0., dtype=torch.float64))
        self.hold_control = False

    def parameters_for(self, state):
        logits, values, order = super().parameters_for(state)
        if self.hold_control:
            fixed = torch.full_like(logits[3:].reshape(3, 13), -torch.inf)
            fixed[:, self.battery_support == 0] = 0.
            return torch.cat([logits[:3], fixed.flatten()]), values, order
        if self.replacement.item() == 0:
            return logits, values, order
        predicted = action_features(state) @ self.outcome_weights
        cash, carbon, loss = predicted.unbind(-1)
        # The last term is an explicit turnover constraint. Cash includes wear and carbon includes losses already.
        score = -BILL_POINTS_PER_SGD * cash - CARBON_POINTS_PER_KG * carbon - self.loss_price * loss
        prior = score.new_tensor([.035, .09, .75, .09, .035])
        tested = (prior.log() + (score / TEMPERATURE).clamp(-8, 8)).softmax(-1)
        conditional = (1. - self.replacement) * logits[3:].reshape(3, 13).softmax(-1)
        for idx, level in enumerate(LEVELS):
            conditional[:, self.battery_support == level] += self.replacement * tested[:, idx:idx+1]
        return torch.cat([logits[:3], conditional.log().flatten()]), values, order

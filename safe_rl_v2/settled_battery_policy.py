"""Three state-dependent battery logit corrections fitted to whole-trajectory meters."""
import torch

from safe_rl_v2.conservative_joint_credit import ConservativePolicy
from safe_rl_v2.joint_metered_credit import credit_features


class SettledBatteryPolicy(ConservativePolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('storage_coefficients', torch.zeros(3, dtype=torch.float64))

    def storage_logits(self, x):
        levels = self.battery_support.double()
        active, price, inventory = self.storage_coefficients
        # x[3] is current minus mean remaining issued tariff in SGD/kWh;
        # x[11] is current inventory divided by physical capacity (100 kWh).
        spread = (x[..., 3] / .05).clamp(-3, 3)
        inventory_delta = (x[..., 11] - .5) / .4
        return active * (levels != 0) + (price * spread + inventory * inventory_delta)[..., None] * levels

    def parameters_for(self, state):
        logits, values, order = super().parameters_for(state)
        battery = logits[3:] + self.storage_logits(credit_features(state))
        return torch.cat((logits[:3], battery)), values, order

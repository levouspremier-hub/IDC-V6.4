"""Learn how strongly to preserve the frozen raw battery distribution in settled search."""
import torch

from safe_rl_v2.settled_battery_policy import SettledBatteryPolicy
from safe_rl_v2.joint_metered_credit import credit_features


class TemperedBatteryPolicy(SettledBatteryPolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('temperature_offset',torch.zeros((),dtype=torch.float64))

    def battery_logits(self,original,x):
        retained=(1+self.temperature_offset/4).clamp(0,1)
        return original*retained+self.storage_logits(x)

    def parameters_for(self,state):
        from safe_rl_v2.conservative_joint_credit import ConservativePolicy
        logits,values,order=ConservativePolicy.parameters_for(self,state)
        return torch.cat((logits[:3],self.battery_logits(logits[3:],credit_features(state)))),values,order

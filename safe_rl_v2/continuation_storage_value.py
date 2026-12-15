"""Estimate metered gains over holding inventory under alternative continuations."""
import torch
from torch import nn

from safe_rl_v2.joint_metered_credit import credit_features
from safe_rl_v2.tempered_battery_policy import TemperedBatteryPolicy


VALUE_SCALE = .01  # training unit in frozen bill/carbon points
TEMPERATURE = .005


def value_features(x):
    """Fixed physical scales; x contains only issued observations and current workload."""
    return torch.stack((x[...,0]/.2, x[...,1]/.05, x[...,2]/.05, x[...,3]/.05,
        (x[...,11]-.5)/.4, x[...,12], x[...,13], x[...,14], x[...,8], x[...,16]),dim=-1).clamp(-5,5)


class ContinuationStoragePolicy(TemperedBatteryPolicy):
    def __init__(self):
        super().__init__()
        for p in self.parameters():
            p.requires_grad_(False)
        self.inventory_value = nn.Linear(10,2,dtype=torch.float64)
        nn.init.zeros_(self.inventory_value.weight)
        nn.init.zeros_(self.inventory_value.bias)
        self.register_buffer('student_mass', torch.tensor(.5,dtype=torch.float64))
        self.register_buffer('student_prior', torch.tensor([.1,.8,.1],dtype=torch.float64))

    def advantages(self,x):
        values = self.inventory_value(value_features(x).double()) * VALUE_SCALE
        return torch.stack((values[...,0], torch.zeros_like(values[...,0]), values[...,1]),dim=-1)

    def distributions(self,parent_logits,x):
        q = self.advantages(x)
        student = (q/TEMPERATURE + self.student_prior.log()).softmax(-1)
        indices = [self.battery_support.tolist().index(v) for v in (-.5,0.,.5)]
        p = (1-self.student_mass) * parent_logits.double().softmax(-1)
        p = p.index_add(-1,torch.tensor(indices,device=p.device),self.student_mass*student)
        return p,student

    def parameters_for(self,state):
        logits, values, order = super().parameters_for(state)
        p,_ = self.distributions(logits[3:],credit_features(state))
        return torch.cat((logits[:3],p.log())),values,order

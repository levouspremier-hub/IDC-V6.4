"""Independent categorical residuals for real-IDC metered action credit."""
import torch
from torch import nn
from safe_rl_v2.battery_credit_r10 import BatteryPolicy
from safe_rl_v2.battery_refinement import features


class MeteredPolicy(BatteryPolicy):
    def __init__(self):
        super().__init__()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.compute_adjustment = self.head(3)
        self.battery_adjustment = self.head(len(self.battery_support))
        self.register_buffer('joint_metered_credit_version', torch.tensor(1))

    @staticmethod
    def head(size):
        layer=nn.Sequential(nn.Linear(22,32),nn.Tanh(),nn.Linear(32,size))
        nn.init.zeros_(layer[-1].weight)
        nn.init.zeros_(layer[-1].bias)
        return layer

    def parameters_for(self,state):
        logits,values,order=super().parameters_for(state)
        x=credit_features(state)
        return logits+torch.cat((self.compute_adjustment(x),self.battery_adjustment(x))),values,order


def credit_features(state):
    # Price channel scales and task fields are those of R7's frozen train contract.
    x=features(state)
    now=int(round(48*(1-float(state.obs[522]))))
    forecast=state.obs[136:520].reshape(8,48)
    price=state.obs[1]*4.5
    ahead=forecast[0,now:]*4.5
    tasks=state.tasks
    delay=tasks[(tasks[:,9]==0)&(tasks[:,8]>0)]
    work=delay[:,0].expm1()
    stats=state.obs.new_zeros(4) if len(delay)==0 else torch.stack((
        work.sum()/100, delay[:,8].min()/12, delay[:,8].mean()/12,
        delay[:,2].mean()))
    return torch.cat((torch.stack((price, price-ahead.min(), ahead.max()-price,
        price-ahead.mean(), forecast[5,now],forecast[3,now]*14,forecast[4,now]*10,
        state.obs[2],state.obs[3],state.obs[4],state.obs[5],state.obs[520],
        state.obs[522],state.obs[526],state.obs[528],x[-1],
        state.obs.new_tensor(len(tasks)/20),state.obs.new_tensor(len(delay)/20))),stats))


def targets(scores, valid, tolerance=1e-6):
    """Only compare fully delivered, SOC-matched branches; preserve ties."""
    eligible=valid.sum(-1)>=2
    best=scores.masked_fill(~valid,-torch.inf).amax(-1,keepdim=True)
    tied=valid & (best-scores<=tolerance)
    informative=eligible & ((valid & ~tied).any(-1))
    return tied/tied.sum(-1,keepdim=True).clamp_min(1),informative

"""Explicit common-compute action subspace, with exact raw cell probabilities.

Twenty equal compute commands are one random variable, not twenty independent
draws. This restricts per-group microallocation; task ordering remains learned.
The policy receives existing causal observations only and starts neutral.
"""
import math
import torch
from torch import nn
from safe_rl_v2.economic_learning import EconomicPolicy, configure as base_config
from safe_rl_v2.policy import _sample_pre_squash, _squash
from safe_rl_v2.ranked_policy import order_logprob
from safe_rl_v2.policy_probability import quantized_log_mass, quantized_log_mass_components

CONTRACT=dict(probability_measure_version='float32-rne-common-compute-battery-mixture-v1',
              sampling_version='two-normal-common-compute-repeat20-v1',battery_reference_mixture=.2)

def configure(cfg):
    cfg=base_config(cfg)
    cfg['training']['economic_learning']['actor']='common-compute-causal24-v1'
    cfg['training']['optimizer']['lr']=.0003
    cfg['training']['policy']['policy_probability']=CONTRACT.copy()
    return cfg

class CoordinatedEconomicPolicy(EconomicPolicy):
    raw_probability_contract=CONTRACT

    def __init__(self):
        super().__init__()
        self.base.actor=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.base.actor[-1].weight);nn.init.zeros_(self.base.actor[-1].bias)
        self.base.log_std=nn.Parameter(torch.tensor([math.log(1.2),math.log(.6)]))
        self.register_buffer('coordinated_version',torch.tensor(1))

    def parameters_for(self,state):
        if state.obs.shape!=(528,):raise ValueError('coordinated policy requires versioned 528 context')
        h=self.encoder(state.tasks);context=self.context(state.obs)
        scores=self.score(torch.tanh(h+context)).flatten()
        pool=h.mean(0) if len(h) else context.new_zeros(64)
        vf=torch.cat([state.obs,pool]).detach()
        values=torch.cat([head(vf) for head in self.value_heads])*self.value_scales
        values=values+torch.stack([values.new_tensor(0.)]*4+[state.obs[520]*2.])
        current=torch.cat([state.obs[:16],state.obs[520:528]])
        return self.base.actor(current),values,scores

    def continuous_logprob(self,mean,raw):
        if raw.shape!=(21,) or not torch.equal(raw[:20],raw[0].expand(20)):
            raise ValueError('raw action outside common-compute support')
        pair=raw[[0,20]]
        parts=quantized_log_mass_components(mean,self.base.log_std,pair)
        ref=quantized_log_mass(torch.zeros_like(mean[-1:]),torch.zeros_like(mean[-1:]),pair[-1:])
        return parts[0]+torch.logaddexp(math.log(.8)+parts[1],math.log(.2)+ref)

    @torch.no_grad()
    def act(self,state,rng,*,rank,deterministic=False):
        mean,values,scores=self.parameters_for(state)
        u=mean if deterministic else _sample_pre_squash(mean.double(),self.base.log_std.double().exp(),rng)
        if not deterministic and torch.rand((),generator=rng)<.2:
            u[-1]=(u[-1]-mean[-1].double())/self.base.log_std[-1].double().exp()
        pair=_squash(u,2);raw=torch.cat([pair[0].expand(20),pair[-1:]])
        order=None
        if rank:
            logits=scores.double()
            if not deterministic:logits=logits-torch.empty_like(logits).exponential_(generator=rng).log()
            order=tuple(logits.argsort(descending=True,stable=True).tolist())
        lp=self.continuous_logprob(mean,raw)
        if order is not None:lp=lp+order_logprob(scores,order)
        return raw,order,lp,values

"""Versioned economic PPO: explicit endpoint context and scaled independent critics.

Physical reward stays unchanged. Subtracting the exogenous due count from the
learning reward changes +1/-2 service scores into 0/-3, preserving the scheduling
objective for shared arrivals. Inventory value is an explicit fixed critic prior,
not a bonus, executed control rule, or future observation.
"""
from copy import deepcopy
from dataclasses import replace
import math
import numpy as np
import torch
from torch import nn

from safe_rl_v2.ranked_policy import RankedPolicy
from safe_rl_v2.policy import SafePPOPolicy
from safe_rl_v2.battery_learning import configure as battery_config, split_energy_targets, battery_reference_kl
from safe_rl_v2.ranked_learning import _executed_targets, Transition
from safe_rl_v2.ppo_objective import clipped_surrogate
from envs.ranked_scheduling_reward import configure as scheduling_config

PROTOCOL='economic-learning-v1'
VALUE_SCALES=(5.,10.,200.,1.,20.)  # Frozen physical/reward scales, never fitted to test days.
INVENTORY_POINTS_PER_KWH=.02


def configure(cfg):
    cfg=scheduling_config(battery_config(cfg,'energy'))
    cfg['training']['battery_learning']['energy_lambda']=.97
    cfg['training']['economic_learning']={'protocol':PROTOCOL,'observation': 'closing-context-528-v1','value_scales':list(VALUE_SCALES),'inventory_prior_points_per_kwh':INVENTORY_POINTS_PER_KWH,'remove_due_background':True,'actor_advantage':'joint-centered-standardized','max_gradient_norm':1.,'target_kl':.03}
    cfg['training']['optimizer']['lr']=.0001
    return cfg


class EconomicPolicy(RankedPolicy):
    economic_learning=True
    def __init__(self):
        super().__init__(v3=True,dispatch=True,service_mode=True,energy_value=True,battery_exploration=.2)
        self.context=nn.Linear(528,64)
        self.base=SafePPOPolicy(528+64)
        # Neutral initial mean; any economic state-dependent control must be learned.
        nn.init.zeros_(self.base.actor[-1].weight);nn.init.zeros_(self.base.actor[-1].bias)
        nn.init.zeros_(self.score.weight);nn.init.zeros_(self.score.bias)
        with torch.no_grad():
            self.base.log_std[:-1].fill_(math.log(.4));self.base.log_std[-1].fill_(math.log(.6))
        del self.base.critic
        del self.day_value
        del self.energy_value
        self.value_heads=nn.ModuleList([
            nn.Sequential(nn.Linear(592,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1)) for _ in range(5)])
        for head in self.value_heads:
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        self.register_buffer('economic_version',torch.tensor(1))
        self.register_buffer('value_scales',torch.tensor(VALUE_SCALES))

    def parameters_for(self,state):
        if state.obs.shape!=(528,):raise ValueError('economic policy requires versioned 528-dimensional context')
        h=self.encoder(state.tasks);context=self.context(state.obs)
        scores=self.score(torch.tanh(h+context)).flatten()
        pool=h.mean(0) if len(h) else context.new_zeros(64)
        features=torch.cat([state.obs,pool])
        mean=self.base.actor(features)
        # Value fitting cannot silently change actor/task ranking via the pooled encoder.
        vf=features.detach()
        values=torch.cat([head(vf) for head in self.value_heads])*self.value_scales
        prior=values.new_zeros(5);prior[4]=state.obs[520]*100*INVENTORY_POINTS_PER_KWH
        return mean,values+prior,scores


def learning_batch(batch):
    if any(not isinstance(t,Transition) or not math.isfinite(t.due_background) or t.due_background<0 for t in batch):
        raise ValueError('economic update requires complete valid raw transitions')
    return [replace(t,signals=(t.signals[0]-t.due_background,*t.signals[1:])) for t in batch]


def update(batch,policy,opt,shuffle,cfg,*,daily):
    tr=cfg['training'];options=tr['economic_learning']
    if options['protocol']!=PROTOCOL or not policy.economic_learning:raise ValueError('economic protocol mismatch')
    learned=learning_batch(batch)
    adv,goal=split_energy_targets(learned,tr)
    _,_,excess,_=_executed_targets(learned,tr)
    raw_adv=adv[:,0].clone();scale=raw_adv.std(unbiased=False).clamp_min(1e-6)
    actor_adv=(raw_adv-raw_adv.mean())/scale
    cost_adv=adv[:,1:]-adv[:,1:].mean(0)
    old=torch.stack([t.old_logp for t in batch]).detach()
    eps=tr['ppo']['clip_epsilon'];updates=0;metrics={};norms=[]
    day_adv,day_targets,day_multiplier,date_count=daily
    for epoch in range(tr['sampling']['epochs_per_batch']):
        for ix in torch.randperm(len(batch),generator=shuffle).tensor_split(4):
            lp,values=map(torch.stack,zip(*[policy.evaluate(batch[i].state,batch[i].raw,batch[i].order) for i in ix],strict=True))
            ratio=(lp-old[ix]).exp()
            actor=-clipped_surrogate(ratio,actor_adv[ix],clip_epsilon=eps).mean()
            constraints=torch.relu(((ratio-1)[:,None]*cost_adv[ix]).mean(0)+excess).sum()/scale
            actor=actor-day_multiplier*clipped_surrogate(ratio,-day_adv[ix],clip_epsilon=eps).mean()*len(batch)/date_count/scale
            targets=torch.cat([goal[ix,:3],day_targets[ix,None],goal[ix,3:]],dim=1)
            critic=((values-targets)/policy.value_scales).square().mean(0).sum()
            regularizer=torch.stack([battery_reference_kl(policy.parameters_for(batch[i].state)[0],policy.base.log_std) for i in ix]).mean()*.01
            loss=actor+constraints+.5*critic+regularizer
            if not torch.isfinite(loss):raise ValueError('nonfinite economic PPO loss')
            opt.zero_grad();loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),options['max_gradient_norm'],error_if_nonfinite=True)
            opt.step();updates+=1;norms.append(float(norm))
        with torch.no_grad():
            lr=torch.stack([policy.evaluate(t.state,t.raw,t.order)[0]-t.old_logp for t in batch]);ratio=lr.exp()
            kl=float((ratio-1-lr).mean());clip=float(((ratio<1-eps)|(ratio>1+eps)).float().mean())
        if kl>options['target_kl']:break
    metrics.update(updates=updates,approx_kl=kl,clip_fraction=clip,actor_adv_std=float(scale),actor_adv_mean_before_center=float(raw_adv.mean()),critic_loss=float(critic.detach()),max_gradient_norm=max(norms))
    return metrics

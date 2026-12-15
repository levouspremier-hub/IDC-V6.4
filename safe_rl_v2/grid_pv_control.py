"""R4 categorical safe PPO: explicit hold, identical deployment and training law.

Raw actions remain the 21-dimensional original commands. Learning marginalizes
only a battery variable whose entire support is overridden at the current state;
the original raw joint likelihood is never overwritten in the transition.
"""
import torch
from torch import nn
from safe_rl_v2.grid_pv_learning import GridPVPolicy,configure as previous_config,validate
from safe_rl_v2.ppo_objective import clipped_surrogate
from safe_rl_v2.ranked_policy import order_logprob

PROTOCOL='grid-pv-control-r4-v1'
CONTRACT=dict(probability_measure_version='categorical-common-compute-battery-pl-v1',
              sampling_version='categorical-compute-battery-pl-v1',battery_reference_mixture=0.)


def configure(source):
    cfg=previous_config(source);tr=cfg['training']
    tr['control_learning']=dict(protocol=PROTOCOL,compute_support=[0.,.5,1.],battery_support=[-1.,-.5,0.,.5,1.],
        initial_compute_probability=[.1,.8,.1],initial_battery_probability=[.025,.075,.8,.075,.025],
        nuisance_probability='conditional battery marginalization; original joint logp retained',
        forecast_charge_margin=.5)
    tr['inventory_control']='causal-corridor-v1';tr['execution_policy']='same-sampled-policy-v1'
    tr['policy']['policy_probability']=CONTRACT.copy()
    tr['battery_learning'].update(reference_mixture=0.,reference_kl_weight=0.)
    tr['economic_learning'].update(actor='categorical-common-compute-causal57-v1')
    tr['battery_diagnostics']=False
    return cfg


class ControlPolicy(GridPVPolicy):
    raw_probability_contract=CONTRACT
    def __init__(self):
        super().__init__()
        self.base.actor=nn.Sequential(nn.Linear(57,64),nn.SiLU(),nn.Linear(64,8))
        nn.init.zeros_(self.base.actor[-1].weight)
        with torch.no_grad():
            self.base.actor[-1].bias.copy_(torch.tensor([.1,.8,.1,.025,.075,.8,.075,.025]).log())
        self.base.log_std.requires_grad_(False)
        self.battery_exploration=0.
        self.grid_pv_version.fill_(4)
        self.register_buffer('control_version',torch.tensor(4))
        self.register_buffer('compute_support',torch.tensor([0.,.5,1.]))
        self.register_buffer('battery_support',torch.tensor([-1.,-.5,0.,.5,1.]))

    def components(self,logits,raw):
        if raw.shape!=(21,) or not torch.equal(raw[:20],raw[0].expand(20)):
            raise ValueError('raw action outside categorical common-compute support')
        ci=torch.nonzero(self.compute_support==raw[0]).flatten()
        bi=torch.nonzero(self.battery_support==raw[-1]).flatten()
        if len(ci)!=1 or len(bi)!=1:raise ValueError('raw action outside categorical support')
        return logits[:3].double().log_softmax(0)[ci[0]],logits[3:].double().log_softmax(0)[bi[0]]

    def continuous_logprob(self,logits,raw):
        compute,battery=self.components(logits,raw)
        return compute+battery

    def battery_logprob(self,state,raw):
        return self.components(self.parameters_for(state)[0],raw)[1]

    @torch.no_grad()
    def act(self,state,rng,*,rank,deterministic=False):
        if deterministic or rng is None:raise ValueError('R4 uses the same explicitly seeded sampled policy everywhere')
        logits,values,scores=self.parameters_for(state)
        ci=torch.multinomial(logits[:3].double().softmax(0),1,generator=rng)[0]
        bi=torch.multinomial(logits[3:].double().softmax(0),1,generator=rng)[0]
        raw=torch.cat([self.compute_support[ci].expand(20),self.battery_support[bi:bi+1]])
        order=None
        if rank:
            order=tuple((scores.double()-torch.empty_like(scores.double()).exponential_(generator=rng).log()).argsort(descending=True,stable=True).tolist())
        lp=self.continuous_logprob(logits,raw)
        if order is not None:lp=lp+order_logprob(scores,order)
        return raw,order,lp,values


def learning_logp(policy,t):
    full=policy.evaluate(t.state,t.raw,t.order)[0]
    if t.old_battery_logp is None:raise ValueError('R4 requires the original raw battery log probability')
    if t.battery_controllable:return full,t.old_logp
    return full-policy.battery_logprob(t.state,t.raw),t.old_logp-t.old_battery_logp


def update_actor(batch,policy,opt,shuffle,cfg,adv):
    validate(cfg)
    if cfg['training']['control_learning']['protocol']!=PROTOCOL:raise ValueError('wrong R4 control protocol')
    total=adv[:,0]+adv[:,4];scale=total.std(unbiased=False).clamp_min(1e-6)
    objective=(total-total.mean())/scale;business=adv[:,1]-adv[:,1].mean()
    excess=sum(t.signals[1] for t in batch)/len(batch)
    eps=cfg['training']['ppo']['clip_epsilon'];params=[p for g in opt.param_groups for p in g['params']]
    updates=0
    for _ in range(cfg['training']['sampling']['epochs_per_batch']):
        for ix in torch.randperm(len(batch),generator=shuffle).tensor_split(4):
            pairs=[learning_logp(policy,batch[i]) for i in ix]
            lp,old=map(torch.stack,zip(*pairs,strict=True));ratio=(lp-old.detach()).exp()
            loss=-clipped_surrogate(ratio,objective[ix],clip_epsilon=eps).mean()
            loss=loss+torch.relu(((ratio-1)*business[ix]).mean()+excess)/scale
            if cfg['training'].get('solar_action_credit'):
                from safe_rl_v2.solar_action_credit import opportunity_loss
                loss = loss + opportunity_loss(policy,batch,ix)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();updates+=1
        with torch.no_grad():
            lr=torch.stack([a-b for a,b in (learning_logp(policy,t) for t in batch)])
            kl=float((lr.exp()-1-lr).mean())
        if kl>.03:break
    return dict(updates=updates,approx_kl=kl,advantage_std=float(scale),carbon_constraint_active=False,
                uncontrollable_battery_steps=sum(not t.battery_controllable for t in batch))

"""R7 candidate: finer storage actions, ordered forecasts and battery entropy.

No rule labels, future truth, altered meters, or forced exploration mixture.
R4 stays frozen. The current action's exact categorical mass remains in PPO.
"""
import torch
from torch import nn
from safe_rl_v2.grid_pv_control import ControlPolicy, configure as r4_config, learning_logp
from safe_rl_v2.grid_pv_learning import control_features, validate
from safe_rl_v2.ppo_objective import clipped_surrogate

PROTOCOL = 'grid-pv-battery-refinement-r7-v2'
SUPPORT = [-1.,-.5,-.25,-.125,-.0625,-.03125,0.,.03125,.0625,.125,.25,.5,1.]
PRIOR = [.003125,.003125,.00625,.0125,.025,.05,.8,.05,.025,.0125,.00625,.003125,.003125]
FEATURE_DIM = 57 + 6*48 + 48 + 2
CONTRACT = dict(probability_measure_version='categorical-fine-battery-pl-v1',
                sampling_version='categorical-compute-fine-battery-pl-v1',
                battery_reference_mixture=0.)


def configure(source):
    cfg=r4_config(source);tr=cfg['training']
    tr['control_learning'].update(protocol=PROTOCOL,battery_support=SUPPORT.copy(),
        initial_battery_probability=PRIOR.copy(),battery_entropy_coefficient=.01,
        battery_entropy_anneal_steps=212*48,
        inventory_features='target-deviation-over-10kwh-and-tanh-over-1kwh-v1',
        entropy_scope='controllable battery only; optimization regularizer, not metered reward',
        forecast_features='ordered-visible-relative-six-channel-48-v1',
        forecast_scaling=[4.5,1.,1.,350.9073696124661/25.,262.3178613166015/25.,1.])
    tr['policy']['policy_probability']=CONTRACT.copy()
    tr['economic_learning']['actor']='ordered-forecast-fine-battery-r7-v2'
    return cfg


def features(state):
    base=control_features(state)
    step=int(round(48*(1-float(state.obs[522]))))
    # Explicit relative time and availability. Never wrap yesterday's slots into
    # tomorrow; all entries originate in the existing issued observation window.
    f=state.obs[136:520].reshape(8,48)[:6,step:]
    ordered=state.obs.new_zeros(6,48);ordered[:,:48-step]=f
    # Frozen source reference -> fixed physical scale, identical for every day.
    # No data-dependent/test-date normalization or changes to shared observations.
    scale=state.obs.new_tensor([4.5,1.,1.,350.9073696124661/25.,262.3178613166015/25.,1.])
    ordered=ordered*scale[:,None]
    mask=state.obs.new_zeros(48);mask[:48-step]=1.
    deviation_kwh=100.*(state.obs[520]-state.obs[521])
    inventory=torch.stack([deviation_kwh/10.,torch.tanh(deviation_kwh)])
    return torch.cat([base,ordered.flatten(),mask,inventory])


class BatteryPolicy(ControlPolicy):
    raw_probability_contract=CONTRACT

    def __init__(self):
        super().__init__()
        self.base.actor=nn.Sequential(nn.Linear(FEATURE_DIM,64),nn.SiLU(),nn.Linear(64,3+len(SUPPORT)))
        nn.init.zeros_(self.base.actor[-1].weight)
        with torch.no_grad():self.base.actor[-1].bias.copy_(torch.tensor([.1,.8,.1]+PRIOR).log())
        self.context=nn.Linear(FEATURE_DIM,64)
        self.value_heads=nn.ModuleList([
            nn.Sequential(nn.Linear(FEATURE_DIM+64,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1)) for _ in range(5)])
        for head in self.value_heads:
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        self.battery_support=torch.tensor(SUPPORT)
        self.control_version.fill_(7)
        self.register_buffer('battery_refinement_version',torch.tensor(2))
        self.register_buffer('battery_learning_steps',torch.tensor(0,dtype=torch.int64))

    def parameters_for(self,state):
        x=features(state);h=self.encoder(state.tasks)
        scores=self.score(torch.tanh(h+self.context(x))).flatten()
        pool=h.mean(0) if len(h) else x.new_zeros(64)
        vf=torch.cat([x,pool]).detach()
        values=torch.cat([head(vf) for head in self.value_heads])*self.value_scales
        values=values+self.value_skip(state.obs[[520,528]].detach())*self.value_scales
        return self.base.actor(x),values,scores


def exploration_loss(logits,coefficient):
    """Negative entropy, not a reward payment for cycling or a sampling floor."""
    logp=logits.double().log_softmax(-1)
    return float(coefficient)*(logp.exp()*logp).sum(-1).mean()


def entropy_coefficient(cfg,steps):
    settings=cfg['training']['control_learning']
    end=settings['battery_entropy_anneal_steps']
    if end<=0 or steps<0:raise ValueError('invalid exploration schedule')
    return settings['battery_entropy_coefficient']*max(0.,1.-steps/end)


def battery_logits_at_action(policy, transition):
    logits = policy.parameters_for(transition.state)[0][3:]
    if logits.numel() == len(SUPPORT):
        return logits
    row, = torch.where(policy.compute_support == transition.raw[0])
    return logits.reshape(len(policy.compute_support), len(SUPPORT))[row.item()]


def update_actor(batch,policy,opt,shuffle,cfg,adv):
    validate(cfg)
    settings=cfg['training']['control_learning']
    if settings['protocol']!=PROTOCOL:raise ValueError('wrong R7 control protocol')
    total=adv[:,0]+adv[:,4];scale=total.std(unbiased=False).clamp_min(1e-6)
    objective=(total-total.mean())/scale;business=adv[:,1]-adv[:,1].mean()
    excess=sum(t.signals[1] for t in batch)/len(batch)
    eps=cfg['training']['ppo']['clip_epsilon'];params=[p for g in opt.param_groups for p in g['params']]
    coefficient=entropy_coefficient(cfg,int(policy.battery_learning_steps));updates=0
    if not 0<=coefficient<=.01:raise ValueError('unregistered entropy coefficient')
    for _ in range(cfg['training']['sampling']['epochs_per_batch']):
        for ix in torch.randperm(len(batch),generator=shuffle).tensor_split(4):
            pairs=[learning_logp(policy,batch[i]) for i in ix]
            lp,old=map(torch.stack,zip(*pairs,strict=True));ratio=(lp-old.detach()).exp()
            loss=-clipped_surrogate(ratio,objective[ix],clip_epsilon=eps).mean()
            loss=loss+torch.relu(((ratio-1)*business[ix]).mean()+excess)/scale
            logits=[battery_logits_at_action(policy,batch[i]) for i in ix if coefficient and batch[i].battery_controllable]
            if logits:loss=loss+exploration_loss(torch.stack(logits),coefficient)
            if cfg['training'].get('solar_action_credit'):
                from safe_rl_v2.solar_action_credit import opportunity_loss
                loss = loss + opportunity_loss(policy,batch,ix)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();updates+=1
        with torch.no_grad():
            lr=torch.stack([a-b for a,b in (learning_logp(policy,t) for t in batch)])
            kl=float((lr.exp()-1-lr).mean())
        if kl>.03:break
    with torch.no_grad():
        p=torch.stack([battery_logits_at_action(policy,t).double().softmax(0) for t in batch])
        entropy=float(-(p*p.log()).sum(1).mean())
        policy.battery_learning_steps.add_(len(batch))
    return dict(updates=updates,approx_kl=kl,advantage_std=float(scale),carbon_constraint_active=False,
                uncontrollable_battery_steps=sum(not t.battery_controllable for t in batch),
                battery_entropy=entropy,battery_hold_probability=float(p[:,SUPPORT.index(0.)].mean()),
                battery_entropy_coefficient=coefficient,battery_learning_steps=int(policy.battery_learning_steps))


def fit_critic(policy,opt,states,targets,*,pairs=(),steps=64):
    with torch.no_grad():
        encoded=[]
        for state in states:
            h=policy.encoder(state.tasks);pool=h.mean(0) if len(h) else state.obs.new_zeros(64)
            encoded.append(torch.cat([features(state),pool]))
        encoded=torch.stack(encoded)
        coordinates=torch.stack([s.obs[[520,528]] for s in states])
    def values():
        raw=torch.cat([head(encoded) for head in policy.value_heads],dim=1)+policy.value_skip(coordinates)
        return raw*policy.value_scales
    pair_scale=targets.new_tensor([1.,1.,30.,1.,3.])
    def error(v):
        if not pairs:return v.sum()*0.
        return torch.stack([((v[j]-v[i]-(targets[j]-targets[i]))/pair_scale).square().mean() for i,j in pairs]).mean()
    before=float(error(values()).detach())
    params=[*policy.value_heads.parameters(),*policy.value_skip.parameters()]
    for _ in range(steps):
        v=values()
        # Differential value is identifiable only up to a constant. Fit the
        # relative values, without chasing an unbounded undiscounted sum.
        residual=(v-v.mean(0))-(targets-targets.mean(0))
        loss=(residual/policy.value_scales).square().mean()+error(v)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    with torch.no_grad():
        v=values();after=float(error(v))
        mse=float((((v-v.mean(0))-(targets-targets.mean(0)))/policy.value_scales).square().mean())
    return dict(critic_steps=steps,critic_scaled_mse=mse,pair_error_before=before,pair_error_after=after)

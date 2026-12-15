"""R3: explicit metered objective, causal forecast control and full-sequence critics."""
import torch
from torch import nn
import numpy as np
from safe_rl_v2.models import compute_signal_gae
from safe_rl_v2.ppo_objective import clipped_surrogate
from safe_rl_v2.battery_learning import battery_reference_kl
from safe_rl_v2.coordinated_economic import CoordinatedEconomicPolicy, configure as prior_config
from envs.metered_economic_objective import PROTOCOL as OBJECTIVE

PROTOCOL='grid-pv-economic-r3-average-v1'


def configure(source):
    cfg=prior_config(source)
    tr=cfg['training']
    tr['economic_objective']=OBJECTIVE
    tr['economic_repair']={
        'protocol':PROTOCOL,
        'carbon_mode':'metered_objective',
        'legacy_carbon_budget':tr['budgets']['carbon_budget'],
        'carbon_reason':'Inherited cap is below the new scenario idle-load physical lower bound; retain metered carbon reward, no unachievable extra cap.',
        'return_protocol':'continuing-average-tdlambda1-inventory-pairs-v1',
        'average_rate':.1,
        'average_initialization':'previous frozen initial-policy four-day realized signals',
        'critic_identifiability':'fit state-value differences; constant offsets cancel at gamma=1',
        'sequence_days':4,
        'critic_lr':.003,
        'critic_steps':64,
        'value_scales':[5.,10.,40.,1.,5.],
        'energy_baseline':'current exogenous idle net purchase; actual meters unchanged',
    }
    tr['ppo']['gae_lambda']=1.
    tr['ppo']['gamma_per_step']=1.
    tr['battery_learning']['energy_lambda']=1.
    tr['budgets']['carbon_budget']=None
    tr['economic_learning'].update(protocol=PROTOCOL,observation='forecast-countdown-529-v1',
        actor='common-compute-causal57-v1',value_scales=tr['economic_repair']['value_scales'],
        inventory_prior_points_per_kwh=0.)
    validate(cfg)
    return cfg


def validate(cfg):
    tr=cfg['training'];opt=tr['economic_repair']
    if opt['protocol']!=PROTOCOL or tr.get('economic_objective')!=OBJECTIVE:
        raise ValueError('invalid R3 objective protocol')
    if opt['carbon_mode']!='metered_objective' or tr['budgets']['carbon_budget'] is not None:
        raise ValueError('R3 rejects inherited or hidden carbon constraints')
    if tr['budgets']['business_budget']!=0.:
        raise ValueError('R3 must retain zero business violation budget')
    if tr['ppo']['gamma_per_step']!=1.:
        raise ValueError('metered average objective must not discount future bills')


def control_features(state):
    if state.obs.shape!=(529,):
        raise ValueError('R3 requires versioned 529-dimensional observations')
    obs=state.obs
    step=int(round(48*(1-float(obs[522]))))
    if not 0<=step<48:
        raise ValueError('invalid physical step in R3 observation')
    forecasts=obs[136:520].reshape(8,48)
    near=forecasts[:,step:min(step+12,48)]
    far=forecasts[:,step:min(step+24,48)]
    # Only previously issued, visible forecasts; no actual future arrays.
    summary=torch.cat([near.mean(1),near.amin(1),near.amax(1),far.mean(1)])
    return torch.cat([obs[:16],obs[520:529],summary])


class GridPVPolicy(CoordinatedEconomicPolicy):
    def __init__(self):
        super().__init__()
        self.base.actor=nn.Sequential(nn.Linear(57,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.base.actor[-1].weight);nn.init.zeros_(self.base.actor[-1].bias)
        self.context=nn.Linear(57,64)
        self.value_heads=nn.ModuleList([
            nn.Sequential(nn.Linear(121,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1)) for _ in range(5)])
        for head in self.value_heads:
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        # Explicit state access, trained from actual four-day bootstrapped returns; no fixed SOC prior.
        self.value_skip=nn.Linear(2,5,bias=False);nn.init.zeros_(self.value_skip.weight)
        self.value_scales.copy_(torch.tensor([5.,10.,40.,1.,5.]))
        self.register_buffer('grid_pv_version',torch.tensor(3))

    def parameters_for(self,state):
        x=control_features(state)
        h=self.encoder(state.tasks);scores=self.score(torch.tanh(h+self.context(x))).flatten()
        pool=h.mean(0) if len(h) else x.new_zeros(64)
        vf=torch.cat([x,pool]).detach()
        values=torch.cat([head(vf) for head in self.value_heads])*self.value_scales
        values=values+self.value_skip(state.obs[[520,528]].detach())*self.value_scales
        return self.base.actor(x),values,scores


def learning_signals(batch):
    return np.array([[t.signals[0]-t.due_background-t.energy_reward,t.signals[1],
        t.signals[2]-t.carbon_baseline,0.,t.energy_reward-t.energy_baseline] for t in batch])


def return_targets(batch,cfg,*,average_signal=None):
    validate(cfg)
    if not batch or (not batch[-1].terminal and batch[-1].bootstrap_on_truncation is None):
        raise ValueError('R3 requires a real terminal or next-state bootstrap')
    if any(t.values.shape!=(5,) or t.energy_reward is None for t in batch):
        raise ValueError('R3 requires complete five-head transitions')
    signals=learning_signals(batch)
    if average_signal is not None:
        average_signal=np.asarray(average_signal,dtype=float)
        if average_signal.shape!=(5,) or not np.isfinite(average_signal).all():raise ValueError('invalid average signal')
        signals=signals-average_signal
    values=torch.stack([t.values for t in batch]).detach().numpy()
    after=np.roll(values,-1,axis=0)
    for i,t in enumerate(batch):
        if t.terminal:after[i]=0.
        elif t.bootstrap_on_truncation is not None:after[i]=t.bootstrap_on_truncation.detach().numpy()
    adv=[];target=[]
    for k in range(5):
        a,g=compute_signal_gae(signals[:,k],values[:,k],after[:,k],
            terminated=[t.terminal for t in batch],truncated=[t.bootstrap_on_truncation is not None for t in batch],
            gamma=cfg['training']['ppo']['gamma_per_step'],lam=1.)
        adv.append(a);target.append(g)
    return torch.tensor(np.array(adv).T,dtype=torch.float32),torch.tensor(np.array(target).T,dtype=torch.float32)


def optimizers(policy,cfg):
    actor_params=[*policy.encoder.parameters(),*policy.context.parameters(),*policy.score.parameters(),
                  *policy.base.actor.parameters(),policy.base.log_std]
    if hasattr(policy, 'storage_logits'):
        actor_params.append(policy.storage_logits)
    value_params=[*policy.value_heads.parameters(),*policy.value_skip.parameters()]
    return (torch.optim.Adam(actor_params,lr=cfg['training']['optimizer']['lr']),
            torch.optim.Adam(value_params,lr=cfg['training']['economic_repair']['critic_lr']))


def fit_critic(policy,opt,states,targets,*,pairs=(),steps=64):
    with torch.no_grad():
        features=[]
        for state in states:
            h=policy.encoder(state.tasks);pool=h.mean(0) if len(h) else state.obs.new_zeros(64)
            features.append(torch.cat([control_features(state),pool]))
        features=torch.stack(features)
        coordinates=torch.stack([s.obs[[520,528]] for s in states])
    def values():
        raw=torch.cat([head(features) for head in policy.value_heads],dim=1)+policy.value_skip(coordinates)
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


def update_actor(batch,policy,opt,shuffle,cfg,adv):
    validate(cfg)
    total=adv[:,0]+adv[:,4];scale=total.std(unbiased=False).clamp_min(1e-6)
    objective=(total-total.mean())/scale
    business=adv[:,1]-adv[:,1].mean()
    excess=float(np.mean([t.signals[1] for t in batch]))
    old=torch.stack([t.old_logp for t in batch]).detach();eps=cfg['training']['ppo']['clip_epsilon']
    params=[p for group in opt.param_groups for p in group['params']];updates=0
    for _ in range(cfg['training']['sampling']['epochs_per_batch']):
        for ix in torch.randperm(len(batch),generator=shuffle).tensor_split(4):
            lp=torch.stack([policy.evaluate(batch[i].state,batch[i].raw,batch[i].order)[0] for i in ix])
            ratio=(lp-old[ix]).exp()
            loss=-clipped_surrogate(ratio,objective[ix],clip_epsilon=eps).mean()
            # Business feasibility retained; carbon is already in metered energy reward.
            loss=loss+torch.relu(((ratio-1)*business[ix]).mean()+excess)/scale
            loss=loss+.01*torch.stack([battery_reference_kl(policy.parameters_for(batch[i].state)[0],policy.base.log_std) for i in ix]).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();updates+=1
        with torch.no_grad():
            lr=torch.stack([policy.evaluate(t.state,t.raw,t.order)[0]-t.old_logp for t in batch]);ratio=lr.exp()
            kl=float((ratio-1-lr).mean())
        if kl>.03:break
    return dict(updates=updates,approx_kl=kl,advantage_std=float(scale),carbon_constraint_active=False)

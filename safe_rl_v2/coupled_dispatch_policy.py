"""Conditional categorical IDC policy P(compute) P(storage | compute) P(order)."""
import torch
from torch import nn

from safe_rl_v2.deficit_storage_policy import DeficitStoragePolicy
from safe_rl_v2.green_dispatch_policy import grid_context
from safe_rl_v2.ranked_policy import order_logprob

FEATURES=19
COMPUTE_LEVELS=(0.,.5,1.)


def joint_features(state):
    price,prices,renewable,future=grid_context(state)
    tasks=state.tasks.double()
    work=tasks[:,0].expm1().clamp(0,120)
    urgent=(tasks[:,9]>.5)|(tasks[:,8]<=1/48)
    required=work[urgent].sum()/80
    flexible=work[~urgent].sum()/80
    now=state.obs[520].double()
    gate=price.new_tensor(COMPUTE_LEVELS)
    # Physical reference for anticipated marginal demand; all task inputs are visible.
    use=14.+3.*(required+gate*flexible).clamp(0,2)
    grid=(use-renewable).clamp(-12,20)/12
    later=prices[1:] if len(prices)>1 else prices
    later_green=future[1:] if len(future)>1 else future
    buy=(later.max()*.95**2-price-.02*(1+.95**2))/.08
    sell=(price-later.min()/.95**2-.02*(1+1/.95**2))/.08
    vector=(price/.2,buy,sell,(price-later.mean())/.08,renewable/15,later_green.max()/15,
            (later_green.max()-renewable)/12,(renewable-later_green.min())/12,(now-.5)/.35,
            required,flexible,state.obs[4].double(),state.obs[5].double(),gate,grid,
            gate*flexible,grid.clamp_min(0)*sell,(-grid).clamp_min(0),gate*buy)
    return torch.stack([x.expand(3) for x in vector],dim=1).clamp(-5,5)


class CoupledDispatchPolicy(DeficitStoragePolicy):
    raw_probability_contract=dict(probability_measure_version='categorical-compute-conditional-storage-pl-v1',
        sampling_version='sample-compute-then-condition-storage-v1',battery_reference_mixture=0.)

    def __init__(self,count):
        super().__init__(count)
        self.battery_head=nn.Linear(FEATURES,3,dtype=torch.float64)
        self.task_head=nn.Linear(FEATURES,1,dtype=torch.float64)
        for head in (self.battery_head,self.task_head):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        self.register_buffer('battery_mass',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('task_mass',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('hold_bias',torch.tensor(0.,dtype=torch.float64))
        self.register_buffer('factorized',torch.tensor(False))

    def parameters_for(self,state):
        parent,values,order=super().parameters_for(state)
        features=joint_features(state)
        compute=(1-self.task_mass)*parent[:3].double().softmax(0)+self.task_mass*self.task_head(features).flatten().softmax(0)
        scores=self.battery_head(features)+self.student_prior.log()+self.hold_bias*features.new_tensor([0.,1.,0.])
        active=scores.softmax(1)
        proposal=active.new_full((3,13),1e-10)
        proposal[:,[2,6,10]]+=(1-13e-10)*active
        conditional=(1-self.battery_mass)*parent[3:].double().softmax(0)+self.battery_mass*proposal
        if self.factorized:
            conditional=(compute@conditional).expand_as(conditional)
        return torch.cat((compute.log(),conditional.log().flatten())),values,order

    def components(self,logits,raw):
        if logits.shape!=(42,) or raw.shape!=(21,) or not torch.equal(raw[:20],raw[0].expand(20)):
            raise ValueError('expected conditional compute and 13 storage levels')
        c=torch.nonzero(self.compute_support==raw[0]).flatten()
        b=torch.nonzero(self.battery_support==raw[-1]).flatten()
        if len(c)!=1 or len(b)!=1:raise ValueError('invalid raw categorical action')
        return logits[:3].log_softmax(0)[c[0]],logits[3:].reshape(3,13)[c[0]].log_softmax(0)[b[0]]

    @torch.no_grad()
    def act(self,state,rng,*,rank,deterministic=False):
        if rng is None or deterministic:raise ValueError('explicit sampled execution required')
        logits,values,scores=self.parameters_for(state)
        c=torch.multinomial(logits[:3].softmax(0),1,generator=rng)[0]
        b=torch.multinomial(logits[3:].reshape(3,13)[c].softmax(0),1,generator=rng)[0]
        raw=torch.cat((self.compute_support[c].expand(20),self.battery_support[b:b+1]))
        order=None
        logp=self.continuous_logprob(logits,raw)
        if rank:
            race=scores.double()-torch.empty_like(scores.double()).exponential_(generator=rng).log()
            order=tuple(race.argsort(descending=True,stable=True).tolist())
            logp=logp+order_logprob(scores,order)
        return raw,order,logp,values

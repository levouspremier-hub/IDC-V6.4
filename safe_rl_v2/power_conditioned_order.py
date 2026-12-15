"""Rank already-arrived tasks conditional on the actual sampled compute and storage request."""
import torch
from safe_rl_v2.coupled_dispatch_policy import CoupledDispatchPolicy
from safe_rl_v2.ranked_policy import order_logprob


class PowerConditionedOrder(CoupledDispatchPolicy):
    raw_probability_contract=dict(probability_measure_version='categorical-conditional-storage-conditional-pl-v1',
        sampling_version='compute-storage-order-v1',battery_reference_mixture=0.)

    def __init__(self,count):
        super().__init__(count)
        self.register_buffer('ordering',torch.zeros(3,dtype=torch.float64))

    def continued_service(self,task):
        return task[:,6]

    def order_scores(self,state,raw,base):
        deadline,continuity,power=self.ordering
        task=state.tasks.double()
        eligible=(task[:,9]<.5)&(task[:,3]>.5)
        running=self.continued_service(task)*eligible
        scarcity=1.-raw[0].double()-2.*raw[-1].double()
        return base.double()-deadline*48*task[:,1]+(continuity+power*scarcity)*running

    @torch.no_grad()
    def draw(self,state,rng,rank,forced=None):
        logits,values,base=self.parameters_for(state)
        c=torch.multinomial(logits[:3].softmax(0),1,generator=rng)[0]
        b=torch.multinomial(logits[3:].reshape(3,13)[c].softmax(0),1,generator=rng)[0]
        raw=torch.cat((self.compute_support[c].expand(20),self.battery_support[b:b+1]))
        if forced is not None:
            raw=raw.clone();raw[:-1]=forced[0];raw[-1]=forced[1]
        lp=self.continuous_logprob(logits,raw)
        order=None
        if rank:
            scores=self.order_scores(state,raw,base)
            noise=torch.empty_like(scores).exponential_(generator=rng).log()
            order=tuple((scores-noise).argsort(descending=True,stable=True).tolist())
            lp=lp+order_logprob(scores,order)
        return raw,order,lp,values

    def act(self,state,rng,*,rank,deterministic=False):
        if rng is None or deterministic:raise ValueError('explicit sampled execution required')
        return self.draw(state,rng,rank)

    def evaluate(self,state,raw,order):
        logits,values,base=self.parameters_for(state)
        lp=self.continuous_logprob(logits,raw)
        if order is not None:lp=lp+order_logprob(self.order_scores(state,raw,base),order)
        return lp,values

class ContinuingTaskOrder(PowerConditionedOrder):
    """A task served last slot is observed as started and unpaused, usually waiting."""
    def continued_service(self,task):
        return task[:,5]*(1.-task[:,7])

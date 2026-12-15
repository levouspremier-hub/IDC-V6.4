"""Learn compute requests from the arrived queue and its visible energy opportunities."""
import torch
from torch import nn

from safe_rl_v2.green_dispatch_policy import grid_context
from safe_rl_v2.pv_context_policy import SolarFollowingPolicy

PROTOCOL = 'pv60-compute-shift-day-rank-v2'
REGIMES = ('solar', 'cheap', 'expensive', 'other')


def compute_context(state):
    price, _, pv, _ = grid_context(state)
    slot = round((1-float(state.obs[522]))*48)
    issued = state.obs[136:520].reshape(8, 48)
    jobs = state.tasks
    work = jobs[:, 0].expm1().clamp_min(0)
    flexible = (jobs[:, 9] < .5) & (jobs[:, 8]*48 >= 1.) & ~((jobs[:, 3] < .5) & (jobs[:, 5] > .5))
    flex = work * flexible
    total = flex.sum()
    demand = 14. + 3.*((work.sum()-.5*total)/80.).clamp(0, 2)
    history = state.past_prices
    if slot and (history is None or len(history)!=slot):
        raise ValueError('compute policy requires the observed tariff prefix for this day')
    pieces = [] if slot==0 else [history]
    day = torch.cat([*pieces,price.reshape(1),issued[0,slot+1:]*4.5]).double()
    # Midrank handles equal posted tariffs without consulting any future realizations.
    rank = ((day < price-1e-7).sum()+.5*((day-price).abs()<=1e-7).sum())/len(day)
    if pv > demand:
        regime = 0
    elif rank <= 1/3:
        regime = 1
    elif rank >= 2/3:
        regime = 2
    else:
        regime = 3
    # The slot in which work could move must precede that job's deadline.
    future = issued[0, slot+1:]*4.5
    solar = issued[3, slot+1:]*350.9073696124661
    hours = torch.arange(1, 1+len(future), device=jobs.device)
    visible = hours[None, :] < (jobs[:, 1:2]*48).round()
    cheaper = (visible & (future < price-.01)).any(1)
    greener = (visible & (solar > demand)).any(1)
    features = torch.stack((total/80., (work.sum()-total)/80.,
                            (flex*jobs[:, 8]).sum()/total.clamp_min(1.),
                            (flex*cheaper).sum()/total.clamp_min(1.), (flex*greener).sum()/total.clamp_min(1.),
                            (pv-demand)/15., (rank-.5)*2, state.obs[520]-.5)).float().clamp(-4, 4)
    return regime, features


class ComputeShiftPolicy(SolarFollowingPolicy):
    def __init__(self):
        super().__init__()
        self.compute_bias = nn.Parameter(torch.zeros(len(REGIMES), 3))
        self.compute_weights = nn.Parameter(torch.zeros(3, 8))

    def adjust_task_dispatch(self, state, compute, order):
        return compute, order

    def parameters_for(self, state):
        logits, value, order = super().parameters_for(state)
        regime, features = compute_context(state)
        compute = logits[:3] + self.compute_bias[regime] + self.compute_weights @ features
        compute, order = self.adjust_task_dispatch(state, compute, order)
        return torch.cat((compute, logits[3:])), value, order

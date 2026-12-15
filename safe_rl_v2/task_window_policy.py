"""Compute-only residual using train-calendar analogs and arrived job slack."""
import torch

from safe_rl_v2.green_dispatch_policy import grid_context
from safe_rl_v2.storage_wait_policy import ServiceStorageWaitPolicy


class TaskWindowPolicy(ServiceStorageWaitPolicy):
    def __init__(self):
        super().__init__()
        self.register_buffer('tariff_days', torch.empty(0, 48))
        self.register_buffer('dispatch_fit', torch.zeros(3))

    def adjust_task_dispatch(self, state, compute, order):
        if not self.tariff_days.numel() or not self.dispatch_fit[0]:
            return compute, order
        strength, cutoff, rank_weight = self.dispatch_fit
        price, _, pv, _ = grid_context(state)
        slot = round(48 * (1 - float(state.obs[522])))
        history = state.past_prices if slot else price.new_empty(0)
        if history is None or history.numel() != slot:
            raise ValueError('missing observed tariff history')
        prefix = torch.cat((history, price.reshape(1))).float()
        # Similar past training days estimate the unobserved remainder of the
        # daily price distribution. At midnight only the current tariff is known.
        start = max(0, slot - 7)
        distances = (self.tariff_days[:, start:slot+1] - prefix[start:]).abs().mean(1)
        analog = self.tariff_days[distances.argsort(stable=True)[:24]]
        # A cheap entire day can still have an expensive early morning. Estimate
        # intraday changes around today's observed level, rather than comparing
        # its low absolute price to the absolute levels of other days.
        common = (prefix[start:] - analog[:, start:slot+1]).median(1).values
        future = analog[:, slot+1:] + common[:, None]
        ties = lambda x: ((x < price-1e-7).float() + .5*((x-price).abs() <= 1e-7))
        rank = (ties(prefix).sum() + ties(future).sum(1).mean()) / 48

        jobs = state.tasks
        issued = state.obs[136:520].reshape(8, 48)
        # Across midnight there is no issued next-day forecast. Only the
        # training-calendar median tariff by clock time is available.
        next_day = self.tariff_days.median(0).values
        next_day = next_day + (prefix[-min(8,len(prefix)):].median() -
                               self.tariff_days[:, start:slot+1].median()).clamp(-.04,.04)
        future_price = torch.cat((future.median(0).values, next_day))
        ahead = torch.arange(1, 1+len(future_price), device=compute.device)
        green = torch.cat((issued[3, slot+1:]*350.9073696124661, prefix.new_zeros(48)))
        flex = (jobs[:, 9] < .5) & ((jobs[:, 3] > .5) | (jobs[:, 5] < .5))
        work = jobs[:, 0].expm1() * flex
        # The physical dispatcher still books required work at every gate.
        # The number of remaining service slots matters: one cheaper future
        # half-hour is insufficient for a job that needs six. Compare the
        # current slot with the opportunity cost of each arrived job.
        horizon = (48*jobs[:, 1:2]).round()
        inside = ahead[None, :] < horizon
        same_day = min(12, 47-slot)
        prices = future_price.clone()
        if same_day:
            prices[:same_day] = .5*(prices[:same_day] + issued[0, slot+1:slot+1+same_day]*4.5)
        cost = torch.where(green >= 16., 0., prices)
        cheaper = (inside & (cost < price-.001)).sum(1)
        remaining_slots = (horizon[:, 0] - jobs[:, 8]*48).clamp_min(1.)
        rate = work / remaining_slots
        short_of_slots = (remaining_slots - cheaper).clamp_min(0.) / remaining_slots
        rate_share = (rate*short_of_slots).sum() / rate.sum().clamp_min(1.e-6)
        # An imminent price trough can be used even when both now and the
        # trough are cheaper than most of the day. Conversely release some
        # capacity before a peak if jobs cannot finish in cheaper slots alone.
        near = cost[:8]
        half_hour_rank = (near < price-.001).float().mean()
        merit = .5-rank + cutoff - .5*half_hour_rank + .4*rate_share
        if pv >= 16.:
            target = 2
        elif merit > .38:
            target = 2
        elif merit > .16 and rank < .66 and rate_share > .25:
            target = 1
        else:
            target = 0
        logits = compute.clone()
        logits[target] += strength
        priority = short_of_slots + .5*(1. - jobs[:, 8].clamp(0,1)) + .25*jobs[:, 6]
        return logits, order + rank_weight * priority

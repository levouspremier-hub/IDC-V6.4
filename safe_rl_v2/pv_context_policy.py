"""Fresh joint policy with trainable battery choices conditional on the compute request."""
import torch
from torch import nn

from envs.pv_surplus_control import CHEAP_PRICE, FOLLOW_COMMAND
from safe_rl_v2.coupled_dispatch_policy import joint_features
from safe_rl_v2.grid_pv_control import ControlPolicy
from safe_rl_v2.ranked_policy import order_logprob

SINGLE_PASS = 'pv60-v55-metered-context-storage-v1'
PROTOCOL = 'pv60-v55-metered-context-storage-v2'
FOLLOW_REWARD = 'pv60-v55-context-pv-following-v1'
FOLLOW_PROTOCOL = 'pv60-v55-context-pv-following-matched-v2'
CONTEXTS = ('surplus', 'other_grid', 'cheap_grid')


class ContextStoragePolicy(ControlPolicy):
    raw_probability_contract = dict(probability_measure_version='categorical-three-compute-conditional-five-storage-pl-v1',
                                    sampling_version='sample-compute-then-five-storage-v1', battery_reference_mixture=0.)

    def __init__(self):
        super().__init__()
        prior = self.base.actor[-1].bias[3:].detach()
        self.storage_logits = nn.Parameter(prior.repeat(len(CONTEXTS), 1))

    def parameters_for(self, state):
        parent, values, order = super().parameters_for(state)
        features = joint_features(state)
        # The three rows give visible demand estimates for each possible compute request.
        grid = 1 + (features[:, 0] * .2 <= CHEAP_PRICE).long()
        contexts = torch.where(features[:, 14] < 0., 0, grid)
        return torch.cat((parent[:3], self.storage_logits[contexts].flatten())), values, order

    def components(self, logits, raw):
        if raw.shape != (21,) or not torch.equal(raw[:20], raw[0].expand(20)):
            raise ValueError('invalid common compute command')
        ci = torch.nonzero(self.compute_support == raw[0]).flatten()
        bi = torch.nonzero(self.battery_support == raw[-1]).flatten()
        if len(ci) != 1 or len(bi) != 1:
            raise ValueError('invalid categorical command')
        return (logits[:3].double().log_softmax(0)[ci[0]],
                logits[3:].reshape(3, len(self.battery_support))[ci[0]].double().log_softmax(0)[bi[0]])

    @torch.no_grad()
    def act(self, state, rng, *, rank, deterministic=False):
        if deterministic or rng is None:
            raise ValueError('explicit sampled policy required')
        logits, values, scores = self.parameters_for(state)
        compute = torch.multinomial(logits[:3].double().softmax(0), 1, generator=rng)[0]
        battery = torch.multinomial(logits[3:].reshape(3, len(self.battery_support))[compute].double().softmax(0), 1, generator=rng)[0]
        raw = torch.cat((self.compute_support[compute].expand(20), self.battery_support[battery:battery+1]))
        order = None
        logp = self.continuous_logprob(logits, raw)
        if rank:
            race = scores.double() - torch.empty_like(scores.double()).exponential_(generator=rng).log()
            order = tuple(race.argsort(descending=True, stable=True).tolist())
            logp = logp + order_logprob(scores, order)
        return raw, order, logp, values


class SolarFollowingPolicy(ContextStoragePolicy):
    pv_following_action = True
    raw_probability_contract = dict(probability_measure_version='categorical-compute-six-storage-pl-v1',
                                    sampling_version='sample-compute-then-six-storage-v1', battery_reference_mixture=0.)

    def __init__(self):
        super().__init__()
        self.battery_support = torch.cat((self.battery_support, self.battery_support.new_tensor([FOLLOW_COMMAND])))
        prior = self.storage_logits[0].detach().softmax(0)
        # Split the existing full-charge prior equally between its two power controls.
        expanded = torch.cat((prior, prior[:1]/2))
        expanded[0] /= 2
        self.storage_logits = nn.Parameter(expanded.log().repeat(len(CONTEXTS), 1))


def fresh_policy(protocol):
    from safe_rl_v2.storage_wait_policy import (PROTOCOL as wait_protocol, SERVICE_PROTOCOL,
                                                StorageWaitPolicy, ServiceStorageWaitPolicy)
    if protocol == SERVICE_PROTOCOL:
        return ServiceStorageWaitPolicy()
    if protocol == wait_protocol:
        return StorageWaitPolicy()
    from safe_rl_v2.compute_shift_policy import ComputeShiftPolicy, PROTOCOL as compute_protocol
    if protocol == compute_protocol:
        return ComputeShiftPolicy()
    if protocol in (FOLLOW_PROTOCOL, FOLLOW_REWARD):
        return SolarFollowingPolicy()
    if protocol in (SINGLE_PASS, PROTOCOL):
        return ContextStoragePolicy()
    return ControlPolicy()

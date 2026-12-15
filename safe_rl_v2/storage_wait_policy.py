"""Learn when a proposed grid charge can wait, using settled same-state interventions."""

import torch

from envs.pv_surplus_control import CHEAP_PRICE, PRICE_REFERENCE
from safe_rl_v2.compute_shift_policy import ComputeShiftPolicy
from safe_rl_v2.coupled_dispatch_policy import joint_features
from safe_rl_v2.ranked_policy import order_logprob

PROTOCOL = "pv60-causal-storage-wait-v1"
FEATURES = 12
MAX_EXAMPLES = 160


def opportunity(state):
    """One feature row per compute request, using only arrived jobs and issued forecasts."""
    obs, jobs = state.obs.double(), state.tasks.double()
    slot = round(48 * (1 - float(obs[522])))
    now = obs[1] * 4.5
    issued = obs[136:520].reshape(8, 48)[:, slot + 1 : slot + 13]
    ahead = torch.arange(1, 1 + issued.shape[1], dtype=obs.dtype, device=obs.device)
    gate = joint_features(state)
    demand = 14.0 + 3.0 * (gate[:, 9] + gate[:, 13] * gate[:, 10]).clamp(0, 2)
    price = issued[0] * 4.5
    solar = issued[3] * 350.9073696124661
    horizon = ahead.new_full((3, 1), 13.0)
    cheap = (price <= CHEAP_PRICE) | (price < now - 0.02)
    green = solar[None, :] > demand[:, None]

    def first(mask):
        visible = torch.where(mask, ahead.expand(3, -1), 13.0)
        return torch.cat((visible, horizon), dim=1).amin(dim=1)

    to_cheap, to_green = first(cheap.expand(3, -1)), first(green)
    to_either = torch.minimum(to_cheap, to_green)
    work = jobs[:, 0].expm1()
    deadline = (48 * jobs[:, 1]).round()
    slack = (48 * jobs[:, 8]).clamp_min(0.0)
    before = (deadline[None, :] <= to_either[:, None]) | (slack[None, :] < to_either[:, None])
    urgent = (before * work).sum(dim=1) / 100.0
    due_soon = ((deadline <= 4.0) * work).sum() / 80.0
    forecast_room = ((solar[None, :] - demand[:, None]).clamp(0, 20) * 0.5).sum(1) / 50.0
    energy = (obs[520] * 100.0 - 10.0) / 20.0

    def rows(v):
        return v.expand(3)

    return torch.stack(
        (
            rows((now / PRICE_REFERENCE).clamp(max=4)),
            rows(energy.clamp(max=3)),
            rows((energy * 4).clamp(max=1)),
            to_cheap / 6.0,
            to_green / 6.0,
            forecast_room.clamp(max=2),
            urgent.clamp(max=3),
            rows(due_soon.clamp(max=2)),
            gate[:, 14],
            gate[:, 13] * gate[:, 10],
            rows(obs[528]),
            rows(obs[522]),
        ),
        dim=1,
    )


class StorageWaitPolicy(ComputeShiftPolicy):
    """Transfer learned mass between raw battery actions; the final raw law is explicit."""

    allowed_outcomes = (-1.0, 0.5, 1.0)

    def promotion_evidence(self, outcome, tariff_band):
        return (outcome == 1.0).double()

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(MAX_EXAMPLES, FEATURES, dtype=torch.float64))
        self.register_buffer("outcomes", torch.zeros(MAX_EXAMPLES, dtype=torch.float64))
        self.register_buffer("charge_levels", torch.zeros(MAX_EXAMPLES, dtype=torch.long))
        self.register_buffer("n_examples", torch.tensor(0))

    @torch.no_grad()
    def fit(self, entries):
        if not 0 < len(entries) <= MAX_EXAMPLES:
            raise ValueError("invalid intervention count")
        self.n_examples.fill_(len(entries))
        for i, (features, target, level) in enumerate(entries):
            if target not in self.allowed_outcomes or level not in (0, 1):
                raise ValueError("invalid waiting outcome")
            self.examples[i].copy_(features)
            self.outcomes[i] = target
            self.charge_levels[i] = level

    def transfers(self, state):
        """Safe-to-wait evidence redirects fixed grid charging. Service risk can promote it."""
        x = opportunity(state)
        n = int(self.n_examples)
        if n == 0:
            return x.new_zeros((3, 2)), x.new_zeros((3, 2))
        ref, outcome = self.examples[:n], self.outcomes[:n]
        squared = (x[:, None] - ref[None, :]).square().sum(-1)

        def tariff(v):
            return (v >= 1.0 - 1e-7).long() + (v > CHEAP_PRICE / PRICE_REFERENCE + 1e-7).long()

        same = tariff(x[:, :1]) == tariff(ref[:, 0])
        weights = torch.where(same, (squared + 0.0001).pow(-1.5), 0.0)
        wait = (weights * (outcome < 0)).sum(1)
        keep = (weights * (outcome > 0)).sum(1)
        # A weak prior from the same tariff band covers expensive states far from any exemplar.
        prior = (same * (outcome < 0)).sum(1) / same.sum(1).clamp_min(1)
        veto = (wait + 0.15 * prior) / (wait + keep + 0.15)
        veto = torch.where(same.any(1), veto, 0.0)
        service = (
            weights
            * self.promotion_evidence(outcome, tariff(ref[:, 0]))
            * torch.exp(-squared / 0.25)
        )
        promote = torch.stack(
            [(service * (self.charge_levels[:n] == i)).sum(1) for i in (0, 1)], dim=1
        ) / (weights.sum(1, keepdim=True) + 0.15)
        return 0.9999 * veto[:, None].expand(-1, 2), 0.99 * promote

    def battery_law(self, state, original):
        veto, promote = self.transfers(state)
        kept = original[:, :2] * (1.0 - veto)
        neutral = original[:, 2:5].clone()
        # PV-following stays autonomous and never acquires any grid-charging mass.
        out = original.clone()
        out[:, :2] = kept + neutral.sum(1, keepdim=True) * promote
        out[:, 2:5] = neutral * (1.0 - promote.sum(1, keepdim=True))
        out[:, 2] += (original[:, :2] * veto).sum(1)
        return out, veto, promote

    def parameters_for(self, state):
        logits, values, ranks = super().parameters_for(state)
        if int(self.n_examples) == 0:
            return logits, values, ranks
        battery = logits[3:].reshape(3, 6).double().softmax(1)
        law, _, _ = self.battery_law(state, battery)
        return torch.cat((logits[:3].double(), law.log().flatten())), values, ranks

    @torch.no_grad()
    def act(self, state, rng, *, rank, deterministic=False):
        if rng is None or deterministic:
            raise ValueError("storage policy requires the registered sampled execution")
        if int(self.n_examples) == 0:
            return super().act(state, rng, rank=rank, deterministic=deterministic)
        logits, values, scores = super().parameters_for(state)
        c = torch.multinomial(logits[:3].double().softmax(0), 1, generator=rng)[0]
        base = logits[3:].reshape(3, 6).double().softmax(1)
        law, veto, promote = self.battery_law(state, base)
        # The exponential race reproduces the parent sample. Its winning time has an
        # Exp(1) law independent of the winning category, so it also supplies a uniform
        # for the learned choice without perturbing the subsequent ranking RNG stream.
        times = torch.empty_like(base[c]).exponential_(generator=rng) / base[c]
        time, old = times.min(0)
        coin = -torch.expm1(-time)
        b = int(old)
        if b < 2 and coin < veto[c, b]:
            b = 2
        elif 2 <= b < 5:
            if coin < promote[c, 0]:
                b = 0
            elif coin < promote[c].sum():
                b = 1
        raw = torch.cat((self.compute_support[c].expand(20), self.battery_support[b : b + 1]))
        # Use precisely the same normalization as evaluate/components.
        lp = logits[:3].double().log_softmax(0)[c] + law[c].log().log_softmax(0)[b]
        order = None
        if rank:
            race = (
                scores.double()
                - torch.empty_like(scores.double()).exponential_(generator=rng).log()
            )
            order = tuple(race.argsort(descending=True, stable=True).tolist())
            lp = lp + order_logprob(scores, order)
        return raw, order, lp, values


SERVICE_PROTOCOL = "pv60-causal-storage-wait-service-v2"


class ServiceStorageWaitPolicy(StorageWaitPolicy):
    allowed_outcomes = (-1.0, 0.5, 0.75, 1.0)

    def promotion_evidence(self, outcome, tariff_band):
        # Repeated savings can encourage advance purchases below the high-price band.
        # Promoting an expensive purchase requires a measured service rescue.
        return (outcome == 1.0).double() + 0.25 * ((outcome == 0.75) & (tariff_band < 2))

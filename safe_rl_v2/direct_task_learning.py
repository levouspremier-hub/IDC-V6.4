"""On-policy conditional PPO. Per-job raw decisions are the probability events."""

import torch
from torch.nn import functional as F


def update(actor, optimizer, packs, generator, *, epochs=3):
    fields = {k: torch.cat([p[k] for p in packs]) for k in packs[0]}
    x, mask, raw, old, ret, previous, alt, diff = (
        fields[k] for k in ("x", "mask", "raw", "old", "ret", "value", "alt", "difference")
    )

    def law(indices):
        logits, value, q = actor(x[indices])
        logprob = logits.masked_fill(~mask[indices], -torch.inf).log_softmax(-1)
        return logprob, value, q

    all_rows = torch.arange(len(x))
    with torch.no_grad():
        before = law(all_rows)[0].gather(1, raw[:, None]).flatten()
        error = (before - old).abs().max().item()
        if error > 2e-5:
            raise ValueError(f"raw action probabilities cannot be reproduced: {error}")
    advantage = ret - previous
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(0.01)
    probes = (alt >= 0).nonzero().flatten()
    updates = 0
    for _ in range(epochs):
        for ix in torch.randperm(len(x), generator=generator).split(512):
            logp, value, _ = law(ix)
            lp = logp.gather(1, raw[ix, None]).flatten()
            ratio = (lp - old[ix]).exp()
            gain = torch.minimum(ratio * advantage[ix], ratio.clamp(0.8, 1.2) * advantage[ix])
            entropy = -(logp.exp() * logp.masked_fill(~mask[ix], 0.0)).sum(-1).mean()
            loss = -gain.mean() + 0.3 * F.smooth_l1_loss(value, ret[ix]) - 0.003 * entropy
            if len(probes):
                lp2, _, q = law(probes)
                a, b = raw[probes, None], alt[probes, None]
                # Six-day marginal bills in cents. Pairwise regression does not
                # assign an absolute economic return to the alternate action.
                delta = 100 * diff[probes]
                qdiff = (q.gather(1, a) - q.gather(1, b)).flatten()
                ratio2 = (lp2.gather(1, a).flatten() - old[probes]).exp()
                local = delta.clamp(-3, 3)
                local_gain = torch.minimum(ratio2 * local, ratio2.clamp(0.8, 1.2) * local)
                loss = loss + 0.08 * F.smooth_l1_loss(qdiff, delta) - 0.08 * local_gain.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizer.step()
            updates += 1
    return dict(raw_logp_error=error, updates=updates, samples=len(raw), paired_labels=len(probes))
